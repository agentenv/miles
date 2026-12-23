"""Microbatch-scoped runtime context that wires PRM-V6 into the real Megatron ``KimiK3TransformerLayer`` stack.

Megatron's ``TransformerBlock`` forwards a fixed set of arguments to each layer, so the PRM-V6 inputs of a mounted
layer (Stage-1 bank ids, the ``[System + Tools]`` mask and the detached residual of two layers earlier) travel in a
thread-local context the trainer opens around one microbatch forward::

    ctx = PRMMicrobatchContext.from_config(config, prm_active_mask=mask, turn_spans=spans, stage1_router=router)
    with prm_microbatch_context(ctx):
        logits = model(input_ids, ...)
    assert ctx.activated_layers == ctx.mount_layers

A ``JSONLCPTStreamDataset`` sample goes through :meth:`PRMMicrobatchContext.from_packed_sample`, and the trainer
calls :func:`commit_prm_centerer_emas` once after each ``optimizer.step()``. A forward that must run without PRM
while the model trains (teacher, step-0 baseline) goes inside :func:`prm_bypass_disabled`.

Tensors follow the layer's hidden states, ``[S, B, H]`` (``[T, 1, H]`` when packed); a ``[B, S]`` mask or bank-id
tensor is transposed. When ``S == B`` the ``[S, B]`` reading wins, so pass ``[S, B]`` there.

Sequence parallelism: the context always holds the full sequence (mask, turn spans, document offsets, bank ids).
A layer that sees a ``[S / tp, B, H]`` shard passes its TP group as ``sp_group``; the router layer then all-gathers
the shards for whole-document routing, and a mounted layer gets its own shard of the bank ids and the mask.
"""

import inspect
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from miles_plugins.models.kimi_k3.prm_v6.peer_swiglu import BlockAttnResCumulativeCap, CausalMeanCenterer

if TYPE_CHECKING:
    from miles.data.jsonl_cpt_stream import PackedCPTSample

# The 16 deep MLA layers the full 93-layer Kimi K3.1 mounts PRM-V6 on.
DEFAULT_PRM_MOUNT_LAYERS = (27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87)
DEFAULT_PRM_ROUTER_LAYER_IDX = 2
LOOKAHEAD_DELTA = 2
# A plain-text (CPT) turn has no prompt / response split: Stage-1 routes it from its first
# ``min(CPT_ANCHOR_MAX_TOKENS, len // CPT_ANCHOR_LEN_DIVISOR)`` content tokens (at least one), and only the tokens after
# that anchor are PRM-active, so no token's bank ids are pooled from itself or a later token.
CPT_ANCHOR_MAX_TOKENS = 256
CPT_ANCHOR_LEN_DIVISOR = 8

TurnSpan = tuple[int, ...]


def parse_int_list(value: str | Sequence[int] | None) -> tuple[int, ...] | None:
    """``"27,31,35"`` (the CLI spelling) or a sequence of ints as a tuple; ``None`` and ``""`` stay ``None``."""
    if value is None:
        return None
    if isinstance(value, str):
        return tuple(int(item) for item in value.split(",") if item.strip()) or None
    return tuple(int(item) for item in value)


def resolve_prm_mount_layers(value: str | Sequence[int] | None, num_layers: int) -> tuple[int, ...]:
    """The 0-based PRM-V6 mount layers of a ``num_layers`` model: the given ones, else the 93-layer default's
    layers that exist in this model. A cut-down model (16 or 4 layers) has none of those and must name its own."""
    layers = parse_int_list(value)
    if layers is None:
        layers = tuple(layer for layer in DEFAULT_PRM_MOUNT_LAYERS if layer < num_layers)
        if not layers:
            raise ValueError(
                f"none of the default PRM-V6 mount layers {DEFAULT_PRM_MOUNT_LAYERS} exist in a {num_layers}-layer "
                "model; pass --prm-mount-layers"
            )
    layers = tuple(sorted(set(layers)))
    if layers[0] < LOOKAHEAD_DELTA or layers[-1] >= num_layers:
        raise ValueError(
            f"PRM-V6 mount layers {layers} must lie in [{LOOKAHEAD_DELTA}, {num_layers}): a mounted layer reads "
            f"the residual of {LOOKAHEAD_DELTA} layers earlier"
        )
    return layers


def sequence_parallel_size(sp_group: object | None) -> int:
    """Number of sequence shards the hidden states are split into; 1 without sequence parallelism."""
    return 1 if sp_group is None else sp_group.size()


def all_gather_sequence(local: torch.Tensor, sp_group: object | None) -> torch.Tensor:
    """The full ``[S, ...]`` tensor from this rank's ``[S / tp, ...]`` sequence shard. Carries no gradient."""
    size = sequence_parallel_size(sp_group)
    if size == 1:
        return local
    shards = [torch.empty_like(local) for _ in range(size)]
    dist.all_gather(shards, local.detach().contiguous(), group=sp_group)
    return torch.cat(shards, dim=0)


def local_sequence_shard(full: torch.Tensor, sp_group: object | None) -> torch.Tensor:
    """This rank's ``[S / tp, ...]`` shard of a full-sequence tensor."""
    size = sequence_parallel_size(sp_group)
    if size == 1:
        return full
    if full.shape[0] % size != 0:
        raise ValueError(f"sequence length {full.shape[0]} does not split into {size} sequence-parallel shards")
    shard_len = full.shape[0] // size
    start = sp_group.rank() * shard_len
    return full[start : start + shard_len]


@dataclass
class PRMMicrobatchContext:
    """PRM-V6 state of one microbatch forward. See the module docstring for the tensor layouts.

    ``turn_spans``, ``system_prefix_lens`` hold one entry per document, in the order of :meth:`document_segments`,
    with offsets relative to the document's first token. ``cu_seqlens`` are the cumulative document offsets of a
    packed ``[T, 1, H]`` microbatch; ``doc_boundaries`` are the same per batch row for ``[S, B, H]``.
    """

    mount_layers: set[int]
    router_layer_idx: int = DEFAULT_PRM_ROUTER_LAYER_IDX
    cutoff_layer_idx: int | None = None
    prm_active_mask: torch.Tensor | None = None
    turn_spans: Sequence[Sequence[TurnSpan]] | None = None
    doc_boundaries: Sequence[Sequence[int]] | None = None
    cu_seqlens: torch.Tensor | Sequence[int] | None = None
    system_prefix_lens: Sequence[int] | None = None
    token_ids: torch.Tensor | None = None
    # preset for OPD replay; otherwise written by ``stage1_router`` at ``router_layer_idx``
    active_bank_ids: torch.Tensor | None = None
    stage1_router: object | None = None
    # the bank ids of the wave being trained; active tokens may address no other bank
    active_banks: list[int] | None = None
    lookahead_cache: dict[int, torch.Tensor] = field(default_factory=dict)
    activated_layers: set[int] = field(default_factory=set)
    # the cumulative caps the mounted layers ran in this microbatch, by id; reset when the context closes
    block_caps: dict[int, BlockAttnResCumulativeCap] = field(default_factory=dict)
    # called once, on entering the first mounted layer (see :meth:`maybe_wait_before_first_mount`)
    before_first_mount_cb: Callable[[], None] | None = None
    first_mount_wait_done: bool = False

    def __post_init__(self) -> None:
        self.mount_layers = {int(layer) for layer in self.mount_layers}
        if not self.mount_layers:
            raise ValueError("a PRM-V6 microbatch context needs at least one mount layer")
        first_mount = min(self.mount_layers)
        if first_mount < LOOKAHEAD_DELTA:
            raise ValueError(f"PRM-V6 mount layer {first_mount} has no layer {LOOKAHEAD_DELTA} before it")
        if self.cutoff_layer_idx is not None and not 0 <= self.cutoff_layer_idx <= first_mount:
            raise ValueError(
                f"cutoff layer {self.cutoff_layer_idx} is past the first PRM-V6 mount layer {first_mount}: its "
                "trainable parameters would get no gradient"
            )
        if self.active_bank_ids is None:
            if self.stage1_router is None:
                raise ValueError("pass stage1_router, or preset active_bank_ids (OPD replay)")
            if not 0 <= self.router_layer_idx < first_mount:
                raise ValueError(
                    f"router layer {self.router_layer_idx} must run before the first mount layer {first_mount}"
                )
        elif self.prm_active_mask is None:
            raise ValueError("preset active_bank_ids need the prm_active_mask they were recorded with")
        if self.cu_seqlens is not None and self.doc_boundaries is not None:
            raise ValueError("pass cu_seqlens (packed) or doc_boundaries (per batch row), not both")

    @classmethod
    def from_config(cls, config, **microbatch_fields) -> "PRMMicrobatchContext":
        """A context on the model config's PRM-V6 layout, which ``get_kimi_k3_spec`` resolved; a field passed here
        replaces the config's (``cutoff_layer_idx=None`` keeps the full graph)."""
        layout = dict(
            mount_layers=set(config.prm_mount_layers),
            router_layer_idx=config.prm_router_layer_idx,
            cutoff_layer_idx=config.prm_cutoff_layer_idx,
            active_banks=None if config.prm_active_banks is None else list(config.prm_active_banks),
        )
        return cls(**{**layout, **microbatch_fields})

    @classmethod
    def from_packed_sample(
        cls,
        config,
        sample: "PackedCPTSample | Sequence[PackedCPTSample]",
        *,
        stage1_router: object | None = None,
        active_bank_ids: torch.Tensor | None = None,
        cutoff_layer_idx: int | None = ...,
        chunk_reroute_tokens: int = 0,
    ) -> "PRMMicrobatchContext":
        """The context of ``JSONLCPTStreamDataset`` samples: one sample is a packed ``[T, 1, H]`` microbatch, a
        sequence of ``B`` samples the batch rows of ``[S, B, H]``.

        Every packed segment (a whole document, or the piece of one a sample boundary cut) is one document here,
        with its turn spans and ``[System + Tools]`` length relative to its first token. Each turn span is a causal
        ``(turn_start, turn_end, anchor_end)``: Stage-1 pools only ``[content_start, anchor_end)`` and only
        ``[anchor_end, turn_end)`` is PRM-active (see :func:`causal_anchor_end`). Tail padding is one more document
        with no turn and PRM off. ``cutoff_layer_idx`` left out keeps the config's. ``chunk_reroute_tokens`` re-routes
        long plain-text turns chunk by chunk (see :func:`chunk_reroute_spans`).
        """
        samples = (
            # config-access-exempt: duck-types one PackedCPTSample against a sequence without importing miles.data
            [sample]
            if hasattr(sample, "input_ids")
            else list(sample)
        )
        if not samples:
            raise ValueError("from_packed_sample needs at least one PackedCPTSample")
        seq_lens = {int(row.input_ids.shape[0]) for row in samples}
        if len(seq_lens) != 1:
            raise ValueError(f"the packed samples of one microbatch must share a sequence length, got {seq_lens}")
        rows = [packed_sample_documents(row, chunk_reroute_tokens=chunk_reroute_tokens) for row in samples]
        fields = dict(
            # [S, B]: one column per sample
            prm_active_mask=torch.stack([row.prm_active_mask.bool() for row in samples], dim=1),
            token_ids=torch.stack([row.input_ids for row in samples], dim=1),
            doc_boundaries=[offsets for offsets, _, _ in rows],
            turn_spans=[doc_spans for _, spans, _ in rows for doc_spans in spans],
            system_prefix_lens=[sys_len for _, _, sys_lens in rows for sys_len in sys_lens],
            stage1_router=stage1_router,
            active_bank_ids=active_bank_ids,
        )
        if cutoff_layer_idx is not ...:
            fields["cutoff_layer_idx"] = cutoff_layer_idx
        return cls.from_config(config, **fields)

    # ---- sparse-table readiness -------------------------------------------------------------------------------

    def maybe_wait_before_first_mount(self, layer_idx: int) -> None:
        """Run ``before_first_mount_cb`` once, when the forward enters the first mounted layer.

        No layer before it reads the sparse table, so a trainer whose host optimizer writes the table back
        asynchronously waits for that write-back here (``HostSparseAdamW.wait_for_weights``) and lets the host
        update run beside the frozen early layers. Later calls, and calls for any other layer, do nothing.
        """
        if self.first_mount_wait_done or layer_idx != min(self.mount_layers):
            return
        self.first_mount_wait_done = True
        if self.before_first_mount_cb is not None:
            self.before_first_mount_cb()

    # ---- early-layer cutoff -------------------------------------------------------------------------------------

    def is_early_layer(self, layer_idx: int) -> bool:
        """Layers before the cutoff hold no trainable parameter and run under ``torch.no_grad()``."""
        return self.cutoff_layer_idx is not None and layer_idx < self.cutoff_layer_idx

    def is_cutoff_layer(self, layer_idx: int) -> bool:
        """The first layer with a backward graph; with a cutoff of 0 there is no early layer to cut from."""
        return self.cutoff_layer_idx is not None and self.cutoff_layer_idx > 0 and layer_idx == self.cutoff_layer_idx

    # ---- lookahead residual h_{l-2} -----------------------------------------------------------------------------

    def record_layer_output(self, layer_idx: int, hidden_states: torch.Tensor, sp_group: object | None = None) -> None:
        """Keep layer ``layer_idx``'s detached output for the mounted layer two layers later, if there is one.
        Under sequence parallelism this is the rank's shard, which is what that layer consumes."""
        target = layer_idx + LOOKAHEAD_DELTA
        if target in self.mount_layers:
            self._check_token_layout(hidden_states, sp_group)
            self.lookahead_cache[target] = hidden_states.detach()

    def pop_lookahead(self, layer_idx: int, hidden_states: torch.Tensor) -> torch.Tensor:
        """The residual of two layers before mounted layer ``layer_idx``, released from the cache."""
        if layer_idx not in self.lookahead_cache:
            raise RuntimeError(
                f"PRM-V6 layer {layer_idx} has no cached output of layer {layer_idx - LOOKAHEAD_DELTA}: that layer "
                "must run in this microbatch context, on this rank (a pipeline stage boundary between them, or "
                "activation recompute of the mounted layer, is not supported)"
            )
        h_prev2 = self.lookahead_cache.pop(layer_idx)
        if h_prev2.shape != hidden_states.shape:
            raise RuntimeError(
                f"PRM-V6 layer {layer_idx}: cached lookahead residual {tuple(h_prev2.shape)} is not this "
                f"microbatch's {tuple(hidden_states.shape)}; lookahead residuals must not cross microbatches"
            )
        return h_prev2

    # ---- documents ----------------------------------------------------------------------------------------------

    def document_segments(self, seq_len: int, batch_size: int) -> list[tuple[int, int, int]]:
        """``(batch row, start, end)`` of every document, row-major: Stage-1 routing never pools across them."""
        if self.cu_seqlens is not None:
            if batch_size != 1:
                raise ValueError(f"cu_seqlens describe a packed [T, 1, H] microbatch, got batch size {batch_size}")
            rows = [[int(offset) for offset in self.cu_seqlens]]
        elif self.doc_boundaries is not None:
            rows = [[int(offset) for offset in row] for row in self.doc_boundaries]
            if len(rows) != batch_size:
                raise ValueError(f"doc_boundaries cover {len(rows)} batch rows, the microbatch has {batch_size}")
        else:
            rows = [[0, seq_len]] * batch_size
        segments = []
        for row_idx, offsets in enumerate(rows):
            if offsets[0] != 0 or offsets[-1] != seq_len or sorted(offsets) != offsets:
                raise ValueError(f"document offsets {offsets} of batch row {row_idx} do not tile [0, {seq_len}]")
            segments.extend((row_idx, start, end) for start, end in zip(offsets[:-1], offsets[1:], strict=True))
        return segments

    def track_block_cap(self, block_cap: BlockAttnResCumulativeCap) -> None:
        """Remember a mounted layer's cumulative cap: its running sums are this microbatch's and are dropped with
        the context."""
        self.block_caps[id(block_cap)] = block_cap

    def _check_token_layout(self, hidden_states: torch.Tensor, sp_group: object | None = None) -> None:
        if hidden_states.dim() != 3:
            raise ValueError(f"PRM-V6 expects [S, B, H] hidden states, got {tuple(hidden_states.shape)}")
        if self.cu_seqlens is not None or self.doc_boundaries is not None:
            seq_len = hidden_states.shape[0] * sequence_parallel_size(sp_group)
            self.document_segments(seq_len, hidden_states.shape[1])

    # ---- Stage-1 routing ----------------------------------------------------------------------------------------

    def maybe_route(self, layer_idx: int, hidden_states: torch.Tensor, sp_group: object | None = None) -> None:
        """At the router layer, compute the Stage-1 bank ids from its output unless they were preset. A sequence
        shard is all-gathered first (the router layer builds no graph), so every rank routes the whole documents
        and holds the same full-sequence bank ids."""
        if layer_idx != self.router_layer_idx or self.active_bank_ids is not None:
            return
        self._check_token_layout(hidden_states, sp_group)
        hidden_states = all_gather_sequence(hidden_states, sp_group)
        seq_len, batch_size, _ = hidden_states.shape
        segments = self.document_segments(seq_len, batch_size)
        if self.turn_spans is not None and len(self.turn_spans) != len(segments):
            raise ValueError(f"turn_spans cover {len(self.turn_spans)} documents, the microbatch has {len(segments)}")
        if self.system_prefix_lens is not None and len(self.system_prefix_lens) != len(segments):
            raise ValueError(
                f"system_prefix_lens cover {len(self.system_prefix_lens)} documents, the microbatch has "
                f"{len(segments)}"
            )
        token_ids = None if self.token_ids is None else _align(self.token_ids, (seq_len, batch_size), "token_ids")
        route_kwargs = {}
        if self.active_banks and _accepts_allowed_bank_ids(self.stage1_router):
            # a wave trains its own banks only: the router picks among those
            route_kwargs["allowed_bank_ids"] = self.active_banks

        bank_ids = None
        routed_mask = torch.zeros(seq_len, batch_size, dtype=torch.bool, device=hidden_states.device)
        with torch.no_grad():
            for doc_idx, (row, start, end) in enumerate(segments):
                # a document without turn spans is one turn
                spans = [(0, end - start)] if self.turn_spans is None else self.turn_spans[doc_idx]
                _, doc_bank_ids, doc_mask = self.stage1_router.route_turns(
                    hidden_states[start:end, row].detach(),
                    spans,
                    token_ids=None if token_ids is None else token_ids[start:end, row],
                    system_prefix_len=0 if self.system_prefix_lens is None else int(self.system_prefix_lens[doc_idx]),
                    **route_kwargs,
                )
                if bank_ids is None:
                    bank_ids = doc_bank_ids.new_zeros(seq_len, batch_size, doc_bank_ids.shape[-1])
                bank_ids[start:end, row] = doc_bank_ids
                routed_mask[start:end, row] = doc_mask

        if self.prm_active_mask is not None:
            # the data pipeline's mask is authoritative for [System + Tools]; the router adds "inside a turn"
            data_mask = _align(self.prm_active_mask, (seq_len, batch_size), "prm_active_mask").bool()
            routed_mask &= data_mask.to(routed_mask.device)
        self.prm_active_mask = routed_mask
        self.active_bank_ids = bank_ids

    def prm_inputs(
        self, hidden_states: torch.Tensor, sp_group: object | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(active_bank_ids [S, B, M], prm_active_mask [S, B])`` aligned to a mounted layer's hidden states:
        the full sequence, or with ``sp_group`` this rank's sequence shard of it."""
        if self.active_bank_ids is None or self.prm_active_mask is None:
            raise RuntimeError(
                f"PRM-V6 has no Stage-1 bank ids: router layer {self.router_layer_idx} did not run in this "
                "microbatch context and none were preset"
            )
        tokens = (hidden_states.shape[0] * sequence_parallel_size(sp_group), *hidden_states.shape[1:-1])
        device = hidden_states.device
        mask = local_sequence_shard(_align(self.prm_active_mask, tokens, "prm_active_mask").bool(), sp_group)
        bank_ids = local_sequence_shard(
            _align(self.active_bank_ids, tokens, "active_bank_ids", trailing_dims=1), sp_group
        )
        mask, bank_ids = mask.to(device), bank_ids.to(device)
        if self.active_banks is not None:
            outside = ~torch.isin(bank_ids[mask], torch.as_tensor(self.active_banks, device=bank_ids.device))
            if outside.any():
                raise RuntimeError(
                    f"Stage-1 routed {int(outside.sum())} active slots to banks outside the active wave "
                    f"{self.active_banks}; restrict the router to the wave's banks"
                )
        return bank_ids, mask

    def missing_layers(self) -> set[int]:
        """Mount layers whose PRM-V6 bypass has not run in this context."""
        return self.mount_layers - self.activated_layers


def causal_anchor_end(loss_mask: torch.Tensor, content_start: int, turn_end: int) -> int:
    """Where the Stage-1 anchor of a turn whose content is ``[content_start, turn_end)`` ends.

    The router pools ``[content_start, anchor_end)`` and only ``[anchor_end, turn_end)`` is PRM-active, so a token
    never reads bank ids pooled from itself or a later token (the inference sampler routes the same way: from the
    context before the tokens it generates).

    - A turn whose content opens with unsupervised tokens (``loss_mask == 0``) followed by supervised ones: the
      anchor is that unsupervised context, up to the first supervised token. This is a chat turn (its user / tool
      prompt, then the assistant response, which is PRM-active from its first token) and the continuation of a
      document that carries the end of its previous piece (``carry_prev_anchor_tokens``). The router pools the
      last ``turn_window`` (2,048) tokens of the anchor.
    - Otherwise (plain CPT text, or a response cut by a sample boundary, supervised from its first content token):
      a leading window of ``min(CPT_ANCHOR_MAX_TOKENS, max(1, len // CPT_ANCHOR_LEN_DIVISOR))`` tokens.

    A turn without content, or without any supervised token after its prompt, ends its anchor at ``turn_end``: no
    token of it is PRM-active.
    """
    if content_start >= turn_end:
        return turn_end
    supervised = loss_mask[content_start:turn_end] > 0
    if not bool(supervised[0]):
        first_supervised = supervised.nonzero(as_tuple=False)
        return turn_end if first_supervised.numel() == 0 else content_start + int(first_supervised[0, 0])
    window = min(CPT_ANCHOR_MAX_TOKENS, max(1, (turn_end - content_start) // CPT_ANCHOR_LEN_DIVISOR))
    return min(turn_end, content_start + window)


def chunk_reroute_spans(
    turn_start: int, turn_end: int, anchor_end: int, chunk_tokens: int
) -> list[tuple[int, int, int]]:
    """A causal turn as one span per ``chunk_tokens`` of its PRM-active part ``[anchor_end, turn_end)``.

    Chunk ``[c, c + chunk_tokens)`` becomes ``(turn_start, chunk_end, c)``: the router pools the turn's content
    before ``c`` (its last ``turn_window`` tokens) and activates only the chunk, so a long text is re-routed as its
    topic moves and no token reads bank ids pooled from itself or a later token. The chunks tile the active part,
    and the first one keeps the turn's own anchor. ``chunk_tokens <= 0``, or a part no longer than one chunk,
    leaves the turn as it is.
    """
    if chunk_tokens <= 0 or turn_end - anchor_end <= chunk_tokens:
        return [(turn_start, turn_end, anchor_end)]
    return [
        (turn_start, min(chunk_start + chunk_tokens, turn_end), chunk_start)
        for chunk_start in range(anchor_end, turn_end, chunk_tokens)
    ]


def packed_sample_documents(
    sample: "PackedCPTSample", chunk_reroute_tokens: int = 0
) -> tuple[list[int], list[list[tuple[int, int, int]]], list[int]]:
    """``(document offsets tiling [0, seq_len], turn spans per document, [System + Tools] length per document)``
    of one packed sample, the spans ``(turn_start, turn_end, anchor_end)`` relative to their document with the
    causal anchor of :func:`causal_anchor_end`. Tail padding is a last document without turns whose whole length
    is prefix, so it is neither pooled nor PRM-active.

    With ``chunk_reroute_tokens > 0`` the turns of plain-text documents (``sample.doc_kinds``) are split by
    :func:`chunk_reroute_spans`; a chat turn keeps its one per-turn route, as the inference sampler routes it.
    """
    seq_len = int(sample.input_ids.shape[0])
    bounds = [(int(start), int(end)) for start, end in sample.doc_boundaries]
    offsets = [int(offset) for offset in sample.cu_seqlens.tolist()]
    fill = offsets[-1]
    if bounds != list(zip(offsets[:-1], offsets[1:], strict=True)):
        raise ValueError(f"packed sample: doc_boundaries {bounds} are not the segments of cu_seqlens {offsets}")
    if fill != int(sample.num_real_tokens) or fill > seq_len:
        raise ValueError(
            f"packed sample: cu_seqlens end at {fill}, with {sample.num_real_tokens} real tokens of {seq_len}"
        )
    if len(sample.sys_lens) != len(bounds):
        raise ValueError(f"packed sample: {len(sample.sys_lens)} sys_lens for {len(bounds)} segments")

    if chunk_reroute_tokens < 0:
        raise ValueError(f"chunk_reroute_tokens must be >= 0, got {chunk_reroute_tokens}")
    if chunk_reroute_tokens and len(sample.doc_kinds) != len(bounds):
        raise ValueError(
            f"packed sample: chunk re-routing needs doc_kinds for its {len(bounds)} segments, "
            f"got {len(sample.doc_kinds)}"
        )

    sys_lens = [min(int(sys_len), end - start) for sys_len, (start, end) in zip(sample.sys_lens, bounds, strict=True)]
    spans: list[list[tuple[int, int, int]]] = [[] for _ in bounds]
    doc_idx = 0
    for turn_start, turn_end in sample.turn_spans:  # pack-global, in sequence order
        turn_start, turn_end = int(turn_start), int(turn_end)
        while doc_idx < len(bounds) and turn_start >= bounds[doc_idx][1]:
            doc_idx += 1
        if doc_idx == len(bounds) or not bounds[doc_idx][0] <= turn_start < turn_end <= bounds[doc_idx][1]:
            raise ValueError(f"packed sample: turn span {(turn_start, turn_end)} is not inside one of {bounds}")
        doc_start = bounds[doc_idx][0]
        content_start = max(turn_start, doc_start + sys_lens[doc_idx])
        anchor_end = causal_anchor_end(sample.loss_mask, content_start, turn_end)
        span = (turn_start - doc_start, turn_end - doc_start, anchor_end - doc_start)
        chunk_tokens = chunk_reroute_tokens if chunk_reroute_tokens and sample.doc_kinds[doc_idx] == "text" else 0
        spans[doc_idx].extend(chunk_reroute_spans(*span, chunk_tokens))

    if sample.prm_active_mask[fill:].any():
        raise ValueError("packed sample: prm_active_mask is set on padding")
    if fill < seq_len:
        offsets, spans, sys_lens = [*offsets, seq_len], [*spans, []], [*sys_lens, seq_len - fill]
    return offsets, spans, sys_lens


def _accepts_allowed_bank_ids(router: object) -> bool:
    """Whether ``router.route_turns`` can be restricted to the active wave's banks."""
    parameters = inspect.signature(router.route_turns).parameters
    return "allowed_bank_ids" in parameters or any(p.kind is p.VAR_KEYWORD for p in parameters.values())


def _align(tensor: torch.Tensor, tokens: tuple[int, ...], name: str, trailing_dims: int = 0) -> torch.Tensor:
    """``tensor`` in the ``[S, B]`` token layout of the hidden states, from ``[S, B]``, ``[B, S]`` or packed ``[T]``."""
    lead = tuple(tensor.shape[: tensor.dim() - trailing_dims])
    if lead == tokens:
        return tensor
    if len(lead) == 2 and lead[::-1] == tokens:
        return tensor.transpose(0, 1)
    if len(lead) == 1 and tokens == (lead[0], 1):
        return tensor.unsqueeze(1)
    raise ValueError(f"PRM-V6 {name} covers tokens {lead}, the microbatch's full sequence is {tokens} ([S, B])")


_STATE = threading.local()


def get_active_prm_context() -> PRMMicrobatchContext | None:
    """The innermost context this thread opened with :func:`prm_microbatch_context`, if any."""
    stack = _STATE.__dict__.get("stack")
    return stack[-1] if stack else None


@contextmanager
def prm_microbatch_context(ctx: PRMMicrobatchContext | None = None, **fields) -> Iterator[PRMMicrobatchContext]:
    """Make ``ctx`` (or a context built from ``fields``) the active PRM-V6 context of this thread for one
    microbatch forward. The lookahead residuals and the cumulative caps' running sums are dropped on exit, so no
    tensor (or graph) of this microbatch outlives it."""
    if ctx is None:
        ctx = PRMMicrobatchContext(**fields)
    elif fields:
        raise TypeError("pass a PRMMicrobatchContext or its fields, not both")
    stack = _STATE.__dict__.setdefault("stack", [])
    stack.append(ctx)
    try:
        yield ctx
    finally:
        stack.pop()
        ctx.lookahead_cache.clear()
        for block_cap in ctx.block_caps.values():
            block_cap.reset()
        ctx.block_caps.clear()


@contextmanager
def prm_bypass_disabled() -> Iterator[None]:
    """Run this thread's forwards with the PRM-V6 bypass off on purpose, in any mode: the white-box teacher and
    the step-0 baseline, which must share the student's ``train()`` mode. Mounted layers add nothing, record no
    EMA statistics and do not complain. Nests."""
    _STATE.bypass_disabled_depth = _STATE.__dict__.get("bypass_disabled_depth", 0) + 1
    try:
        yield
    finally:
        _STATE.bypass_disabled_depth -= 1


def is_prm_bypass_disabled() -> bool:
    """Whether this thread is inside :func:`prm_bypass_disabled`."""
    return _STATE.__dict__.get("bypass_disabled_depth", 0) > 0


def _reduce_pending_stats(centerer: CausalMeanCenterer, group: object) -> None:
    """Sum a centerer's pending raw sum and token count over ``group``, in place. Every rank enters the
    collective, whether or not it recorded a token."""
    if group is None or group.size() <= 1:
        return
    stats = torch.zeros(centerer.hidden_size + 1, dtype=torch.float64, device=centerer.ema_mean.device)
    if centerer._pending_sum is not None:
        stats[:-1] = centerer._pending_sum.to(stats.device)
        stats[-1] = centerer._pending_count
    dist.all_reduce(stats, group=group)
    centerer._pending_sum, centerer._pending_count = stats[:-1], float(stats[-1])


def commit_prm_centerer_emas(
    model: torch.nn.Module, reduce_group: object | None = None, extra_reduce_groups: Sequence[object] = ()
) -> int:
    """Fold the raw PRM statistics the mounted layers recorded since the last commit into every
    ``CausalMeanCenterer``'s EMA; call once after each ``optimizer.step()``. With ``reduce_group`` (the
    data-parallel group) the replicas average over all their tokens and keep identical EMAs; every rank of the
    group must call this. ``extra_reduce_groups`` are further groups to sum over, such as the TP group when each
    TP rank ran the bypass on its own sequence shard (a replicated table under sequence parallelism). Returns how
    many centerers moved."""
    centerers = [module for module in model.modules() if isinstance(module, CausalMeanCenterer)]
    moved = 0
    for centerer in centerers:
        # the sums commute: the extra groups first, then the centerer's own reduce over reduce_group
        for group in extra_reduce_groups:
            _reduce_pending_stats(centerer, group)
        moved += centerer.commit_pending_ema(reduce_group=reduce_group)
    return moved
