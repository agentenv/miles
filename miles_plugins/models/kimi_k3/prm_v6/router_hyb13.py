from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# A fitted router must see many more content turns than it has banks, or Sinkhorn balancing has too few points per
# centroid and duplicates or degenerates them: fit_from_pooled_turns refuses fewer than this many turns per bank.
MIN_TURNS_PER_BANK = 16


class InsufficientRouterTurnsError(ValueError):
    """Fewer pooled content turns than ``min_turns_per_bank * total_banks``: no router is fitted."""


class PooledTurns(NamedTuple):
    """The pooled content turns of one sequence: ``vectors`` ``[num_turns, hidden]`` float32, and per turn the
    number of PRM-active tokens ``route_turns`` marks for it (``active_tokens`` ``[num_turns]`` int64)."""

    vectors: torch.Tensor
    active_tokens: torch.Tensor


@dataclass(frozen=True)
class _DocSpan:
    """One packed document: tokens [start, end); its [System + Tools] prefix is [start, content_start)."""

    start: int
    end: int
    content_start: int


def _as_int_list(values: Sequence[int] | torch.Tensor) -> list[int]:
    if isinstance(values, torch.Tensor):
        return [int(v) for v in values.detach().cpu().view(-1).tolist()]
    return [int(v) for v in values]


def resolve_doc_spans(
    seq_len: int,
    system_prefix_len: int | Sequence[int] | torch.Tensor = 0,
    doc_boundaries: Sequence[tuple[int, int]] | None = None,
    cu_seqlens: Sequence[int] | torch.Tensor | None = None,
) -> list[_DocSpan] | None:
    """Resolve the documents packed into one sequence, or None for a single unpacked sequence.

    ``cu_seqlens`` is the Megatron PackedSeqParams layout ``[0, n0, n0 + n1, ...]``; ``doc_boundaries``
    lists ``(start, end)`` per document directly. ``system_prefix_len`` is one length applied to every
    document, or one length per document. Tokens outside every document (packing pad) stay inactive.
    """
    if doc_boundaries is not None and cu_seqlens is not None:
        raise ValueError("Pass doc_boundaries or cu_seqlens, not both")
    is_scalar_prefix = isinstance(system_prefix_len, int) or (
        isinstance(system_prefix_len, torch.Tensor) and system_prefix_len.dim() == 0
    )
    if doc_boundaries is None and cu_seqlens is None:
        if not is_scalar_prefix:
            raise ValueError("Per-document system_prefix_len needs doc_boundaries or cu_seqlens")
        return None

    if cu_seqlens is not None:
        cu = _as_int_list(cu_seqlens)
        if len(cu) < 2 or cu[0] != 0:
            raise ValueError(f"cu_seqlens must be [0, n0, n0 + n1, ...], got {cu}")
        bounds = list(zip(cu[:-1], cu[1:], strict=True))
    else:
        bounds = [(int(start), int(end)) for start, end in doc_boundaries]

    prefix_lens = [int(system_prefix_len)] * len(bounds) if is_scalar_prefix else _as_int_list(system_prefix_len)
    if len(prefix_lens) != len(bounds):
        raise ValueError(f"Got {len(prefix_lens)} system prefix lengths for {len(bounds)} documents")

    spans: list[_DocSpan] = []
    prev_end = 0
    for (start, end), prefix_len in zip(bounds, prefix_lens, strict=True):
        if not prev_end <= start <= end <= seq_len:
            raise ValueError(
                f"Document [{start}, {end}) must be ordered, non-overlapping and within the {seq_len}-token sequence"
            )
        if prefix_len < 0:
            raise ValueError(f"Negative system prefix length {prefix_len}")
        spans.append(_DocSpan(start=start, end=end, content_start=min(end, start + prefix_len)))
        prev_end = end
    return spans


def _active_start(span: tuple[int, ...], content_start: int, anchor_end: int) -> int:
    """First PRM-active position of a turn. A causal ``(turn_start, turn_end, anchor_end)`` turn activates only
    ``[anchor_end, turn_end)``: those tokens come after every token its bank ids were pooled from. A legacy
    ``(turn_start, turn_end)`` turn pools and activates its whole content (the anchor is the turn itself)."""
    return max(content_start, anchor_end) if len(span) > 2 else content_start


def _turn_content_bounds(
    span: tuple[int, ...],
    system_prefix_len: int | Sequence[int] | torch.Tensor,
    doc_spans: list[_DocSpan] | None,
) -> tuple[int, int, int]:
    """Return (content_start, anchor_end, turn_end) of a turn, confined to the document that holds it.

    A packed turn has to lie inside exactly one document; a turn (or its anchor) reaching over a
    document boundary would pool another document's tokens, so it is rejected instead of clipped.
    """
    turn_start, turn_end = int(span[0]), int(span[1])
    anchor_end = int(span[2]) if len(span) > 2 else turn_end
    if doc_spans is None:
        return max(int(system_prefix_len), turn_start), anchor_end, turn_end

    for doc in doc_spans:
        if doc.start <= turn_start and turn_end <= doc.end and turn_start < doc.end:
            if not turn_start <= anchor_end <= turn_end:
                raise ValueError(
                    f"Turn {tuple(span)} anchor_end leaves the turn inside document [{doc.start}, {doc.end})"
                )
            return max(doc.content_start, turn_start), anchor_end, turn_end
    if turn_end <= turn_start:
        return turn_start, turn_start, turn_start  # empty turn: nothing to pool or activate
    raise ValueError(f"Turn {tuple(span)} is not contained in a single packed document")


def content_turn_windows(
    turn_boundaries: Sequence[tuple[int, ...]], system_prefix_len: int = 0
) -> list[tuple[int, int]]:
    """``(content_start, content_end)`` of every turn of one unpacked sequence that has content to pool, in turn
    order: the turns ``fit`` / ``route_turns`` pool (a turn inside the ``[System + Tools]`` prefix has none). Its
    pooled vector reads only hidden states before ``content_end`` (the causal anchor), so a causal model's
    forward may stop at the largest ``content_end``."""
    windows = []
    for span in turn_boundaries:
        content_start, content_end, _ = _turn_content_bounds(span, system_prefix_len, None)
        if content_end > content_start:
            windows.append((content_start, content_end))
    return windows


class Hyb13Router(nn.Module):
    """Deterministic Stage-1 Hyb1+3 semantic router.

    Combines token IDF weighting, SoftWhite covariance projection, and Sinkhorn-Knopp
    balanced bank clustering. Performs causal per-turn routing over content tokens while
    guaranteeing that system prefix tokens bypass PRM entirely and appending future turns
    never alters historical turns' bank allocations.
    """

    def __init__(
        self,
        hidden_size: int,
        total_banks: int = 256,
        top_m: int = 4,
        turn_window: int = 2048,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.total_banks = total_banks
        self.top_m = top_m
        self.turn_window = turn_window
        self.eps = eps

        # Whitening buffers: mean and whitening transformation matrix
        self.register_buffer("softwhite_mean", torch.zeros(hidden_size, dtype=torch.float32))
        self.register_buffer("softwhite_proj", torch.eye(hidden_size, dtype=torch.float32))

        # Balanced cluster centroids and calibrated log-priors
        self.register_buffer("centroids", torch.zeros(total_banks, hidden_size, dtype=torch.float32))
        self.register_buffer("log_priors", torch.zeros(total_banks, dtype=torch.float32))

        # Optional token IDF weights buffer
        self.register_buffer("idf_weights", torch.empty(0, dtype=torch.float32))

    def _pool_turn(
        self,
        hs_f32: torch.Tensor,
        token_ids: torch.Tensor | None,
        content_start: int,
        content_end: int,
    ) -> torch.Tensor:
        """Pool the last ``turn_window`` content tokens of [content_start, content_end), IDF-weighted if fitted."""
        pool_start = max(content_start, content_end - self.turn_window)
        # only the pooled window is cast (a no-op on float32 input): a bf16 sequence never becomes float32 whole
        span_hs = hs_f32[pool_start:content_end].to(dtype=torch.float32)
        if token_ids is None or self.idf_weights.numel() == 0:
            return span_hs.mean(dim=0)
        span_tokens = token_ids[pool_start:content_end].to(hs_f32.device)
        weights = self.idf_weights[span_tokens].unsqueeze(-1).clamp(min=1e-5)
        return (span_hs * weights).sum(dim=0) / weights.sum(dim=0)

    def _allowed_bank_ids(self, allowed_bank_ids: Sequence[int] | torch.Tensor | None) -> list[int] | None:
        """Validate a wave's bank set; returns it sorted and de-duplicated, or None for all banks."""
        if allowed_bank_ids is None:
            return None
        allowed = sorted(set(_as_int_list(allowed_bank_ids)))
        out_of_range = [bank_id for bank_id in allowed if not 0 <= bank_id < self.total_banks]
        if out_of_range:
            raise ValueError(f"allowed_bank_ids {out_of_range} are outside [0, {self.total_banks})")
        if len(allowed) < self.top_m:
            raise ValueError(f"allowed_bank_ids holds {len(allowed)} distinct banks, top_m={self.top_m} needs more")
        return allowed

    def fit(
        self,
        hidden_states_list: Sequence[torch.Tensor],
        turn_boundaries_list: Sequence[Sequence[tuple[int, ...]]],
        token_ids_list: Sequence[torch.Tensor] | None = None,
        vocab_size: int | None = None,
        system_prefix_lens: Sequence[int | Sequence[int]] | None = None,
        num_iters: int = 20,
        sinkhorn_iters: int = 10,
        tau: float = 0.1,
        seed: int = 42,
        doc_boundaries_list: Sequence[Sequence[tuple[int, int]] | None] | None = None,
        cu_seqlens_list: Sequence[Sequence[int] | torch.Tensor | None] | None = None,
    ) -> None:
        """Fit IDF weights, SoftWhite projection, and Sinkhorn-Knopp balanced centroids.

        For packed sequences pass per-sequence ``doc_boundaries_list`` or ``cu_seqlens_list``
        (see :func:`resolve_doc_spans`); pooling then never crosses a document boundary.
        """
        torch.manual_seed(seed)

        # 1. Fit token IDF weights if token IDs are supplied
        if token_ids_list is not None and vocab_size is not None:
            self.fit_idf(token_ids_list, vocab_size)

        # 2. Pool turn representations across valid content windows
        pooled_turns: list[torch.Tensor] = []
        for seq_idx, (hidden_states, turn_boundaries) in enumerate(
            zip(hidden_states_list, turn_boundaries_list, strict=True)
        ):
            pooled = self.pool_sequence_turns(
                hidden_states,
                turn_boundaries,
                token_ids=None if token_ids_list is None else token_ids_list[seq_idx],
                system_prefix_len=0 if system_prefix_lens is None else system_prefix_lens[seq_idx],
                doc_boundaries=None if doc_boundaries_list is None else doc_boundaries_list[seq_idx],
                cu_seqlens=None if cu_seqlens_list is None else cu_seqlens_list[seq_idx],
            )
            pooled_turns.append(pooled.vectors)

        # 3. + 4. SoftWhite and Sinkhorn-Knopp clustering; the legacy entry keeps accepting any turn count
        self.fit_from_pooled_turns(
            torch.cat(pooled_turns, dim=0) if pooled_turns else torch.zeros(0, self.hidden_size),
            num_iters=num_iters,
            sinkhorn_iters=sinkhorn_iters,
            tau=tau,
            seed=seed,
            min_turns_per_bank=0,
        )

    @torch.no_grad()
    def fit_idf(self, token_ids_docs: Iterable[torch.Tensor], vocab_size: int) -> int:
        """Fit the token IDF weights from a stream of documents (one token id tensor each; any iterable, so a
        corpus never has to be held in memory). ``idf = log((docs + 1) / (doc_freq + 1)) + 1``. Returns the number
        of documents seen."""
        device = self.centroids.device
        doc_freq = torch.zeros(vocab_size, dtype=torch.float32, device=device)
        total_docs = 0
        for token_ids in token_ids_docs:
            total_docs += 1
            unique_tokens = torch.unique(token_ids.to(device))
            valid_tokens = unique_tokens[(unique_tokens >= 0) & (unique_tokens < vocab_size)]
            doc_freq[valid_tokens] += 1.0
        self.idf_weights = torch.log((float(total_docs) + 1.0) / (doc_freq + 1.0)) + 1.0
        return total_docs

    @torch.no_grad()
    def pool_sequence_turns(
        self,
        hidden_states: torch.Tensor,
        turn_boundaries: Sequence[tuple[int, ...]],
        token_ids: torch.Tensor | None = None,
        system_prefix_len: int | Sequence[int] | torch.Tensor = 0,
        doc_boundaries: Sequence[tuple[int, int]] | None = None,
        cu_seqlens: Sequence[int] | torch.Tensor | None = None,
    ) -> PooledTurns:
        """Pool every content turn of one sequence exactly as ``fit`` and ``route_turns`` do (same arguments as
        ``route_turns``; IDF-weighted once :meth:`fit_idf` ran). Only one ``[hidden]`` float32 vector per turn is
        kept, so the caller can free the ``[seq_len, hidden]`` hidden states right away and a streaming fit holds
        memory proportional to the number of turns, not to the corpus length. ``hidden_states`` may stop after the
        last pooled position (the largest ``content_end`` of :func:`content_turn_windows`) when the turns carry no
        packed documents."""
        device = self.centroids.device
        hs = hidden_states if hidden_states.device == device else hidden_states.to(device)
        doc_spans = resolve_doc_spans(
            seq_len=hs.shape[0],
            system_prefix_len=system_prefix_len,
            doc_boundaries=doc_boundaries,
            cu_seqlens=cu_seqlens,
        )
        vectors: list[torch.Tensor] = []
        active_tokens: list[int] = []
        for span in turn_boundaries:
            content_start, content_end, turn_end = _turn_content_bounds(span, system_prefix_len, doc_spans)
            if content_end <= content_start:
                continue
            vectors.append(self._pool_turn(hs, token_ids, content_start, content_end))
            active_tokens.append(max(0, turn_end - _active_start(span, content_start, content_end)))
        if not vectors:
            return PooledTurns(
                vectors=torch.zeros(0, self.hidden_size, dtype=torch.float32, device=device),
                active_tokens=torch.zeros(0, dtype=torch.int64),
            )
        return PooledTurns(
            vectors=torch.stack(vectors, dim=0), active_tokens=torch.tensor(active_tokens, dtype=torch.int64)
        )

    @torch.no_grad()
    def fit_from_pooled_turns(
        self,
        pooled_turns: torch.Tensor,
        *,
        num_iters: int = 20,
        sinkhorn_iters: int = 10,
        tau: float = 0.1,
        seed: int = 42,
        min_turns_per_bank: int = MIN_TURNS_PER_BANK,
    ) -> None:
        """Fit the SoftWhite projection, the Sinkhorn-Knopp balanced centroids and the log-priors on already pooled
        turn vectors ``[N, hidden]`` (from :meth:`pool_sequence_turns`). The IDF weights are not touched: fit them
        with :meth:`fit_idf` before pooling.

        Raises :class:`InsufficientRouterTurnsError` when ``N < min_turns_per_bank * total_banks`` (default
        ``16 * total_banks``): too few points per bank duplicate or degenerate centroids. Lowering
        ``min_turns_per_bank`` is for unit tests and the legacy :meth:`fit` only."""
        torch.manual_seed(seed)
        device = self.centroids.device
        h_matrix = pooled_turns.to(device=device, dtype=torch.float32)  # [N, H]
        num_samples = h_matrix.shape[0]
        if num_samples == 0:
            raise ValueError("No valid content turns found to fit Hyb1+3 router.")
        required = min_turns_per_bank * self.total_banks
        if num_samples < required:
            raise InsufficientRouterTurnsError(
                f"{num_samples} content turns cannot fit {self.total_banks} banks: at least "
                f"{min_turns_per_bank} x {self.total_banks} = {required} are required"
            )
        if h_matrix.shape[1] != self.hidden_size:
            raise ValueError(
                f"pooled turns are {h_matrix.shape[1]}-wide, the router's hidden size is {self.hidden_size}"
            )

        # 3. SoftWhite: Center and whiten covariance
        mean_vec = h_matrix.mean(dim=0)
        centered = h_matrix - mean_vec
        cov = torch.mm(centered.t(), centered) / float(max(1, num_samples - 1))
        cov = cov + torch.eye(self.hidden_size, device=device, dtype=torch.float32) * self.eps

        eigenvalues, eigenvectors = torch.linalg.eigh(cov)
        inv_sqrt_eigenvalues = torch.diag(1.0 / torch.sqrt(torch.clamp(eigenvalues, min=self.eps)))
        whitening_matrix = torch.mm(torch.mm(eigenvectors, inv_sqrt_eigenvalues), eigenvectors.t())

        whitened = torch.mm(centered, whitening_matrix.t())  # [N, H]

        # 4. Sinkhorn-Knopp balanced k-means clustering
        centroids, log_priors = self._sinkhorn_balanced_centroids(whitened, num_iters, sinkhorn_iters, tau)

        self.softwhite_mean.copy_(mean_vec)
        self.softwhite_proj.copy_(whitening_matrix)
        self.centroids.copy_(centroids)
        self.log_priors.copy_(log_priors)

    def _sinkhorn_balanced_centroids(
        self, whitened: torch.Tensor, num_iters: int, sinkhorn_iters: int, tau: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Balanced spherical k-means over whitened turns ``[N, H]``: ``(centroids [M, H], log_priors [M])``."""
        num_samples = whitened.shape[0]
        # Deterministically initialize centroids from whitened representations
        step = max(1, num_samples // self.total_banks)
        init_indices = [(i * step) % num_samples for i in range(self.total_banks)]
        centroids = whitened[init_indices].clone()
        centroids = F.normalize(centroids, p=2, dim=-1)

        target_col_sum = float(num_samples) / float(self.total_banks)
        for _ in range(num_iters):
            sim = torch.mm(whitened, centroids.t()) / max(tau, 1e-4)  # [N, M]
            sim_max, _ = sim.max(dim=-1, keepdim=True)
            p_matrix = torch.exp(sim - sim_max)

            # Sinkhorn balancing iterations
            for _ in range(sinkhorn_iters):
                row_sum = p_matrix.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                p_matrix = p_matrix / row_sum
                col_sum = p_matrix.sum(dim=0, keepdim=True).clamp(min=1e-8)
                p_matrix = p_matrix * (target_col_sum / col_sum)

            row_sum = p_matrix.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            p_matrix = p_matrix / row_sum

            # Update centroids with balanced soft assignments
            new_centroids = torch.mm(p_matrix.t(), whitened)
            centroids = F.normalize(new_centroids, p=2, dim=-1)

        # Calibrate log-priors
        empirical_counts = p_matrix.sum(dim=0).clamp(min=1e-6)
        log_priors = torch.log(empirical_counts / empirical_counts.sum())
        return centroids, log_priors

    def _disallowed_mask(self, allowed: list[int] | None) -> torch.Tensor | None:
        """``[total_banks]`` True for every bank outside the wave's ``allowed`` set; None routes over all banks."""
        if allowed is None:
            return None
        disallowed_mask = torch.ones(self.total_banks, dtype=torch.bool, device=self.centroids.device)
        disallowed_mask[torch.tensor(allowed, dtype=torch.long, device=self.centroids.device)] = False
        return disallowed_mask

    def _route_pooled(self, pooled: torch.Tensor, disallowed_mask: torch.Tensor | None) -> torch.Tensor:
        """The ``top_m`` banks of one pooled turn ``[hidden]``, sorted ascending: SoftWhite, then cosine scores plus
        the calibrated log-priors. ``route_turns`` and ``route_pooled_turns`` share it, so both route bit-identically.
        """
        # SoftWhite centering and projection
        centered = pooled - self.softwhite_mean
        whitened = torch.matmul(self.softwhite_proj, centered)

        # Cosine similarity + calibrated log-priors
        scores = torch.matmul(self.centroids, whitened) + self.log_priors
        if disallowed_mask is not None:
            scores = scores.masked_fill(disallowed_mask, float("-inf"))

        _, top_indices = torch.topk(scores, k=min(self.top_m, self.total_banks))
        sorted_bank_ids, _ = torch.sort(top_indices)
        return sorted_bank_ids

    @torch.no_grad()
    def route_pooled_turns(
        self, pooled_turns: torch.Tensor, allowed_bank_ids: Sequence[int] | torch.Tensor | None = None
    ) -> torch.Tensor:
        """``[N, top_m]`` banks of pooled turns ``[N, hidden]`` (from :meth:`pool_sequence_turns`), each row
        element-wise equal to the ``turn_bank_ids`` row ``route_turns`` returns for the same turn."""
        disallowed_mask = self._disallowed_mask(self._allowed_bank_ids(allowed_bank_ids))
        bank_ids = torch.zeros((pooled_turns.shape[0], self.top_m), dtype=torch.long, device=pooled_turns.device)
        for row, pooled in enumerate(pooled_turns):
            bank_ids[row] = self._route_pooled(pooled.to(dtype=torch.float32), disallowed_mask)
        return bank_ids

    def route_turns(
        self,
        hidden_states: torch.Tensor,
        turn_boundaries: Sequence[tuple[int, ...]],
        token_ids: torch.Tensor | None = None,
        system_prefix_len: int | Sequence[int] | torch.Tensor = 0,
        doc_boundaries: Sequence[tuple[int, int]] | None = None,
        cu_seqlens: Sequence[int] | torch.Tensor | None = None,
        allowed_bank_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute causal per-turn active bank allocations and token masks.

        Args:
            hidden_states: [seq_len, hidden_size] float or half tensor.
            turn_boundaries: list of (turn_start, turn_end) or (turn_start, turn_end, anchor_end),
                in positions of the (packed) sequence. A turn's banks are pooled from its content up to
                anchor_end. With an explicit anchor_end only [anchor_end, turn_end) is PRM-active, so no
                active token's banks depend on itself or a later token (strictly causal, as at inference);
                a 2-tuple keeps the legacy behaviour: anchor_end = turn_end and the whole content is active.
            token_ids: optional [seq_len] token ID tensor for IDF weighting.
            system_prefix_len: tokens in [0, system_prefix_len) are forced inactive. With packed
                documents: one length for every document, or one length per document, each counted
                from its own document start.
            doc_boundaries: optional (start, end) per packed document.
            cu_seqlens: optional [0, n0, n0 + n1, ...] packed layout; alternative to doc_boundaries.
            allowed_bank_ids: the banks of the current wave (e.g. ``range(64, 128)`` for Wave 2). Every
                other bank's score is set to -inf before top-m, so every returned bank ID, including the
                placeholder IDs of inactive turns / tokens, lies in this set. Needs at least ``top_m``
                distinct IDs, all in [0, total_banks). None routes over all banks.

        With packed documents every turn is confined to its own document: the [System + Tools]
        prefix of each document is PRM-off, pooling reads only that document's tokens, and a turn
        crossing a document boundary raises ValueError.

        Returns:
            turn_bank_ids: [num_turns, top_m] sorted ascending per turn.
            token_bank_ids: [seq_len, top_m] bank IDs per token.
            prm_active_mask: [seq_len] bool mask (False for system prefix tokens).
        """
        seq_len = hidden_states.shape[0]
        device = hidden_states.device
        num_turns = len(turn_boundaries)
        doc_spans = resolve_doc_spans(seq_len, system_prefix_len, doc_boundaries, cu_seqlens)

        allowed = self._allowed_bank_ids(allowed_bank_ids)
        if allowed is None:
            disallowed_mask = None
            # placeholder IDs of PRM-off positions: banks 0..top_m-1 for a prefix-only turn, 0 for a token
            dummy_turn_bank_ids = torch.arange(self.top_m, dtype=torch.long, device=device)
            inactive_token_bank_ids = torch.zeros(self.top_m, dtype=torch.long, device=device)
        else:
            disallowed_mask = self._disallowed_mask(allowed)
            # placeholders stay inside the wave too, so a masked-off position never addresses a foreign bank
            dummy_turn_bank_ids = torch.tensor(allowed[: self.top_m], dtype=torch.long, device=device)
            inactive_token_bank_ids = dummy_turn_bank_ids

        turn_bank_ids = torch.zeros((num_turns, self.top_m), dtype=torch.long, device=device)
        token_bank_ids = inactive_token_bank_ids.repeat(seq_len, 1)
        prm_active_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)

        hs_f32 = hidden_states.to(dtype=torch.float32)

        for turn_idx, span in enumerate(turn_boundaries):
            content_start, content_end, turn_end = _turn_content_bounds(span, system_prefix_len, doc_spans)

            if content_end <= content_start:
                # Turn lies entirely inside system/tool prefix; assign default dummy bank IDs
                turn_bank_ids[turn_idx] = dummy_turn_bank_ids
                continue

            # Pool only the last turn_window valid content tokens
            pooled = self._pool_turn(hs_f32, token_ids, content_start, content_end)
            sorted_bank_ids = self._route_pooled(pooled, disallowed_mask)
            turn_bank_ids[turn_idx] = sorted_bank_ids

            # Mark the turn's tokens after its anchor (all of its content for a legacy 2-tuple) as active
            active_start = _active_start(span, content_start, content_end)
            if turn_end > active_start:
                prm_active_mask[active_start:turn_end] = True
                token_bank_ids[active_start:turn_end] = sorted_bank_ids

        # Enforce exact system + tool prefix PRM = OFF (per document when packed)
        prefix_ranges = (
            [(0, int(system_prefix_len))]
            if doc_spans is None
            else [(doc.start, doc.content_start) for doc in doc_spans]
        )
        for prefix_start, prefix_end in prefix_ranges:
            if prefix_end > prefix_start:
                prm_active_mask[prefix_start:prefix_end] = False
                token_bank_ids[prefix_start:prefix_end] = inactive_token_bank_ids

        return turn_bank_ids, token_bank_ids, prm_active_mask
