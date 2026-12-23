# miles/backends/megatron_utils/prm_cpt_trainer.py
"""Ray-free torchrun CPT and OPD trainer for PreRouteMem-V6 (PRM-V6).

Default entry: the real Megatron Kimi-K3.1 (93 / 16 / 4 layers) with causal-LM cross entropy on native JSONL (or
uint32 mmap) corpora. That path is CUDA-only (Megatron, Transformer Engine); ``--synthetic-smoke`` runs the small
isomorphic CPU model instead and is never entered implicitly.

Lifecycle of one wave:
1. Fill: active wave banks (HostSparseAdamW, synced across the expert-DP replicas) and the dense PRM Reader
   (AdamW) train; the backbone is frozen. The CausalMeanCenterer EMA follows the raw PRM outputs.
2. Polish (Wave 1 only): the mounted layers' pre_attn unfreezes. Nothing is sealed here.
3. int4_sym_g32 export: every rank exports the bank shards it holds, rank 0 assembles slot stripes and writes
   ``prm_manifest.json``. A checkpoint with phase ``export_done`` follows; ``--cpt-only`` stops here.
4. White-box OPD: sparse moments are zeroed, the Reader and the EMA freeze, the student replays the recorded
   Stage-1 banks while the pointer-swapped teacher runs without PRM. Per-bank p95 D_KL goes to
   ``opd_kl_report.json``. An OPD that misses the KL threshold, distills no token or runs out of replay leaves
   the wave in phase ``opd_failed`` (checkpointed, not sealed, not exported again) and ``main`` returns
   ``EXIT_OPD_GATE_FAILED``; a relaunch with ``--resume`` continues that OPD.
5. Seal (Wave 1 only, after a passed OPD and the optional long-context gate): the SHA-256 of the whole sealed
   dense state (pre_attn + Reader + EMA, ``compute_sealed_dense_sha256``) and the state itself are written.
   Waves 2-4 load that state, keep it frozen and verify it at every checkpoint.
6. Checkpoints: every rank writes its own dual-slot NVMe shard (sparse optimizer, dense state, data cursor,
   topology); ``--resume`` loads the newest step all ranks hold.

Host optimizer: with more than one expert-DP replica the sparse optimizer holds EDP ZeRO-1 state (each replica
the FP32 master and moments of its own slot rows), and its write-back is awaited on entering the first mounted
layer, so the host update overlaps the frozen early layers of the next forward.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import logging
import math
import os
import resource
import shutil
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from miles.backends.megatron_utils.prm_launch_guards import (
    DEFAULT_LR_PRE_ATTN,
    DEFAULT_OPD_KL_MODE,
    EXIT_LONG_CONTEXT_GATE_FAILED,
    EXIT_OPD_GATE_FAILED,
    OPD_KL_MODES,
    check_trainer_production_launch,
)
from miles.backends.megatron_utils.prm_whitebox_opd import (
    DEFAULT_MAX_SAMPLES_PER_BANK,
    DEFAULT_MOUNTED_LAYERS,
    ChunkedVocabParallelKL,
    DualLevelOPDReplayContext,
    OPDReplayJSONLDataset,
    OPDReplaySample,
    PerBankKLAccumulator,
    PointerSwapWhiteBoxTeacher,
    validate_and_prepare_opd_replay,
    write_opd_kl_report,
)
from miles.data.jsonl_cpt_stream import JSONLCPTStreamDataset, PackedCPTSample
from miles.data.streaming_uint32_mmap import StreamingUint32MmapDataset
from miles_plugins.models.kimi_k3.prm_v6.freeze_and_cutoff import (
    _pre_attn_named_parameters,  # the owner of "which parameters are pre_attn"
)
from miles_plugins.models.kimi_k3.prm_v6.freeze_and_cutoff import (
    OPD_STAGES,
    apply_prm_stage_freeze,
    compute_model_frozen_params_sha256,
    compute_pre_attn_sha256,
    compute_sealed_dense_sha256,
    iter_transformer_layers,
    resolve_prm_mounted_layers,
)
from miles_plugins.models.kimi_k3.prm_v6.peer_swiglu import (
    BlockAttnResCumulativeCap,
    CausalMeanCenterer,
    PeerSwiGLUMemoryTable,
    PRMV6Layer,
)
from miles_plugins.models.kimi_k3.prm_v6.pkm_lookahead import PKMLookaheadReader
from miles_plugins.models.kimi_k3.prm_v6.quant_int4_g32 import (
    DEFAULT_MIN_SQNR_DB,
    MANIFEST_FILENAME,
    _manifest_sqnr_db,
    _sqnr_db_from_power,
    _SqnrLedger,
    dequantize_int4_sym_g32,
    export_prm_manifest_and_archive,
)
from miles_plugins.models.kimi_k3.prm_v6.runtime_context import (
    PRMMicrobatchContext,
    causal_anchor_end,
    commit_prm_centerer_emas,
    prm_bypass_disabled,
    prm_microbatch_context,
)
from miles_plugins.models.kimi_k3.prm_v6.sharding import edp_host_slot_range
from miles_plugins.optim.host_sparse_adamw import HostSparseAdamW
from miles_plugins.optim.nvme_dual_slot_ckpt import (
    DataloaderCursor,
    DualSlotNVMeCheckpointer,
    ShardTopology,
    compute_seen_hashes_digest,
    find_common_consistent_snapshot_across_ranks,
)

logger = logging.getLogger(__name__)

__all__ = [
    "EXIT_LONG_CONTEXT_GATE_FAILED",
    "EXIT_OPD_GATE_FAILED",
    "CPTMicrobatch",
    "OPDReplayJSONLDataset",
    "PRMCPTConfig",
    "PRMCPTTrainer",
    "PRMTokenModelAdapter",
    "build_arg_parser",
    "compute_pre_attn_sha256",
    "compute_sealed_dense_sha256",
    "main",
    "masked_lm_cross_entropy",
    "microbatch_from_packed_sample",
]

EXPORT_PARTS_DIR = ".rank_parts"
# ``phase`` of ``prm_manifest.json``: what the archive's banks have been through. yeto's Stage 5 merges only an
# ``opd_done`` archive of a wave that ran OPD.
EXPORT_PHASE_CPT_DONE, EXPORT_PHASE_OPD_DONE = "cpt_done", "opd_done"
STAGE2_METRICS_SCHEMA = "miles.prm_v6.stage2_metrics/v1"
STAGE2_OOM_MARKER_SCHEMA = "miles.prm_v6.stage2_oom_marker/v1"
LONG_CONTEXT_GATE_SCHEMA = "miles.prm_v6.long_context_gate/v1"
# Context lengths a long-context regression report must cover before Wave 1 may seal.
LONG_CONTEXT_GATE_CONTEXTS = ("64k", "256k")
# Phases a wave is left in when a gate refused it; both are checkpointed and resumable, neither is ``completed``.
PHASE_OPD_FAILED, PHASE_SEAL_BLOCKED = "opd_failed", "seal_blocked"
OPD_PHASES = ("opd", PHASE_OPD_FAILED, PHASE_SEAL_BLOCKED, "opd_done", "completed")
OPD_FAILURE_REPLAY_EXHAUSTED = "replay_exhausted"
OPD_FAILURE_NO_TOKENS = "no_tokens_distilled"
OPD_FAILURE_KL_THRESHOLD = "kl_above_threshold"
GIB = float(1 << 30)


# ----------------------------------------------------------------------------------------------------
# Microbatches
# ----------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class CPTMicrobatch:
    """One packed ``[T]`` token sequence with what ``PRMMicrobatchContext`` needs to route it.

    ``cu_seqlens`` tile ``[0, T]`` (padding is a trailing pseudo-document with PRM off). A JSONL microbatch keeps
    its ``packed_sample``, from which ``PRMMicrobatchContext.from_packed_sample`` derives the documents and turn
    spans; a single-document microbatch (uint32 corpus, OPD replay) carries ``turn_spans`` (``(start, end)`` per
    turn, which Stage-1 routing gets with a causal anchor, see ``_causal_turn_spans``) and ``system_prefix_lens``
    per document itself. ``active_bank_ids`` is preset for OPD replay only: its recorded bank ids and mask are
    replayed, nothing is routed.
    """

    input_ids: torch.Tensor
    labels: torch.Tensor
    loss_mask: torch.Tensor
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    turn_spans: list[list[tuple[int, int]]]
    system_prefix_lens: list[int]
    prm_active_mask: torch.Tensor
    num_real_tokens: int
    doc_hashes: list[int] = dataclasses.field(default_factory=list)
    active_bank_ids: torch.Tensor | None = None
    sample_mode: str = ""
    routed_experts: torch.Tensor | None = None
    packed_sample: PackedCPTSample | None = None

    def to(self, device: torch.device) -> CPTMicrobatch:
        def moved(owner: Any) -> dict[str, Any]:
            return {  # config-access-exempt: attribute selected at runtime from dataclass field name
                field.name: (
                    value.to(device) if isinstance(value := getattr(owner, field.name), torch.Tensor) else value
                )
                for field in dataclasses.fields(owner)
            }

        fields = moved(self)
        if self.packed_sample is not None:
            fields["packed_sample"] = PackedCPTSample(**moved(self.packed_sample))
        return CPTMicrobatch(**fields)


def microbatch_from_packed_sample(sample: PackedCPTSample) -> CPTMicrobatch:
    """The JSONL packer's sample as the model's inputs. Its documents, turn spans and ``[System + Tools]``
    lengths are read from ``packed_sample`` by ``PRMMicrobatchContext.from_packed_sample``, their one owner."""
    seq_len = int(sample.input_ids.numel())
    cu_seqlens = sample.cu_seqlens.to(torch.int32)
    if int(cu_seqlens[-1]) < seq_len:  # the attention also treats the padding as one more document
        cu_seqlens = torch.cat([cu_seqlens, cu_seqlens.new_tensor([seq_len])])
    return CPTMicrobatch(
        input_ids=sample.input_ids,
        labels=sample.labels,
        loss_mask=sample.loss_mask,
        position_ids=sample.position_ids,
        cu_seqlens=cu_seqlens,
        turn_spans=[],
        system_prefix_lens=[],
        prm_active_mask=sample.prm_active_mask,
        num_real_tokens=int(sample.num_real_tokens),
        doc_hashes=[int(doc_hash) for doc_hash in sample.doc_hashes],
        packed_sample=sample,
    )


def _single_document_microbatch(
    token_ids: torch.Tensor,
    prm_active_mask: torch.Tensor,
    turn_spans: Sequence[tuple[int, int]],
    system_prefix_len: int,
    pad_multiple: int = 1,
    **fields: Any,
) -> CPTMicrobatch:
    """One document as a microbatch, right-padded (PRM off) to a multiple of ``pad_multiple`` tokens."""
    num_tokens = int(token_ids.numel())
    padded = -(-num_tokens // pad_multiple) * pad_multiple
    pad = padded - num_tokens
    labels = torch.full((padded,), -100, dtype=torch.long)
    labels[: num_tokens - 1] = token_ids[1:]
    loss_mask = torch.zeros(padded, dtype=torch.float32)
    loss_mask[: num_tokens - 1] = 1.0
    cu, spans, sys_lens = [0, num_tokens], [list(turn_spans)], [int(system_prefix_len)]
    if pad:
        cu, spans, sys_lens = [*cu, padded], [*spans, []], [*sys_lens, pad]
    position_ids = torch.cat([torch.arange(num_tokens), torch.arange(pad)])
    return CPTMicrobatch(
        input_ids=F.pad(token_ids.long(), (0, pad)),
        labels=labels,
        loss_mask=loss_mask,
        position_ids=position_ids,
        cu_seqlens=torch.tensor(cu, dtype=torch.int32),
        turn_spans=spans,
        system_prefix_lens=sys_lens,
        prm_active_mask=F.pad(prm_active_mask.bool(), (0, pad)),
        num_real_tokens=num_tokens,
        **fields,
    )


def _causal_turn_spans(microbatch: CPTMicrobatch) -> list[list[tuple[int, int, int]]]:
    """A microbatch's own per-document ``(turn_start, turn_end)`` spans as the causal
    ``(turn_start, turn_end, anchor_end)`` Stage-1 routes on, the anchor from ``causal_anchor_end`` (the owner of
    that rule, which the packed JSONL path applies too): the router pools ``[content_start, anchor_end)`` and only
    ``[anchor_end, turn_end)`` is PRM-active, so no token reads bank ids pooled from itself or a later token of
    its turn. A span that already carries its anchor is kept."""
    offsets = [int(offset) for offset in microbatch.cu_seqlens.tolist()]
    causal = []
    for doc_start, spans, sys_len in zip(
        offsets[:-1], microbatch.turn_spans, microbatch.system_prefix_lens, strict=True
    ):
        doc_spans = []
        for span in spans:
            turn_start, turn_end = int(span[0]), int(span[1])
            if len(span) > 2:
                doc_spans.append((turn_start, turn_end, int(span[2])))
                continue
            content_start = doc_start + max(turn_start, int(sys_len))
            anchor_end = causal_anchor_end(microbatch.loss_mask, content_start, doc_start + turn_end) - doc_start
            doc_spans.append((turn_start, turn_end, anchor_end))
        causal.append(doc_spans)
    return causal


def microbatch_from_opd_sample(
    sample: OPDReplaySample, pad_multiple: int = 1, filler_bank_id: int | None = None
) -> CPTMicrobatch:
    """An OPD replay sequence with its recorded Stage-1 bank ids preset.

    Rows of inactive and padding tokens are filler (the replay writes 0). PRM masks their output, but the sparse
    table still looks their banks up, and a rank-sharded table holds the current wave's banks only: pass a bank
    of that wave as ``filler_bank_id``.
    """
    pad = -(-int(sample.token_ids.numel()) // pad_multiple) * pad_multiple - int(sample.token_ids.numel())
    bank_ids = F.pad(sample.prm_stage1_bank_ids, (0, 0, 0, pad)).clone()  # never write into the sample
    if filler_bank_id is not None:
        bank_ids[~F.pad(sample.prm_active_mask.bool(), (0, pad))] = filler_bank_id
    return _single_document_microbatch(
        sample.token_ids,
        sample.prm_active_mask,
        turn_spans=sample.turn_spans,
        system_prefix_len=0,
        pad_multiple=pad_multiple,
        active_bank_ids=bank_ids,
        sample_mode=sample.mode,
        routed_experts=sample.routed_experts,
    )


class Uint32CPTStream:
    """``StreamingUint32MmapDataset`` documents as microbatches: document ``i`` belongs to DP rank
    ``i % dp_world_size`` and is cut into ``seq_len`` windows. The cursor counts the windows this rank emitted;
    resuming replays the index up to it."""

    def __init__(self, dataset: StreamingUint32MmapDataset, seq_len: int, dp_rank: int = 0, dp_world_size: int = 1):
        self.dataset = dataset
        self.seq_len = seq_len
        self.dp_rank = dp_rank
        self.dp_world_size = dp_world_size
        self.windows_emitted = 0
        self._skip = 0

    def __iter__(self) -> Iterator[CPTMicrobatch]:
        emitted = 0
        for doc_idx, doc in enumerate(self.dataset):
            if doc_idx % self.dp_world_size != self.dp_rank:
                continue
            tokens, mask = doc["input_ids"], doc["prm_active_mask"]
            for start in range(0, int(tokens.numel()), self.seq_len):
                end = min(start + self.seq_len, int(tokens.numel()))
                if end - start < 2:
                    continue
                emitted += 1
                if emitted <= self._skip:
                    continue
                spans = [
                    (max(s, start) - start, min(e, end) - start) for s, e in doc["turn_spans"] if s < end and e > start
                ]
                self.windows_emitted = emitted
                yield _single_document_microbatch(
                    tokens[start:end],
                    mask[start:end],
                    turn_spans=spans,
                    system_prefix_len=max(0, min(int(doc["system_prefix_len"]), end) - start),
                    doc_hashes=[int(doc["doc_hash64"])] if start == 0 else [],
                )

    def state_dict(self) -> dict[str, Any]:
        return {"windows_emitted": self.windows_emitted, "dp_rank": self.dp_rank, "dp_world_size": self.dp_world_size}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (state["dp_rank"], state["dp_world_size"]) != (self.dp_rank, self.dp_world_size):
            raise ValueError(f"uint32 stream cursor {state} was written under another DP layout")
        self._skip = self.windows_emitted = int(state["windows_emitted"])


def _stream_cursor_state(stream: Any) -> dict[str, Any] | None:
    """A stream's resume cursor as a checkpoint stores it. The JSONL corpus stream leaves its dedup hash set out
    (8 bytes per document seen, about 1 GB per shard at 10^8 documents): its digest is stored and the set is
    rebuilt on resume by a hash-only replay up to the cursor."""
    if isinstance(stream, TPBroadcastStream):
        return None if stream.stream is None else _stream_cursor_state(stream.stream)
    if isinstance(stream, JSONLCPTStreamDataset):
        return stream.state_dict(include_seen_hashes=False)
    return stream.state_dict()


class TPBroadcastStream:
    """Only the TP group's source rank reads the corpus; the other TP ranks receive each of its microbatches, so
    one node tokenizes once and all its TP ranks see the same tokens."""

    def __init__(self, stream: Any | None, tp_group: Any, src_rank: int) -> None:
        self.stream = stream
        self.tp_group = tp_group
        self.src_rank = src_rank
        self._iterator = iter(stream) if stream is not None else None

    def __iter__(self) -> TPBroadcastStream:
        return self

    def __next__(self) -> Any:
        payload = [next(self._iterator, None) if self._iterator is not None else None]
        dist.broadcast_object_list(payload, src=self.src_rank, group=self.tp_group)
        if payload[0] is None:
            raise StopIteration
        return payload[0]

    def state_dict(self) -> dict[str, Any] | None:
        return _stream_cursor_state(self)

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if self.stream is not None and state is not None:
            self.stream.load_state_dict(state)
            self._iterator = iter(self.stream)


# ----------------------------------------------------------------------------------------------------
# Loss and model adapter
# ----------------------------------------------------------------------------------------------------


def masked_lm_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
    vocab_parallel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal-LM cross entropy over ``[T, V]`` logits: ``(mean over the counted tokens, their count)``.

    A token counts when its label is not ``-100`` and its ``loss_mask`` is set. ``vocab_parallel`` logits hold
    this TP rank's vocabulary shard and go through Megatron's vocab-parallel cross entropy.
    """
    weight = (labels != -100).to(torch.float32)
    if loss_mask is not None:
        weight = weight * loss_mask.to(torch.float32)
    if vocab_parallel:
        from megatron.core import tensor_parallel  # CUDA-only Megatron path

        per_token = tensor_parallel.vocab_parallel_cross_entropy(
            logits.float().unsqueeze(1), labels.clamp_min(0).unsqueeze(1)
        ).squeeze(1)
    else:
        per_token = F.cross_entropy(logits.float(), labels, ignore_index=-100, reduction="none")
    count = weight.sum()
    return (per_token * weight).sum() / count.clamp_min(1.0), count


def stack_forward_logits(module: nn.Module, microbatch: CPTMicrobatch) -> torch.Tensor:
    """``[T, V]`` logits of a model that maps ``[S, B]`` token ids to ``[S, B, V]`` (the CPU layer stacks)."""
    return module(microbatch.input_ids.unsqueeze(1))[:, 0]


def megatron_forward_logits(module: nn.Module, microbatch: CPTMicrobatch) -> torch.Tensor:
    """``[T, V / TP]`` logits of a Megatron ``GPTModel``; K3.1's DSA needs one packed THD sequence."""
    from megatron.core.packed_seq_params import PackedSeqParams  # CUDA-only Megatron path

    cu_seqlens = microbatch.cu_seqlens.to(torch.int32)
    max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max())
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_kv=max_seqlen,
    )
    logits = module(
        input_ids=microbatch.input_ids.unsqueeze(0),
        position_ids=microbatch.position_ids.unsqueeze(0),
        attention_mask=None,
        packed_seq_params=packed,
    )
    return logits[0]


class PRMTokenModelAdapter:
    """Drives a token-in, logits-out model whose ``KimiK3TransformerLayer`` stack reads ``PRMMicrobatchContext``.

    ``prm_config`` carries the layout ``get_kimi_k3_spec`` resolved (``prm_mount_layers``,
    ``prm_router_layer_idx``, ``prm_cutoff_layer_idx``, ``prm_active_banks``); by default the module's config.
    """

    def __init__(
        self,
        module: nn.Module,
        *,
        stage1_router: Any | None = None,
        prm_config: Any | None = None,
        forward_fn: Callable[[nn.Module, CPTMicrobatch], torch.Tensor] = stack_forward_logits,
        vocab_parallel: bool = False,
        sequence_pad_multiple: int = 1,
        chunk_reroute_tokens: int = 0,
    ) -> None:
        self.module = module
        self.stage1_router = stage1_router
        self.prm_config = prm_config if prm_config is not None else module.config
        self.forward_fn = forward_fn
        self.vocab_parallel = vocab_parallel
        self.sequence_pad_multiple = sequence_pad_multiple
        # > 0: long plain-text turns of packed JSONL samples are re-routed chunk by chunk (chat turns are not)
        self.chunk_reroute_tokens = chunk_reroute_tokens
        self.last_context: PRMMicrobatchContext | None = None
        # What must have happened before a mounted layer reads the sparse table (the trainer sets it to the
        # sparse optimizer's wait_for_weights). The layers call it on entering the first mounted layer; a stack
        # whose layers do not is detected on its first forward and gets the call before every later forward.
        self.before_first_mount_cb: Callable[[], None] | None = None
        self._layers_call_first_mount_hook: bool | None = None

    @property
    def mount_layers(self) -> tuple[int, ...]:
        return tuple(sorted(self.prm_config.prm_mount_layers))

    def context(self, microbatch: CPTMicrobatch, wave_banks: Sequence[int], **overrides: Any) -> PRMMicrobatchContext:
        """The microbatch's PRM context. Active tokens may only address ``wave_banks``; the context hands them
        to the Stage-1 router as its allowed banks."""
        routed = microbatch.active_bank_ids is None
        if routed and self.stage1_router is None:
            raise RuntimeError("CPT needs a Stage-1 router: the microbatch carries no recorded bank ids")
        if microbatch.packed_sample is not None and routed:
            ctx = PRMMicrobatchContext.from_packed_sample(
                self.prm_config,
                microbatch.packed_sample,
                stage1_router=self.stage1_router,
                **{"chunk_reroute_tokens": self.chunk_reroute_tokens, **overrides},
            )
            ctx.active_banks = list(wave_banks)
            return ctx
        fields: dict[str, Any] = dict(
            prm_active_mask=microbatch.prm_active_mask,
            cu_seqlens=microbatch.cu_seqlens,
            token_ids=microbatch.input_ids,
            active_banks=list(wave_banks),
        )
        if routed:
            fields.update(
                turn_spans=_causal_turn_spans(microbatch),
                system_prefix_lens=microbatch.system_prefix_lens,
                stage1_router=self.stage1_router,
            )
        else:
            fields["active_bank_ids"] = microbatch.active_bank_ids
        fields.update(overrides)
        return PRMMicrobatchContext.from_config(self.prm_config, **fields)

    def forward_logits(
        self, microbatch: CPTMicrobatch, wave_banks: Sequence[int], *, prm: bool = True, **context_overrides: Any
    ) -> torch.Tensor:
        """``[T, V]`` logits. With ``prm`` the forward runs inside a PRM context and every mounted layer must
        have run its bypass. Without, the bypass is switched off on purpose (the white-box teacher, the step-0
        baseline): the mounted layers add nothing and record no EMA statistics, in ``train()`` mode too."""
        if not prm:
            with prm_bypass_disabled():
                return self.forward_fn(self.module, microbatch)
        ctx = self.context(microbatch, wave_banks, **context_overrides)
        wait_cb = self.before_first_mount_cb
        if wait_cb is not None and self._layers_call_first_mount_hook is False:
            wait_cb()  # these layers do not call the hook: the table must be ready before the forward starts
        elif wait_cb is not None:
            ctx.before_first_mount_cb = wait_cb
        with prm_microbatch_context(ctx):
            logits = self.forward_fn(self.module, microbatch)
        if wait_cb is not None and self._layers_call_first_mount_hook is not False:
            # the very first forward has no update in flight, so nothing was read early if the hook is absent
            self._layers_call_first_mount_hook = ctx.first_mount_wait_done
            if not ctx.first_mount_wait_done:
                wait_cb()
        if ctx.missing_layers():
            raise RuntimeError(
                f"PRM-V6 bypass did not run on mounted layers {sorted(ctx.missing_layers())}: the model would "
                "train without PRM on them"
            )
        self.last_context = ctx
        return logits


# ----------------------------------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class PRMCPTConfig:
    """Configuration for PreRouteMem-V6 CPT and OPD training."""

    wave_id: int = 1
    total_waves: int = 4
    banks_per_wave: int = 64
    wave_banks: list[int] | None = None
    hidden_size: int = 64
    group_size: int = 32
    mounted_layers: list[int] | None = None

    # Step counts per phase; ``cpt_only`` stops after the export (an ``opd_steps`` of 0 means the same)
    fill_steps: int = 10
    polish_steps: int = 5
    opd_steps: int = 5
    cpt_only: bool = False
    grad_accum_steps: int = 1
    opd_grad_accum_steps: int = 1

    # Optimization. ``lr_reader`` defaults to ``lr_dense``.
    lr_dense: float = 1e-4
    lr_reader: float | None = None
    lr_pre_attn: float | None = DEFAULT_LR_PRE_ATTN  # None: DEFAULT_LR_PRE_ATTN too, never lr_dense
    lr_sparse: float = 1e-3
    lr_warmup_steps: int = 0
    lr_min_ratio: float = 0.1
    lr_decay_style: str = "cosine"
    grad_clip_norm: float = 1.0
    sparse_async: bool = False
    freeze_mem_dense_opd: bool = True
    opd_kl_mode: str = DEFAULT_OPD_KL_MODE
    opd_temperature: float = 1.0
    chunk_size: int = 512
    # Largest per-bank p95 D_KL an OPD may end with, in every wave. None: no KL bound (unit tests); an OPD
    # that distilled no token or ran out of replay fails either way.
    kl_acceptance_threshold: float | None = None
    check_step0_identity: bool = False
    # > 0: plain-text turns of packed JSONL samples are re-routed every this many tokens
    prm_chunk_reroute_tokens: int = 0
    # Wave 1 Polish: the last ``polish_long_seq_ratio`` of its steps read the ``polish_long`` stream (sequences
    # of ``polish_long_seq_len`` tokens), ``polish_long_grad_accum_steps`` microbatches per step
    polish_long_seq_len: int = 0
    polish_long_seq_ratio: float = 0.0
    polish_long_grad_accum_steps: int = 1
    # Wave 1: a long-context regression report that must pass before the seal (None: no such gate)
    long_context_gate_report: str | None = None
    # int4_sym_g32 export gate
    min_sqnr_db: float = DEFAULT_MIN_SQNR_DB
    skip_sqnr_check: bool = False
    # every this many steps the Stage-2 slot utilization of each mounted layer is logged (0: never)
    slot_stats_interval: int = 100

    # Storage and Checkpoints
    checkpoint_dir: str = "/tmp/prm_ckpt"
    export_dir: str = "/tmp/prm_export"
    sealed_sha256_path: str | None = None
    # Wave 1 saves the sealed pre_attn + Reader + EMA here; Waves 2-4 load it before their pre_attn check
    sealed_dense_state_path: str | None = None
    # Optional existing int4_sym_g32 archive to warm-start active wave banks (used by Stage 5 subset tempering)
    init_archive_dir: str | None = None
    opd_kl_max_samples_per_bank: int = DEFAULT_MAX_SAMPLES_PER_BANK
    opd_kl_report_path: str | None = None
    checkpoint_interval: int = 5
    checkpoint_shard_bytes: int | None = 1024 * 1024  # None: estimate from the state this rank saves
    checkpoint_safety_margin_bytes: int = 1024 * 1024
    local_shard_count: int = 1
    validate_fs: bool = False
    metrics_jsonl: str | None = None
    log_interval: int = 1

    # Distributed and hardware
    distributed_backend: str = "nccl"
    device: str | None = None
    pkm_grid_size: int = 8
    pkm_heads: int = 2
    ema_reduce_over_tp: bool = False

    def __post_init__(self) -> None:
        if self.wave_banks is None:
            start_bank = (self.wave_id - 1) * self.banks_per_wave
            self.wave_banks = list(range(start_bank, start_bank + self.banks_per_wave))
        else:
            self.wave_banks = sorted(list(self.wave_banks))
        if self.wave_id >= 2:
            self.polish_steps = 0
        if self.opd_steps <= 0:
            self.cpt_only = True
        if self.lr_reader is None:
            self.lr_reader = self.lr_dense
        if self.lr_pre_attn is None:
            self.lr_pre_attn = DEFAULT_LR_PRE_ATTN
        if self.opd_kl_mode not in OPD_KL_MODES:
            raise ValueError(f"opd_kl_mode must be one of {OPD_KL_MODES}, got {self.opd_kl_mode!r}")
        if not 0.0 <= self.polish_long_seq_ratio <= 1.0:
            raise ValueError(f"polish_long_seq_ratio must be in [0, 1], got {self.polish_long_seq_ratio}")
        if self.polish_long_seq_len < 0 or self.prm_chunk_reroute_tokens < 0 or self.slot_stats_interval < 0:
            raise ValueError(
                "polish_long_seq_len, prm_chunk_reroute_tokens and slot_stats_interval must be >= 0"
            )
        if self.lr_decay_style not in ("cosine", "constant"):
            raise ValueError(f"lr_decay_style must be cosine or constant, got {self.lr_decay_style!r}")
        if self.sealed_sha256_path is None:
            self.sealed_sha256_path = os.path.join(self.export_dir, "sealed_pre_attn_sha256.json")
        if self.opd_kl_report_path is None:
            self.opd_kl_report_path = os.path.join(self.export_dir, "opd_kl_report.json")


# ----------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------


def _communication_device(device: torch.device) -> torch.device:
    """Where a tensor handed to a collective must live: NCCL only moves accelerator tensors, so under it a CPU
    model device is replaced by the current accelerator device; otherwise the model's device."""
    if device.type == "cpu" and dist.is_available() and dist.is_initialized() and dist.get_backend() == "nccl":
        return torch.device(torch.accelerator.current_accelerator().type, torch.accelerator.current_device_index())
    return device


def _sums_gradient_over_tp(param: nn.Parameter) -> bool:
    """A TP-replicated parameter whose TP ranks each saw only their own sequence shard, so its gradient is the
    sum over the TP group: PRM parameters marked ``sum_gradients_across_tp_domain``, and under sequence
    parallelism the unfrozen pre_attn norms Megatron marks ``sequence_parallel`` (what its
    ``_allreduce_non_tensor_model_parallel_grads`` sums)."""
    marked_prm = getattr(
        param, "sum_gradients_across_tp_domain", False
    )  # config-access-exempt: only TP-replicated PRM parameters fed sequence shards carry the mark
    marked_sequence_parallel = getattr(
        param, "sequence_parallel", False
    )  # config-access-exempt: Megatron / TE set it on norm parameters only when sequence parallelism is on
    return bool(marked_prm or marked_sequence_parallel)


def _group_size(group: Any | None) -> int:
    if group is None or not (dist.is_available() and dist.is_initialized()):
        return 1
    return dist.get_world_size(group=group)


def _ram_gib() -> float:
    """Resident memory of this process."""
    try:
        with open("/proc/self/statm", encoding="ascii") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / GIB
    except OSError:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / GIB if sys.platform == "darwin" else peak * 1024 / GIB


def _cgroup_peak_ram_bytes() -> float:
    """Peak memory of this process's cgroup (the node's training container), else of the process."""
    for path in ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        try:
            with open(path, encoding="ascii") as handle:
                return float(handle.read().strip())
        except (OSError, ValueError):
            continue
    return _ram_gib() * GIB


def _hbm_gib(device: torch.device) -> float:
    if device.type == "cpu" or not torch.accelerator.is_available():
        return 0.0
    return torch.accelerator.max_memory_allocated(device.index or 0) / GIB


def _active_slot_count(grad: torch.Tensor | None) -> int:
    if grad is None:
        return 0
    if grad.is_sparse:
        return int(grad.coalesce().indices().shape[1])
    return int((grad.reshape(grad.shape[0], -1) != 0).any(dim=1).sum())


def _file_sha256(path: str) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def _write_json_atomically(path: str, payload: dict[str, Any]) -> None:
    """A reader (yeto's Stage 5) sees the previous file or the complete new one, never a partial write."""
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def _pre_attn_part(sealed_dense: dict[str, str]) -> dict[str, str]:
    """The pre_attn digests of a sealed dense-state map: everything outside the PRM modules (Reader, EMA)."""
    return {name: digest for name, digest in sealed_dense.items() if ".prm_module." not in name}


class Stage2OutOfMemoryError(RuntimeError):
    """This rank ran out of memory in a Stage 2 benchmark step; the process must exit without a collective."""


def stage2_oom_marker_path(metrics_out: str, rank: int) -> str:
    """Where a rank that ran out of memory during the Stage 2 benchmark leaves its marker."""
    return f"{metrics_out}.oom.rank_{rank:04d}.json"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def long_context_gate_problems(path: str) -> list[str]:
    """Why the long-context regression report at ``path`` does not let Wave 1 seal; ``[]`` when it passes.

    The report (``LONG_CONTEXT_GATE_SCHEMA``) is written by the long-context retrieval evaluation of the
    post-OPD model::

        {"passed": true, "max_drop": 0.02,
         "contexts": {"64k": {"passed": true, "baseline_score": 0.91, "score": 0.90}, "256k": {...}}}

    It passes when it says ``passed: true``, every context of ``LONG_CONTEXT_GATE_CONTEXTS`` is present and
    passed, and no context that gives ``baseline_score`` and ``score`` dropped by more than its ``max_drop``
    (the report's, else 0).
    """
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return [f"long-context gate report not found: {path}"]
    except (OSError, ValueError) as error:
        return [f"long-context gate report {path} is unreadable: {error}"]
    if not isinstance(data, dict):
        return [f"long-context gate report {path} is not a JSON object"]
    problems = []
    if data.get("passed") is not True:
        problems.append(f"long-context gate report {path} does not say passed: true")
    contexts = data.get("contexts")
    if not isinstance(contexts, dict):
        return [*problems, f"long-context gate report {path} has no 'contexts' object"]
    for name in LONG_CONTEXT_GATE_CONTEXTS:
        entry = contexts.get(name)
        if not isinstance(entry, dict):
            problems.append(f"long-context gate report {path} has no result for context {name}")
            continue
        if entry.get("passed") is not True:
            problems.append(f"long context {name} did not pass")
        baseline, score = entry.get("baseline_score"), entry.get("score")
        max_drop = entry.get("max_drop", data.get("max_drop", 0.0))
        if _is_number(baseline) and _is_number(score) and _is_number(max_drop) and baseline - score > max_drop:
            problems.append(
                f"long context {name} dropped {baseline - score:.5f} (baseline {baseline}, now {score}), more "
                f"than the allowed {max_drop}"
            )
    return problems


# ----------------------------------------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------------------------------------


class PRMCPTTrainer:
    """Ray-free trainer coordinating Fill, Polish, Export, and White-Box OPD.

    Two model families: a token model behind a :class:`PRMTokenModelAdapter` (the real Megatron Kimi-K3.1, or a
    ``KimiK3TransformerLayer`` stack on CPU) fed with packed token microbatches, and the isomorphic test model fed
    with ``{"hidden_states", "active_bank_ids", "prm_active_mask", "labels"}`` batches through ``lm_head``.

    Groups: ``tp_group`` shares one microbatch and a split vocabulary; ``dp_group`` (dense DP) averages the dense
    gradients; ``edp_group`` (expert DP, default ``dp_group``) holds the replicas of one sparse shard.
    """

    def __init__(
        self,
        model: nn.Module | None,
        config: PRMCPTConfig,
        tp_group: Any | None = None,
        dp_group: Any | None = None,
        lm_head: Callable[[torch.Tensor], torch.Tensor] | None = None,
        tp_lm_heads: list[Callable[[torch.Tensor], torch.Tensor]] | None = None,
        device: torch.device | None = None,
        adapter: PRMTokenModelAdapter | None = None,
        edp_group: Any | None = None,
        topology: ShardTopology | None = None,
        accel_status: dict[str, Any] | None = None,
    ) -> None:
        if model is None and adapter is None:
            raise ValueError("pass a model or a PRMTokenModelAdapter")
        self.adapter = adapter
        self.model = adapter.module if model is None else model
        self.config = config
        self.tp_group = tp_group
        self.dp_group = dp_group
        self.edp_group = edp_group if edp_group is not None else dp_group
        self.lm_head = lm_head
        self.tp_lm_heads = tp_lm_heads
        self.accel_status = accel_status

        self._is_dist = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self._is_dist else 0
        self.world_size = dist.get_world_size() if self._is_dist else 1
        self.topology = topology or ShardTopology(
            world_size=self.world_size,
            dp_rank=dist.get_group_rank(self.edp_group, self.rank) if self.edp_group is not None else 0,
            dp_world_size=_group_size(self.edp_group),
            ep_rank=0,
            ep_size=1,
        )

        # Device determination following multi-hardware guidelines
        if device is not None:
            self.device = device
        elif config.device is not None:
            self.device = torch.device(config.device)
        else:
            first_param = next(self.model.parameters(), None)
            self.device = first_param.device if first_param is not None else torch.device("cpu")

        if config.mounted_layers is not None:
            self.mounted_layers = list(config.mounted_layers)
        elif adapter is not None:
            self.mounted_layers = list(adapter.mount_layers)
        elif hasattr(
            self.model, "prm_mount_layers"
        ):  # config-access-exempt: models optionally declare prm_mount_layers directly
            self.mounted_layers = list(self.model.prm_mount_layers)
        else:
            mounted = [layer_idx for layer_idx, _, _ in resolve_prm_mounted_layers(self.model)]
            self.mounted_layers = mounted or list(DEFAULT_MOUNTED_LAYERS)

        self._sparse_tables = list(
            {id(m): m for m in self.model.modules() if isinstance(m, PeerSwiGLUMemoryTable)}.values()
        )
        self._centerers = [m for m in self.model.modules() if isinstance(m, CausalMeanCenterer)]

        self._checkpointer: DualSlotNVMeCheckpointer | None = None
        self.whitebox_teacher = PointerSwapWhiteBoxTeacher(model=self.model, mounted_layers=self.mounted_layers)

        # State tracking
        self.global_step = 0
        self.phase_step = 0
        self.phase = "init"
        self.tokens_consumed = 0
        self.seen_doc_hashes: set[int] = set()
        self.sealed_sha256: dict[str, str] = {}
        self.initial_frozen_hashes: dict[str, str] = {}
        self.data_exhausted = False
        self.loss_history: list[float] = []
        self.last_metrics: dict[str, Any] = {}
        self.opd_kl = self._new_kl_accumulator()
        self.opd_kl_report: dict[str, Any] | None = None
        self.opd_failure_reason: str | None = None
        self.seal_block_reasons: list[str] = []
        # (pre_attn, sealed dense) per-parameter digests a manifest records: the first rank's, on every rank
        self._manifest_seals: tuple[dict[str, str] | None, dict[str, str] | None] = (None, None)

        self.dense_optimizer: torch.optim.Optimizer | None = None
        self.sparse_optimizer: HostSparseAdamW | None = None
        self.kl_loss_fn: ChunkedVocabParallelKL | None = None

        self._streams: dict[str, Any] = {}
        self._iterators: dict[int, Iterator[Any]] = {}
        self._pending_data_state: dict[str, Any] = {}
        self._resumed_phase: str | None = None
        self._lr_constant = False
        self._step0_checked = False
        self._prm_updated_any = False
        self._opd_steps_completed = 0
        self._checkpoint_dir_claimed = False
        if adapter is not None:
            # the layers call this on entering the first mounted layer: the host update overlaps the early layers
            adapter.before_first_mount_cb = self._wait_for_sparse_weights

    # ---- data ---------------------------------------------------------------------------------------------------

    def attach_data(
        self,
        cpt_data: Any | None = None,
        polish_data: Any | None = None,
        opd_data: Any | None = None,
        polish_long_data: Any | None = None,
    ):
        """Register the phase streams; a checkpointed cursor waiting for a stream is restored into it.
        ``polish_long_data`` feeds the long-sequence steps at the end of Wave 1 Polish (see ``_step_stream``)."""
        streams = (("cpt", cpt_data), ("polish", polish_data), ("opd", opd_data), ("polish_long", polish_long_data))
        for key, stream in streams:
            if stream is None or self._streams.get(key) is stream:
                continue
            self._streams[key] = stream
            state = self._pending_data_state.pop(key, None)
            if state is not None and hasattr(
                stream, "load_state_dict"
            ):  # config-access-exempt: plain lists and iterators are valid streams without a cursor
                stream.load_state_dict(state)

    def _stream(self, key: str) -> Any | None:
        if key == "polish" and "polish" not in self._streams:
            key = "cpt"  # Polish continues the CPT corpus where Fill stopped
        return self._streams.get(key)

    def _comm_tensor(self, values: Sequence[float], dtype: torch.dtype) -> torch.Tensor:
        """A small tensor for a collective, on the device the distributed backend can move."""
        return torch.tensor(values, dtype=dtype, device=_communication_device(self.device))

    def _world_any(self, flag: bool) -> bool:
        if not self._is_dist:
            return flag
        votes = self._comm_tensor([int(flag)], torch.int64)
        dist.all_reduce(votes, op=dist.ReduceOp.MAX)
        return bool(votes.item())

    def _fetch_step_batches(self, key: str, count: int) -> list[Any] | None:
        """The microbatches of one optimizer step, or None once any rank's stream ran dry: the ranks' streams
        differ in length, and all of them must leave the phase at the same step."""
        stream = self._stream(key)
        if stream is None:
            make = self._make_synthetic_opd_sample if key == "opd" else self._make_synthetic_batch
            return [make() for _ in range(count)]
        iterator = self._iterators.setdefault(id(stream), iter(stream))
        batches = []
        for _ in range(count):
            item = next(iterator, None)
            if item is None:
                break
            batches.append(item)
        if self._world_any(len(batches) < count):
            self.data_exhausted = True
            return None
        return batches

    def _to_microbatch(self, item: Any) -> CPTMicrobatch:
        if isinstance(item, CPTMicrobatch):
            microbatch = item
        elif isinstance(item, PackedCPTSample):
            microbatch = microbatch_from_packed_sample(item)
        elif isinstance(item, OPDReplaySample):
            microbatch = microbatch_from_opd_sample(
                item, pad_multiple=self.adapter.sequence_pad_multiple, filler_bank_id=self.config.wave_banks[0]
            )
        else:
            raise TypeError(f"unsupported token microbatch {type(item).__name__}")
        return microbatch.to(self.device)

    # ---- optimizers ---------------------------------------------------------------------------------------------

    def _active_sparse_params(self) -> list[nn.Parameter]:
        params = [p for table in self._sparse_tables for p in table.iter_sparse_bank_params(self.config.wave_banks)]
        return [p for p in params if p.requires_grad]

    def _mounted_pre_attn_named(self) -> list[tuple[str, nn.Parameter]]:
        return [
            named
            for _, layer_path, layer in resolve_prm_mounted_layers(self.model, self.mounted_layers)
            for named in _pre_attn_named_parameters(layer_path, layer)
        ]

    def _setup_optimizers(self, stage: str) -> None:
        """AdamW over the dense trainable parameters (Reader; pre_attn when unfrozen) and HostSparseAdamW over
        the wave's local bank shards. The sparse optimizer survives a stage change that keeps its parameters,
        so Fill's moments carry into Polish."""
        del stage
        table_ids = {id(p) for table in self._sparse_tables for p in table.parameters()}
        pre_attn_ids = {id(p) for _, p in self._mounted_pre_attn_named()}
        reader, pre_attn = [], []
        for param in self.model.parameters():
            if param.requires_grad and id(param) not in table_ids:
                (pre_attn if id(param) in pre_attn_ids else reader).append(param)
        groups = [
            {"params": params, "lr": lr, "base_lr": lr, "name": name}
            for name, params, lr in (
                ("reader", reader, self.config.lr_reader),
                ("pre_attn", pre_attn, self.config.lr_pre_attn),
            )
            if params
        ]
        self.dense_optimizer = torch.optim.AdamW(groups, weight_decay=0.0) if groups else None

        sparse = self._active_sparse_params()
        current = (
            [p for group in self.sparse_optimizer.param_groups for p in group["params"]]
            if self.sparse_optimizer is not None
            else None
        )
        if current is None or [id(p) for p in current] != [id(p) for p in sparse]:
            edp_rank, edp_world_size = self._edp_replica()
            self.sparse_optimizer = (
                HostSparseAdamW(sparse, lr=self.config.lr_sparse, edp_rank=edp_rank, edp_world_size=edp_world_size)
                if sparse
                else None
            )

    def _edp_replica(self) -> tuple[int, int]:
        """``(rank, size)`` of this process in its expert-DP group; ``(0, 1)`` without a multi-rank group. With
        more than one replica the sparse optimizer holds EDP ZeRO-1 host state: its own slot rows only."""
        edp_world_size = _group_size(self.edp_group)
        if edp_world_size <= 1:
            return 0, 1
        return dist.get_group_rank(self.edp_group, self.rank), edp_world_size

    def _edp_step_group(self) -> Any | None:
        """The group a sparse step averages over and exchanges its ZeRO-1 rows on; None for a single replica."""
        return self.edp_group if _group_size(self.edp_group) > 1 else None

    def _wait_for_sparse_weights(self) -> None:
        """The previous step's sparse write-back must have landed before a mounted layer reads the table.
        Idempotent; with EDP ZeRO-1 the pending call is a collective every replica reaches at the same point."""
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.wait_for_weights()

    def _bound_sparse_gradients(self) -> None:
        """After every microbatch backward: merge the COO rows autograd appended, so a step of many microbatches
        (85 at GBS 2040 / DP 24) holds at most the distinct rows hit, not every hit of every microbatch."""
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.accumulate_or_coalesce_sparse_grads(
                coalesce_every_n=1, use_bounded_fp32_buffer=False
            )

    def _dense_params(self) -> list[nn.Parameter]:
        if self.dense_optimizer is None:
            return []
        return [p for group in self.dense_optimizer.param_groups for p in group["params"]]

    def _sparse_params(self) -> list[nn.Parameter]:
        if self.sparse_optimizer is None:
            return []
        return [p for group in self.sparse_optimizer.param_groups for p in group["params"]]

    def _sync_sparse(self) -> None:
        """Land every inflight sparse update before the table is read outside a training step."""
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.synchronize()

    def _lr_factor(self) -> float:
        if self._lr_constant or self.config.lr_decay_style == "constant":
            return 1.0
        if self.phase == "opd":
            step, total = self.phase_step, self.config.opd_steps
        else:
            done_fill = self.config.fill_steps if self.phase == "wave1_polish" else 0
            step, total = done_fill + self.phase_step, self.config.fill_steps + self.config.polish_steps
        if step < self.config.lr_warmup_steps:
            return (step + 1) / self.config.lr_warmup_steps
        span = max(1, total - self.config.lr_warmup_steps)
        progress = min(1.0, (step - self.config.lr_warmup_steps) / span)
        floor = self.config.lr_min_ratio
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    def _apply_lr(self) -> float:
        factor = self._lr_factor()
        if self.dense_optimizer is not None:
            for group in self.dense_optimizer.param_groups:
                group["lr"] = group["base_lr"] * factor
        if self.sparse_optimizer is not None:
            for group in self.sparse_optimizer.param_groups:
                group["lr"] = self.config.lr_sparse * factor
        return factor

    # ---- sealed dense state: pre_attn + Reader + EMA ------------------------------------------------------------

    def _verify_pre_attn_unaltered(self, require_full_coverage: bool = False) -> None:
        """Enforce a strict 100% bit-exact match against the sealed digests: the mounted layers' pre_attn, the
        dense Reader and the centerer EMA. ``require_full_coverage`` also refuses a seal that does not name
        every tensor of the sealed dense state (a pre_attn-only seal written before the Reader and EMA were
        sealed)."""
        current_hashes = compute_sealed_dense_sha256(self.model, self.mounted_layers)
        for name, expected in self.sealed_sha256.items():
            actual = current_hashes.get(name)
            if actual is None or actual != expected:
                what = "sealed Reader / EMA" if ".prm_module." in name else "pre_attn"
                raise RuntimeError(
                    f"Mounted layer {what} SHA-256 drift or tampering detected for '{name}': "
                    f"expected {expected}, got {actual}. Hard breaker triggered!"
                )
        uncovered = sorted(set(current_hashes) - set(self.sealed_sha256))
        if require_full_coverage and uncovered:
            raise RuntimeError(
                f"The sealed digests in {self.config.sealed_sha256_path} do not cover {len(uncovered)} tensors of "
                f"the sealed dense state (e.g. {uncovered[:3]}): the seal predates the pre_attn + Reader + EMA "
                "seal. Seal Wave 1 again before running Waves 2-4."
            )

    @staticmethod
    def _seals_for_manifest(seal_file: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
        """``(pre_attn, sealed dense)`` digests of a seal file, the first rank's: every rank records the same
        seal in its export, whichever TP shard it holds."""
        sealed_dense = seal_file.get("sealed_dense_sha256") or seal_file.get("sha256", seal_file)
        pre_attn = seal_file.get("pre_attn_sha256") or _pre_attn_part(sealed_dense)
        return pre_attn, sealed_dense

    def preflight_wave_start(self) -> None:
        """Execute preflight validations before starting the wave lifecycle."""
        if self.config.wave_id == 1:
            logger.info("Initializing Wave 1 training lifecycle.")
            if self.adapter is None:  # the real backbone is far too large to hash at every start
                self.initial_frozen_hashes = compute_model_frozen_params_sha256(self.model)
            return
        logger.info("Initializing Wave %d training lifecycle: verifying the sealed dense state.", self.config.wave_id)
        if self.phase == "init":  # a resumed run already holds the sealed state it loaded at its first start
            self._load_sealed_dense_state()
        if not os.path.isfile(self.config.sealed_sha256_path):
            raise FileNotFoundError(f"Sealed pre_attn digest file not found: {self.config.sealed_sha256_path}")
        with open(self.config.sealed_sha256_path, encoding="utf-8") as f:
            data = json.load(f)
        # TP shards differ per rank: a multi-rank seal lists every rank's digests
        per_rank = data.get("per_rank_sha256") or {}
        self._manifest_seals = self._seals_for_manifest(data)
        self.sealed_sha256 = per_rank.get(str(self.rank)) or self._manifest_seals[1]
        self._verify_pre_attn_unaltered(require_full_coverage=True)
        if self.phase == "init" and self.config.init_archive_dir:
            self._warm_start_banks_from_archive(self.config.init_archive_dir)

    def _warm_start_banks_from_archive(self, archive_dir: str) -> int:
        """Warm-start this rank's active wave banks from an existing int4_sym_g32 archive (Stage 5 subset tempering)."""
        manifest_path = os.path.join(archive_dir, MANIFEST_FILENAME)
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(f"--prm-init-archive-dir manifest not found: {manifest_path}")
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        group_size = int(manifest.get("group_size", 32))
        hidden_size = int(manifest["hidden_size"])
        shard_map = {(int(s["layer_idx"]), int(s["bank_id"])): s for s in manifest.get("shards", [])}
        loaded = 0
        with torch.no_grad():
            for layer_idx, table in self._mounted_tables():
                for bank_id in self.config.wave_banks:
                    if bank_id not in table.owned_banks:
                        continue
                    shard = shard_map.get((layer_idx, bank_id))
                    if shard is None:
                        raise FileNotFoundError(
                            f"--prm-init-archive-dir {archive_dir} missing shard for layer {layer_idx} bank {bank_id}"
                        )
                    shard_path = os.path.join(archive_dir, shard["file"])
                    raw = np.fromfile(shard_path, dtype=np.uint8)
                    num_slots = int(shard["num_slots"])
                    packed = torch.from_numpy(raw.reshape(num_slots, -1).copy())
                    weight = dequantize_int4_sym_g32(packed, hidden_size=hidden_size, group_size=group_size)
                    bank = table.banks[bank_id]
                    if table.stripe_world > 1:
                        weight = weight[table.stripe_rank :: table.stripe_world]
                    bank.u.copy_(weight[:, :hidden_size].to(device=bank.u.device, dtype=bank.u.dtype))
                    bank.v.copy_(weight[:, hidden_size:].to(device=bank.v.device, dtype=bank.v.dtype))
                    loaded += 1
        logger.info("Warm-started %d local bank shards from %s.", loaded, archive_dir)
        return loaded

    def _seal_pre_attn(self) -> None:
        """Wave 1, after OPD: write every rank's digests of the sealed dense state (pre_attn + Reader + EMA) to
        the sealed file, then the state itself."""
        self.sealed_sha256 = compute_sealed_dense_sha256(self.model, self.mounted_layers)
        first_rank_seal = self.sealed_sha256
        extra: dict[str, Any] = {}
        if self._is_dist:
            gathered: list[dict[str, str] | None] = [None] * self.world_size
            dist.all_gather_object(gathered, self.sealed_sha256)
            first_rank_seal = gathered[0]
            extra = {
                "per_rank_sha256": {str(rank): digests for rank, digests in enumerate(gathered)},
                "topology": {"world_size": self.world_size, "tp_size": _group_size(self.tp_group)},
            }
        self._manifest_seals = (_pre_attn_part(first_rank_seal), first_rank_seal)
        # ``sha256`` and ``sealed_dense_sha256`` are the same map (older readers take ``sha256``);
        # ``pre_attn_sha256`` is its pre_attn part, the seal older manifests carried.
        payload = {
            "wave_id": 1,
            "sha256": first_rank_seal,
            "sealed_dense_sha256": first_rank_seal,
            "pre_attn_sha256": self._manifest_seals[0],
            **extra,
        }
        if self.rank == 0:
            os.makedirs(os.path.dirname(os.path.abspath(self.config.sealed_sha256_path)), exist_ok=True)
            _write_json_atomically(self.config.sealed_sha256_path, payload)
            logger.info("Final sealed dense-state digests written to %s", self.config.sealed_sha256_path)
        self._save_sealed_dense_state()
        if self._is_dist:
            dist.barrier()

    def _sealed_dense_state_file(self) -> str | None:
        """This rank's sealed dense-state file: pre_attn is TP-sharded, so each TP rank has its own file (the
        first TP rank's is the configured path itself); the data-parallel replicas share them."""
        path = self.config.sealed_dense_state_path
        if path is None or _group_size(self.tp_group) == 1:
            return path
        tp_rank = dist.get_group_rank(self.tp_group, self.rank)
        return path if tp_rank == 0 else f"{path}.tp{tp_rank:02d}"

    def _sealed_dense_state(self) -> dict[str, torch.Tensor]:
        """What the later waves inherit from Wave 1: the mounted layers' pre_attn, the dense Reader and the EMA."""
        names = {name for name, _ in self._mounted_pre_attn_named()}
        for path, module in self.model.named_modules(remove_duplicate=False):
            if isinstance(module, (PKMLookaheadReader, CausalMeanCenterer)):
                names.update(f"{path}.{key}" if path else key for key in module.state_dict())
        state = self.model.state_dict()
        return {name: state[name].detach().cpu() for name in sorted(names)}

    def _save_sealed_dense_state(self, candidate: bool = False) -> None:
        """Write the sealed dense state. ``candidate`` writes ``<path>.candidate`` instead: the post-OPD state a
        blocked seal leaves for the long-context evaluation, never read by a later wave."""
        path = self._sealed_dense_state_file()
        is_first_replica = _group_size(self.dp_group) == 1 or dist.get_group_rank(self.dp_group, self.rank) == 0
        if path is None or not is_first_replica:
            return
        digests = (
            compute_sealed_dense_sha256(self.model, self.mounted_layers) if candidate else self.sealed_sha256
        )
        path = f"{path}.candidate" if candidate else path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "wave_id": 1,
            "sealed_dense_sha256": digests,
            "pre_attn_sha256": _pre_attn_part(digests),
            "state": self._sealed_dense_state(),
        }
        torch.save(payload, f"{path}.tmp")
        os.replace(f"{path}.tmp", path)
        logger.info("Sealed dense state (pre_attn + Reader + EMA) written to %s", path)

    def _load_sealed_dense_state(self) -> None:
        """Waves 2-4 start in a new process on the base checkpoint: load Wave 1's sealed dense state, so the
        digest check that follows compares what this wave will really train on. A configured file that is not
        there stops the wave: it would otherwise train new banks against an unsealed Reader and EMA."""
        path = self._sealed_dense_state_file()
        if path is None:
            logger.warning(
                "Wave %d: no --sealed-dense-state-path; the model must already hold Wave 1's sealed dense state "
                "(the digest check that follows refuses anything else).",
                self.config.wave_id,
            )
            return
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Wave {self.config.wave_id}: sealed dense state not found: {path}. Waves 2-4 train on Wave 1's "
                "sealed pre_attn + Reader + EMA and never start without it."
            )
        payload = torch.load(path, map_location="cpu")
        expected = set(self._sealed_dense_state())
        if set(payload["state"]) != expected:
            raise RuntimeError(
                f"sealed dense state {path} does not match this model: missing "
                f"{sorted(expected - set(payload['state']))[:4]}, unexpected "
                f"{sorted(set(payload['state']) - expected)[:4]}"
            )
        self.model.load_state_dict(payload["state"], strict=False)
        logger.info("Loaded Wave 1's sealed dense state from %s (%d tensors).", path, len(expected))

    # ---- long-context gate (Wave 1, before the seal) -----------------------------------------------------------

    def _long_context_gate_problems(self) -> list[str]:
        """Why the configured long-context report blocks the seal, the same answer on every rank."""
        path = self.config.long_context_gate_report
        if not path:
            return []
        problems = long_context_gate_problems(path)
        if self._world_any(bool(problems)) and not problems:
            problems = [f"another rank could not validate the long-context gate report {path}"]
        return problems

    # ---- CausalMeanCenterer EMA ---------------------------------------------------------------------------------

    def _commit_centerer_emas(self) -> None:
        """After the step's forwards: fold the raw PRM statistics the mounted layers recorded into the EMAs,
        averaged over the data-parallel replicas so every replica keeps the same EMA."""
        extra_groups = [self.tp_group] if self.config.ema_reduce_over_tp and self.tp_group is not None else []
        commit_prm_centerer_emas(self.model, reduce_group=self.dp_group, extra_reduce_groups=extra_groups)

    @contextlib.contextmanager
    def _ema_recording_paused(self) -> Iterator[None]:
        """A probe forward with PRM on (step-0 check, dX probe) must leave no statistics for the next commit."""
        frozen = [centerer.freeze_ema for centerer in self._centerers]
        for centerer in self._centerers:
            centerer.freeze_ema = True
        try:
            yield
        finally:
            for centerer, was_frozen in zip(self._centerers, frozen, strict=True):
                centerer.freeze_ema = was_frozen

    def _new_kl_accumulator(self) -> PerBankKLAccumulator:
        return PerBankKLAccumulator(max_samples_per_bank=self.config.opd_kl_max_samples_per_bank)

    def _set_stage(self, stage: str) -> None:
        apply_prm_stage_freeze(
            self.model,
            stage=stage,
            mount_layers=self.mounted_layers,
            active_banks=self.config.wave_banks,
            freeze_mem_dense_opd=stage in OPD_STAGES and self.config.freeze_mem_dense_opd,
        )  # also sets every centerer's freeze_ema: the EMA moves in Wave 1 Fill / Polish only

    def _stage_of(self, phase: str) -> str:
        if phase == "wave1_polish":
            return "wave1_polish"
        if phase in OPD_PHASES:
            return "wave1_opd" if self.config.wave_id == 1 else "wave2_4_opd"
        return "fill" if self.config.wave_id == 1 else "wave2_4_cpt"

    def _enter_phase(self, phase: str) -> bool:
        """Switch to ``phase``. Returns False when a resume already restored this phase's optimizers mid-phase."""
        resumed, self._resumed_phase = self._resumed_phase == phase, None
        self.phase = phase
        if not resumed:
            self._set_stage(self._stage_of(phase))
            self._setup_optimizers(self._stage_of(phase))
        return not resumed

    # ---- checkpoints --------------------------------------------------------------------------------------------

    def _checkpoint_model_state(self) -> dict[str, torch.Tensor]:
        """What training changes and the sparse optimizer does not already hold: the PRM modules (Reader, EMA,
        caps, banks outside the optimizer) and the mounted layers' pre_attn. The frozen backbone is not saved."""
        sparse_ids = {id(p) for p in self._sparse_params()}
        in_sparse_optimizer = {
            name for name, param in self.model.named_parameters(remove_duplicate=False) if id(param) in sparse_ids
        }
        prm_types = (PRMV6Layer, PeerSwiGLUMemoryTable, BlockAttnResCumulativeCap)
        names = {name for name, _ in self._mounted_pre_attn_named()}
        for path, module in self.model.named_modules(remove_duplicate=False):
            if isinstance(module, prm_types):
                names.update(f"{path}.{key}" if path else key for key in module.state_dict())
        state = self.model.state_dict()
        return {name: state[name] for name in sorted(names - in_sparse_optimizer) if name in state}

    def _restore_model_state(self, saved: dict[str, torch.Tensor]) -> None:
        result = self.model.load_state_dict(saved, strict=False)
        if result.unexpected_keys:
            raise RuntimeError(f"checkpoint holds parameters this model lacks: {result.unexpected_keys[:8]}")

    def _estimated_shard_bytes(self) -> int:
        edp_rank, edp_world_size = self._edp_replica()

        def host_state_bytes(param: nn.Parameter) -> int:
            """FP32 master + two moments and an int32 step count, for the slot rows this replica owns."""
            start, end = edp_host_slot_range(param.shape[0], edp_rank, edp_world_size)
            return (end - start) * (param.numel() // param.shape[0] * 4 * 3 + 4)

        sparse = sum(host_state_bytes(p) for p in self._active_sparse_params())
        dense = sum(t.numel() * t.element_size() for t in self._checkpoint_model_state().values())
        return sparse + 3 * dense + (1 << 20)

    @property
    def checkpointer(self) -> DualSlotNVMeCheckpointer:
        """This rank's own dual-slot shard directory ``<checkpoint_dir>/rank_NNNN``."""
        if self._checkpointer is None:
            shard_bytes = self.config.checkpoint_shard_bytes
            self._checkpointer = DualSlotNVMeCheckpointer(
                ckpt_dir=self.config.checkpoint_dir,
                shard_bytes=self._estimated_shard_bytes() if shard_bytes is None else shard_bytes,
                safety_margin_bytes=self.config.checkpoint_safety_margin_bytes,
                validate_fs=self.config.validate_fs,
                rank_id=self.rank,
                local_shard_count=self.config.local_shard_count,
            )
        return self._checkpointer

    def _data_states(self) -> dict[str, Any]:
        states = dict(self._pending_data_state)
        for key, stream in self._streams.items():
            if hasattr(
                stream, "state_dict"
            ):  # config-access-exempt: plain lists and iterators are valid streams without a cursor
                states[key] = _stream_cursor_state(stream)
        return states

    def _dataloader_cursor(self, data_states: dict[str, Any]) -> DataloaderCursor:
        state = data_states.get("opd" if self.phase in OPD_PHASES else "cpt") or {}
        return DataloaderCursor(
            file_idx=int(state.get("file_idx", 0)),
            byte_offset=int(state.get("byte_offset", 0)),
            doc_idx=int(state.get("doc_idx", state.get("record_idx", state.get("windows_emitted", 0)))),
            consumed_tokens=int(state.get("consumed_tokens", self.tokens_consumed)),
            seen_doc_count=int(state.get("seen_doc_count", len(self.seen_doc_hashes))),
            seen_hashes_digest=state.get("seen_hashes_digest") or compute_seen_hashes_digest(self.seen_doc_hashes),
        )

    def save_checkpoint(self) -> str:
        """Every rank saves its own shard: sparse optimizer, dense state, data cursor and topology."""
        if self.config.wave_id >= 2 and self.sealed_sha256:
            self._verify_pre_attn_unaltered()
        self._sync_sparse()
        data_states = self._data_states()
        trainer_state = {
            "wave_id": self.config.wave_id,
            "phase": self.phase,
            "global_step": self.global_step,
            "phase_step": self.phase_step,
            "tokens_consumed": self.tokens_consumed,
            "data_exhausted": self.data_exhausted,
            "seen_doc_hashes": sorted(self.seen_doc_hashes),
            "sealed_sha256": self.sealed_sha256,
            "opd_failure_reason": self.opd_failure_reason,
            "opd_steps_completed": self._opd_steps_completed,
        }
        state_dict = {
            "model": self._checkpoint_model_state(),
            "dense_opt": self.dense_optimizer.state_dict() if self.dense_optimizer else None,
            "sparse_opt": self.sparse_optimizer.state_dict() if self.sparse_optimizer else None,
            "trainer_state": trainer_state,
            "data_state": data_states,
            "teacher_pre_attn": self.whitebox_teacher.teacher_snapshots if self.config.wave_id == 1 else None,
            "opd_kl": self.opd_kl.state() if self.phase in ("opd", PHASE_OPD_FAILED) else None,
        }
        slot_dir = self.checkpointer.save_checkpoint(
            self.global_step,
            state_dict,
            trainer_state=trainer_state,
            dataloader_cursor=self._dataloader_cursor(data_states),
            topology=self.topology,
        )
        if self._is_dist:
            dist.barrier()
        return slot_dir

    def _begin_fresh_run(self) -> None:
        """Before the first save of a run that does not continue a checkpoint: drop what an earlier run left in
        this rank's checkpoint directory. Its snapshots carry higher ``save_seq`` and steps than this run's first
        saves, and a later ``--resume`` would restore them. Every rank decides alike (same phase, same flags).
        A resumed run has claimed the directory by restoring from it and keeps what is there."""
        if not self._checkpoint_dir_claimed:
            self.checkpointer.reset_slots()
            self._checkpoint_dir_claimed = True

    def resume_from_checkpoint(
        self,
        cpt_data: Any | None = None,
        polish_data: Any | None = None,
        opd_data: Any | None = None,
        allow_fresh: bool = False,
        polish_long_data: Any | None = None,
    ) -> tuple[int, str]:
        """Restore every rank from the newest snapshot all ranks hold intact, including the data cursors. The
        ranks agree on ``(step, phase, save_seq)``, not on the step alone: the last Fill / Polish step and the
        ``export_done`` snapshot share a step, and ranks restoring different ones would run different collectives.

        ``allow_fresh`` starts from scratch when no rank holds any checkpoint (a first launch with ``--resume``).

        A snapshot of a failed OPD (``opd_failed``) resumes as that OPD, mid-phase: weights, optimizers and the
        replay cursor continue. Its KL statistics continue too when the replay had run dry (the steps still to
        run complete the same measurement); after a KL-threshold failure they start over, so the gate judges
        the steps the relaunch adds (raise ``--opd-steps`` for it to have any).
        """
        snapshot = find_common_consistent_snapshot_across_ranks(self.checkpointer)
        if snapshot is None:
            if allow_fresh and not self._world_any(bool(self.checkpointer.intact_snapshots())):
                logger.warning("--resume: no checkpoint under %s, starting fresh.", self.config.checkpoint_dir)
                self._begin_fresh_run()
                self.attach_data(cpt_data, polish_data, opd_data, polish_long_data)
                return self.global_step, self.phase
            raise RuntimeError(
                f"--resume: the ranks share no intact checkpoint snapshot under {self.config.checkpoint_dir}"
            )
        loaded = self.checkpointer.load_resume_state(snapshot=snapshot, expected_topology=self.topology)
        self._checkpoint_dir_claimed = True
        state_dict = loaded.state_dict
        trainer_state = state_dict.get("trainer_state", {})
        if trainer_state.get("wave_id", self.config.wave_id) != self.config.wave_id:
            raise RuntimeError(
                f"checkpoint belongs to wave {trainer_state['wave_id']}, this run trains wave {self.config.wave_id}"
            )
        self.global_step = trainer_state.get("global_step", loaded.step)
        self._prm_updated_any = self.global_step > 0
        self._step0_checked = self.global_step > 0
        self.phase_step = trainer_state.get("phase_step", 0)
        self.phase = trainer_state.get("phase", "fill")
        self.tokens_consumed = trainer_state.get("tokens_consumed", 0)
        self.data_exhausted = trainer_state.get("data_exhausted", False)
        self.seen_doc_hashes = set(trainer_state.get("seen_doc_hashes", []))
        self.sealed_sha256 = trainer_state.get("sealed_sha256", {})
        self._opd_steps_completed = trainer_state.get("opd_steps_completed", 0)
        keep_opd_kl = True
        if self.phase == PHASE_OPD_FAILED:
            keep_opd_kl = trainer_state.get("opd_failure_reason") == OPD_FAILURE_REPLAY_EXHAUSTED
            self.phase, self.data_exhausted = "opd", False

        self._restore_model_state(state_dict["model"])
        for name, tensor in (state_dict.get("teacher_pre_attn") or {}).items():
            self.whitebox_teacher.update_snapshot(name, tensor.to(self.device))

        # Rebuild the saved phase's trainable set and optimizers, then load their states into them. A snapshot
        # taken between phases keeps only the sparse state: the next phase builds its dense optimizer anew.
        mid_phase = self.phase in ("fill", "wave1_polish", "opd")
        stage = self._stage_of(self.phase)
        self._set_stage(stage)
        self._setup_optimizers(stage)
        if mid_phase and self.dense_optimizer and state_dict.get("dense_opt"):
            self.dense_optimizer.load_state_dict(state_dict["dense_opt"])
        if self.sparse_optimizer and state_dict.get("sparse_opt"):
            self.sparse_optimizer.load_state_dict(state_dict["sparse_opt"])
            # the device table is the host FP32 master cast to the table dtype; under EDP ZeRO-1 every replica
            # holds the master of its own rows only, and the replicas all_gather them
            self.sparse_optimizer.restore_device_weights_from_master(self._edp_step_group())
        if state_dict.get("opd_kl") is not None and keep_opd_kl:
            self.opd_kl = self._new_kl_accumulator()
            self.opd_kl.load_state(state_dict["opd_kl"])
        self._resumed_phase = self.phase if mid_phase else None

        self._pending_data_state = dict(state_dict.get("data_state") or {})
        self._streams.clear()
        self._iterators.clear()
        self.attach_data(cpt_data, polish_data, opd_data, polish_long_data)

        logger.info(
            "Resumed rank %d from slot %s at step %d (phase=%s, phase_step=%d).",
            self.rank,
            loaded.slot_name,
            self.global_step,
            self.phase,
            self.phase_step,
        )
        return self.global_step, self.phase

    # ---- one optimizer step -------------------------------------------------------------------------------------

    def _begin_step(self) -> float:
        if self.sparse_optimizer is not None:
            # The previous step's write-back is not awaited here: the first mounted layer waits for it
            # (``_wait_for_sparse_weights``), so the host update runs beside the data fetch and the early layers.
            # Its gradient rows were copied to host-owned buffers when the step was staged.
            self.sparse_optimizer.zero_grad()
        if self.dense_optimizer is not None:
            self.dense_optimizer.zero_grad()
        return self._apply_lr()

    def _allreduce_dense_gradients(self) -> float:
        """Average the dense gradients over the dense-DP replicas (one flat all-reduce; the sparse tables go
        through HostSparseAdamW instead) and return their global L2 norm."""
        params = self._dense_params()
        if not params:
            return 0.0
        tp_size = _group_size(self.tp_group)
        for param in params:
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            if tp_size > 1 and _sums_gradient_over_tp(param):
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=self.tp_group)
        dp_size = _group_size(self.dp_group)
        if dp_size > 1:
            flat = torch.cat([param.grad.reshape(-1).to(torch.float32) for param in params])
            dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=self.dp_group)
            flat.div_(dp_size)
            offset = 0
            for param in params:
                param.grad.copy_(flat[offset : offset + param.numel()].view_as(param))
                offset += param.numel()
        tp_rank = dist.get_group_rank(self.tp_group, self.rank) if tp_size > 1 else 0
        squared = torch.zeros((), dtype=torch.float32, device=self.device)
        for param in params:
            # a TP-replicated parameter counts once, a TP-sharded one on every rank
            if tp_rank == 0 or getattr(
                param, "tensor_model_parallel", False
            ):  # config-access-exempt: Megatron marks TP-sharded parameters, plain modules do not
                squared += param.grad.to(torch.float32).pow(2).sum()
        if tp_size > 1:
            dist.all_reduce(squared, op=dist.ReduceOp.SUM, group=self.tp_group)
        grad_norm = float(squared.sqrt())
        clip = self.config.grad_clip_norm
        if clip > 0 and grad_norm > clip:
            for param in params:
                param.grad.mul_(clip / (grad_norm + 1e-6))
        return grad_norm

    # ---- startup sync of the replicated dense PRM state --------------------------------------------------------

    def _replicated_dense_prm_tensors(self) -> list[tuple[str, torch.Tensor, bool]]:
        """``(name, tensor, TP-replicated)`` of the dense PRM state every replica must hold alike: parameters and
        buffers of the PRM modules (Reader, centerer EMA, AttnRes caps) outside the bank-sharded memory tables."""
        table_ids = {id(t) for table in self._sparse_tables for t in (*table.parameters(), *table.buffers())}
        found: dict[int, tuple[str, torch.Tensor, bool]] = {}
        for path, module in self.model.named_modules():
            if not isinstance(module, (PRMV6Layer, BlockAttnResCumulativeCap)):
                continue
            for name, tensor in (*module.named_parameters(), *module.named_buffers()):
                if id(tensor) in table_ids or id(tensor) in found:
                    continue
                tp_sharded = getattr(
                    tensor, "tensor_model_parallel", False
                )  # config-access-exempt: Megatron marks TP-sharded parameters, plain modules and buffers do not
                found[id(tensor)] = (f"{path}.{name}" if path else name, tensor, not tp_sharded)
        return sorted(found.values(), key=lambda entry: entry[0])

    def _broadcast_and_verify(self, group: Any, tensors: list[tuple[str, torch.Tensor]], what: str) -> None:
        """Broadcast ``tensors`` from the group's rank 0, then compare every member's SHA-256 over them."""
        src = dist.get_global_rank(group, 0)
        comm_device = _communication_device(self.device)
        hasher = hashlib.sha256()
        with torch.no_grad():
            for name, tensor in tensors:
                buffer = tensor.detach().to(comm_device).contiguous()
                dist.broadcast(buffer, src=src, group=group)
                tensor.copy_(buffer)
                hasher.update(name.encode())
                hasher.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        digests: list[str | None] = [None] * dist.get_world_size(group)
        dist.all_gather_object(digests, hasher.hexdigest(), group=group)
        if len(set(digests)) != 1:
            raise RuntimeError(
                f"dense PRM state differs over the {what} group after the startup broadcast (rank {self.rank}): "
                f"SHA-256 {digests}"
            )

    def sync_dense_prm_state_at_startup(self) -> int:
        """Make the dense PRM state bit-identical on all replicas before the first step: every rank initialized
        it from its own RNG stream, and the gradient sync keeps replicas equal only if they start equal.

        TP-replicated tensors take TP rank 0's values within each TP group, then all take DP rank 0's within each
        dense-DP group; each broadcast is followed by a checksum comparison over its group. Returns the number of
        tensors synchronized (0 without a multi-rank group)."""
        tensors = self._replicated_dense_prm_tensors()
        if not self._is_dist or not tensors:
            return 0
        synced = 0
        if _group_size(self.tp_group) > 1:
            replicated = [(name, tensor) for name, tensor, is_replicated in tensors if is_replicated]
            self._broadcast_and_verify(self.tp_group, replicated, "TP")
            synced = len(replicated)
        if _group_size(self.dp_group) > 1:
            self._broadcast_and_verify(self.dp_group, [(name, tensor) for name, tensor, _ in tensors], "dense-DP")
            synced = len(tensors)
        if synced and self.rank == 0:
            logger.info("Dense PRM state broadcast from TP / DP rank 0 and verified: %d tensors.", synced)
        return synced

    def _finish_step(self, loss: float, tokens: float, active_tokens: float, lr_factor: float, started: float):
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.materialize_accumulated_grads()  # a pending FP32 microbatch sum becomes p.grad
        active_slots = float(sum(_active_slot_count(p.grad) for p in self._sparse_params()))
        grad_norm = self._allreduce_dense_gradients()
        if self.dense_optimizer is not None:
            self.dense_optimizer.step()
        if self.sparse_optimizer is not None:
            # averages the active rows over the replicas of this sparse shard, then every replica updates the
            # rows it owns on the host; a step that never reached a mounted layer still lands the previous update
            step_fn = self.sparse_optimizer.step_async if self.config.sparse_async else self.sparse_optimizer.step
            step_fn(dp_group=self._edp_step_group())

        if active_tokens > 0:
            self._prm_updated_any = True
        stats = self._comm_tensor([loss, tokens, active_tokens, active_slots], torch.float64)
        dp_size = _group_size(self.dp_group)
        if dp_size > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=self.dp_group)
        elapsed = max(time.perf_counter() - started, 1e-9)
        self.tokens_consumed += int(tokens)
        self.last_metrics = {
            "step": self.global_step + 1,
            "phase": self.phase,
            "loss": float(stats[0] / dp_size),
            "grad_norm": grad_norm,
            "tok_per_s": float(stats[1] / elapsed),
            "active_slots": float(stats[3] / dp_size),
            "hbm_gib": _hbm_gib(self.device),
            "ram_gib": _ram_gib(),
            "lr_factor": lr_factor,
            "tokens": int(stats[1]),
            "prm_active_tokens": int(stats[2]),
            "step_seconds": elapsed,
        }
        interval = self.config.slot_stats_interval
        if interval > 0 and (self.global_step + 1) % interval == 0:
            self.last_metrics["slot_utilization"] = self._collect_slot_utilization()
        self.loss_history.append(self.last_metrics["loss"])
        if self.rank == 0 and (self.global_step + 1) % max(1, self.config.log_interval) == 0:
            line = json.dumps(self.last_metrics)
            logger.info("PRM_STEP %s", line)
            if self.config.metrics_jsonl:
                with open(self.config.metrics_jsonl, "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        return self.last_metrics["loss"]

    def _collect_slot_utilization(self) -> dict[str, dict[str, Any]]:
        """Stage-2 PKM slot utilization of every mounted layer since the last collection, summed over all ranks
        (each rank counts the hits its own table shard holds), with a structured warning per collapsed layer."""
        prm_layers = [
            (layer_idx, layer.prm_module)
            for layer_idx, _, layer in resolve_prm_mounted_layers(self.model, self.mounted_layers)
            if isinstance(layer.prm_module, PRMV6Layer)
        ]
        local = [prm.get_slot_utilization_stats(reset=True) for _, prm in prm_layers]
        counts = self._comm_tensor(
            [stats[key] for stats in local for key in ("tracked_slots", "active_slots", "total_hits")], torch.float64
        ).reshape(len(local), 3)
        # worst rank: its hottest-1% share and whether it warned
        worst = self._comm_tensor(
            [value for stats in local for value in (stats["top1pct_hit_share"], float(stats["collapse_warning"]))],
            torch.float64,
        ).reshape(len(local), 2)
        if self._is_dist and len(local) > 0:
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            dist.all_reduce(worst, op=dist.ReduceOp.MAX)
        report: dict[str, dict[str, Any]] = {}
        for (layer_idx, _), (tracked, active, hits), (top_share, warned) in zip(
            prm_layers, counts.tolist(), worst.tolist(), strict=True
        ):
            entry = {
                "tracked_slots": int(tracked),
                "active_slots": int(active),
                "total_hits": int(hits),
                "active_slot_ratio": active / tracked if tracked else 0.0,
                "dead_slot_ratio": 1.0 - active / tracked if tracked else 0.0,
                "max_rank_top1pct_hit_share": top_share,
                "collapse_warning": bool(warned),
            }
            report[str(layer_idx)] = entry
            if entry["collapse_warning"] and self.rank == 0:
                alert = {"step": self.global_step + 1, "phase": self.phase, "layer": layer_idx, **entry}
                logger.warning("PRM_SLOT_COLLAPSE %s", json.dumps(alert))
        return report

    # ---- CPT ----------------------------------------------------------------------------------------------------

    def _legacy_vocab_size(self) -> int:
        with torch.no_grad():
            return int(self.lm_head(torch.zeros(1, self.config.hidden_size, device=self.device)).shape[-1])

    def _hidden_state_logits(self, batch: dict[str, Any], bank_key: str) -> torch.Tensor:
        """Isomorphic test model: hidden states in, ``lm_head`` logits out."""
        if self.lm_head is None:
            raise RuntimeError("hidden-state batches need lm_head to produce logits")
        self._wait_for_sparse_weights()  # this model takes no PRM context: its mounted layers cannot wait
        hidden = self.model(
            hidden_states=batch["hidden_states"].to(self.device),
            active_bank_ids=batch[bank_key].to(self.device),
            prm_active_mask=batch["prm_active_mask"].to(self.device),
            use_cutoff=True,
        )
        return self.lm_head(hidden)

    def _cpt_microbatch_loss(self, item: Any) -> tuple[torch.Tensor, float, float]:
        """``(cross entropy, counted tokens, PRM-active tokens)`` of one microbatch."""
        if isinstance(item, dict) and "hidden_states" in item:
            doc_hash = item.get("doc_hash64")
            if doc_hash is not None:
                if doc_hash in self.seen_doc_hashes:
                    raise RuntimeError(f"Duplicate document hash {doc_hash:016x} encountered during training!")
                self.seen_doc_hashes.add(doc_hash)
            if "labels" not in item:
                raise ValueError("a hidden-state CPT batch needs next-token 'labels' for the cross entropy")
            logits = self._hidden_state_logits(item, "active_bank_ids")
            labels = item["labels"].to(self.device)
            loss_mask = item.get("loss_mask")
            loss, count = masked_lm_cross_entropy(
                logits, labels, None if loss_mask is None else loss_mask.to(self.device)
            )
            return loss, float(count), float(item["prm_active_mask"].sum())
        if self.adapter is None:
            raise RuntimeError("token microbatches need a PRMTokenModelAdapter")
        microbatch = self._to_microbatch(item)
        first_step_of_wave1 = (
            self.config.wave_id == 1 and not self._prm_updated_any and not self._step0_checked
        )
        if self.config.check_step0_identity and first_step_of_wave1:
            self._assert_step0_zero_perturbation(microbatch)
        logits = self.adapter.forward_logits(microbatch, self.config.wave_banks)
        loss, count = masked_lm_cross_entropy(
            logits, microbatch.labels, microbatch.loss_mask, vocab_parallel=self.adapter.vocab_parallel
        )
        return loss, float(count), float(self.adapter.last_context.prm_active_mask.sum())

    def _assert_step0_zero_perturbation(self, microbatch: CPTMicrobatch) -> None:
        """Before the first update ``v_s == 0``: the logits with and without PRM must be bit-identical."""
        with torch.no_grad(), self._ema_recording_paused():
            base = self.adapter.forward_logits(microbatch, self.config.wave_banks, prm=False)
            with_prm = self.adapter.forward_logits(microbatch, self.config.wave_banks)
        # a microbatch without a PRM-active token proves nothing: the step's next microbatch is checked instead
        self._step0_checked = bool(self.adapter.last_context.prm_active_mask.any())
        max_delta = float((with_prm.float() - base.float()).abs().max())
        if max_delta != 0.0:
            raise RuntimeError(f"PRM-V6 step-0 zero-perturbation violated: max |delta logit| = {max_delta}")
        logger.info("PRM-V6 step-0 zero-perturbation holds on rank %d (max |delta logit| == 0.0).", self.rank)

    def _train_step_cpt(self, batch: Any) -> float:
        """One optimizer step: cross entropy over the step's microbatches, EMA, gradient sync, updates."""
        items = batch if isinstance(batch, list) else [batch]
        started = time.perf_counter()
        lr_factor = self._begin_step()
        loss_sum = tokens = active_tokens = 0.0
        for item in items:
            loss, count, active = self._cpt_microbatch_loss(item)
            (loss / len(items)).backward()
            self._bound_sparse_gradients()
            loss_sum += float(loss.detach())
            tokens += count
            active_tokens += active
        self._commit_centerer_emas()
        return self._finish_step(loss_sum / len(items), tokens, active_tokens, lr_factor, started)

    def _run_cpt_steps(self, phase: str, stream_key: str, total_steps: int) -> None:
        self._enter_phase(phase)
        logger.info(
            "Starting %s: wave=%d, steps=%d (from %d).", phase, self.config.wave_id, total_steps, self.phase_step
        )
        while self.phase_step < total_steps:
            batches = self._fetch_step_batches(*self._step_stream(phase, stream_key))
            if batches is None:
                logger.warning(
                    "%s: the corpus ran dry on some rank after %d of %d steps; all ranks leave the phase here.",
                    phase,
                    self.phase_step,
                    total_steps,
                )
                break
            self._train_step_cpt(batches)
            self.phase_step += 1
            self.global_step += 1
            if self.global_step % self.config.checkpoint_interval == 0:
                self.save_checkpoint()

    def _step_stream(self, phase: str, stream_key: str) -> tuple[str, int]:
        """``(stream key, microbatches)`` of the next step. The last ``polish_long_seq_ratio`` of the Wave 1
        Polish steps read the long-sequence stream when one is attached: pre_attn then also trains on
        long-range attention before it is sealed."""
        config = self.config
        if phase == "wave1_polish" and "polish_long" in self._streams and config.polish_long_seq_ratio > 0:
            long_steps = int(round(config.polish_steps * config.polish_long_seq_ratio))
            if self.phase_step >= config.polish_steps - long_steps:
                return "polish_long", config.polish_long_grad_accum_steps
        return stream_key, config.grad_accum_steps

    def run_fill_phase(self, data_iterator: Any | None = None) -> None:
        """Run the Fill stage for active wave banks with backbone frozen."""
        self.attach_data(cpt_data=data_iterator)
        self._run_cpt_steps("fill", "cpt", self.config.fill_steps)
        self.phase_step = 0
        self.phase = "fill_done"
        logger.info("Fill Phase successfully completed at step %d.", self.global_step)

    def run_polish_phase(self, data_iterator: Any | None = None) -> None:
        """Wave 1 Polish: also train the mounted layers' pre_attn. The seal waits for OPD."""
        if self.config.wave_id >= 2:
            logger.info("Wave %d >= 2: skipping Polish phase.", self.config.wave_id)
            self._verify_pre_attn_unaltered()
            return
        self.attach_data(polish_data=data_iterator)
        self._run_cpt_steps("wave1_polish", "polish", self.config.polish_steps)
        self.phase_step = 0
        self.phase = "polish_done"
        logger.info("Wave 1 Polish Phase completed at step %d (pre_attn is sealed after OPD).", self.global_step)

    # ---- export -------------------------------------------------------------------------------------------------

    def _local_bank_weights(self) -> tuple[dict[tuple[int, int], torch.Tensor], dict[str, int]]:
        """Packed ``[u || v]`` of the wave banks this rank holds, per mounted layer, with its stripe layout."""
        weights: dict[tuple[int, int], torch.Tensor] = {}
        layout = {"stripe_rank": 0, "stripe_world": 1, "slots_per_bank": 0}
        packed_by_table: dict[tuple[int, int], torch.Tensor] = {}
        wave = set(self.config.wave_banks)
        for layer_idx, _, layer in resolve_prm_mounted_layers(self.model, self.mounted_layers):
            table = layer.prm_module.memory_table
            layout = {
                "stripe_rank": table.local_rank,
                "stripe_world": table.local_world_size,
                "slots_per_bank": table.slots_per_bank,
            }
            for bank_id, bank in zip(table.local_bank_ids, table.banks, strict=True):
                if bank_id not in wave:
                    continue
                key = (id(table), bank_id)
                if key not in packed_by_table:
                    packed_by_table[key] = torch.cat(
                        [bank.u.detach().float().cpu(), bank.v.detach().float().cpu()], -1
                    )
                weights[(layer_idx, bank_id)] = packed_by_table[key]
        return weights, layout

    def _export_archive(self, output_dir: str, bank_weights: dict[tuple[int, int], torch.Tensor]):
        return export_prm_manifest_and_archive(
            output_dir=output_dir,
            wave_id=self.config.wave_id,
            hidden_size=self.config.hidden_size,
            bank_weights=bank_weights,
            active_bank_ids=self.config.wave_banks,
            mount_layers=self.mounted_layers,
            group_size=self.config.group_size,
            pkm_grid_size=self.config.pkm_grid_size,
            pkm_heads=self.config.pkm_heads,
            total_banks=self._sparse_tables[0].total_banks if self._sparse_tables else 0,
            # Wave 1's first export precedes its seal: it records none
            pre_attn_sha256=self._manifest_seals[0] or None,
            sealed_dense_sha256=self._manifest_seals[1] or None,
            min_sqnr_db=self.config.min_sqnr_db,
            verify_sqnr=not self.config.skip_sqnr_check,
        )

    def run_export_phase(
        self, export_phase: str = EXPORT_PHASE_CPT_DONE, opd_steps: int = 0
    ) -> tuple[str, dict[str, Any]]:
        """Export the wave's banks to int4_sym_g32 shards with ``prm_manifest.json``.

        ``export_phase`` and ``opd_steps`` go into the manifest: ``cpt_done`` is the export after Fill / Polish,
        ``opd_done`` the one after OPD, which replaces it (OPD keeps training the banks, so the first archive is
        stale by then). The trainer's own phase only moves for the ``cpt_done`` export.

        Multi-rank: the first replica of every sparse shard exports the banks (or slot stripes) it holds into its
        own part directory; rank 0 moves whole banks into ``export_dir``, interleaves slot stripes into one file
        per (layer, bank), verifies that every wave bank arrived complete and writes the global manifest.
        """
        if export_phase not in (EXPORT_PHASE_CPT_DONE, EXPORT_PHASE_OPD_DONE):
            raise ValueError(f"export_phase must be cpt_done or opd_done, got {export_phase!r}")
        stamp = {"phase": export_phase, "opd_steps": int(opd_steps)}
        after_cpt = export_phase == EXPORT_PHASE_CPT_DONE
        if after_cpt:
            self.phase = "export"
        self._sync_sparse()
        logger.info(
            "Starting int4_sym_g32 export (%s) for Wave %d (banks: %s).",
            export_phase,
            self.config.wave_id,
            self.config.wave_banks,
        )
        bank_weights, layout = self._local_bank_weights()
        manifest_path = os.path.join(self.config.export_dir, MANIFEST_FILENAME)
        if not self._is_dist:
            manifest_path, manifest = self._export_archive(self.config.export_dir, bank_weights)
            manifest = {**manifest, **stamp}
            _write_json_atomically(manifest_path, manifest)
        else:
            part = None
            if self.topology.dp_rank == 0 and bank_weights:  # replicas of a shard are identical: one exports
                part_dir = os.path.join(self.config.export_dir, EXPORT_PARTS_DIR, f"rank_{self.rank:04d}")
                _, part_manifest = self._export_archive(part_dir, bank_weights)
                part = {"dir": part_dir, "manifest": part_manifest, **layout}
            parts: list[dict[str, Any] | None] = [None] * self.world_size
            dist.all_gather_object(parts, part)
            manifest = self._assemble_export([p for p in parts if p is not None], stamp) if self.rank == 0 else {}
            dist.barrier()
            if self.rank != 0:
                with open(manifest_path, encoding="utf-8") as f:
                    manifest = json.load(f)
        if after_cpt:
            self.phase = "export_done"
            if self.config.wave_id == 1:
                self._save_cpt_done_dense_state()
        logger.info("int4_sym_g32 manifest (%s) and shards saved to %s", export_phase, manifest_path)
        return manifest_path, manifest

    def _save_cpt_done_dense_state(self) -> str | None:
        """Write Wave 1's post-Polish dense state (pre_attn + Reader + EMA) to ``export_dir/cpt_done_dense.pt`` so
        the SGLang OPD rollout sampler can load trained dense weights before Wave 1 OPD produces the final seal."""
        is_first_replica = _group_size(self.dp_group) == 1 or dist.get_group_rank(self.dp_group, self.rank) == 0
        if not is_first_replica:
            return None
        tp_size = _group_size(self.tp_group)
        base_path = os.path.join(self.config.export_dir, "cpt_done_dense.pt")
        path = (
            base_path
            if tp_size == 1 or dist.get_group_rank(self.tp_group, self.rank) == 0
            else f"{base_path}.tp{dist.get_group_rank(self.tp_group, self.rank):02d}"
        )
        digests = compute_sealed_dense_sha256(self.model, self.mounted_layers)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "wave_id": self.config.wave_id,
            "phase": EXPORT_PHASE_CPT_DONE,
            "sealed_dense_sha256": digests,
            "pre_attn_sha256": _pre_attn_part(digests),
            "state": self._sealed_dense_state(),
        }
        torch.save(payload, f"{path}.tmp")
        os.replace(f"{path}.tmp", path)
        return path

    def _assemble_export(self, parts: list[dict[str, Any]], stamp: dict[str, Any] | None = None) -> dict[str, Any]:
        """Rank 0: merge the ranks' parts into one flat archive. ``export_dir`` must be visible to all ranks.
        ``stamp`` (the export phase and its OPD step count) is added to the manifest."""
        export_dir = self.config.export_dir
        by_key: dict[tuple[int, int], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        for part in parts:
            for shard in part["manifest"]["shards"]:
                by_key.setdefault((shard["layer_idx"], shard["bank_id"]), []).append((part, shard))
        expected = {(layer, bank) for layer in self.mounted_layers for bank in self.config.wave_banks}
        if set(by_key) != expected:
            raise RuntimeError(
                f"int4_sym_g32 export is incomplete: missing (layer, bank) {sorted(expected - set(by_key))[:8]}, "
                f"unexpected {sorted(set(by_key) - expected)[:8]}"
            )
        slots_per_bank = parts[0]["slots_per_bank"]
        shards = []
        sqnr_ledger = _SqnrLedger()
        has_power_stats = False
        for (layer_idx, bank_id), stripes in sorted(by_key.items()):
            stripes.sort(key=lambda entry: entry[0]["stripe_rank"])
            world = stripes[0][0]["stripe_world"]
            if [part["stripe_rank"] for part, _ in stripes] != list(range(world)):
                raise RuntimeError(
                    f"layer {layer_idx} bank {bank_id}: slot stripes {[p['stripe_rank'] for p, _ in stripes]} "
                    f"do not cover 0..{world - 1} exactly once"
                )
            filename = stripes[0][1]["file"]
            target = os.path.join(export_dir, filename)
            sources = [os.path.join(part["dir"], shard["file"]) for part, shard in stripes]
            for source, (_, shard) in zip(sources, stripes, strict=True):
                if not os.path.isfile(source) or _file_sha256(source) != shard["sha256"]:
                    raise RuntimeError(
                        f"export part {source} is missing or corrupt on rank 0: export_dir must be shared"
                    )
            if world == 1:
                os.replace(sources[0], target)
            else:
                stride = stripes[0][1]["byte_size"] // stripes[0][1]["num_slots"]
                merged = np.empty((slots_per_bank, stride), dtype=np.uint8)
                for stripe_rank, source in enumerate(sources):
                    merged[stripe_rank::world] = np.fromfile(source, dtype=np.uint8).reshape(-1, stride)
                merged.tofile(target)
            shard_meta: dict[str, Any] = {
                "layer_idx": layer_idx,
                "bank_id": bank_id,
                "file": filename,
                "byte_offset": 0,
                "num_slots": slots_per_bank,
                "byte_size": os.path.getsize(target),
                "sha256": _file_sha256(target),
            }
            if all("signal_power" in s and "noise_power" in s for _, s in stripes):
                has_power_stats = True
                nz = sum(int(s.get("nonzero_slots", 0)) for _, s in stripes)
                sig = sum(float(s["signal_power"]) for _, s in stripes)
                noise = sum(float(s["noise_power"]) for _, s in stripes)
                sqnr_ledger.add(layer_idx, nz, sig, noise)
                shard_meta["nonzero_slots"] = nz
                shard_meta["signal_power"] = sig
                shard_meta["noise_power"] = noise
                shard_meta["sqnr_db"] = _manifest_sqnr_db(_sqnr_db_from_power(sig, noise)) if nz else None
            shards.append(shard_meta)
        manifest = {**parts[0]["manifest"], "num_slots_per_bank": slots_per_bank, "shards": shards, **(stamp or {})}
        if has_power_stats:
            ref_summary = parts[0]["manifest"].get("sqnr_summary") or {}
            manifest["sqnr_summary"] = sqnr_ledger.summary(
                min_sqnr_db=float(ref_summary.get("min_sqnr_db_threshold", self.config.min_sqnr_db)),
                verified=bool(ref_summary.get("verified", not self.config.skip_sqnr_check)),
            )
        _write_json_atomically(os.path.join(export_dir, MANIFEST_FILENAME), manifest)
        shutil.rmtree(os.path.join(export_dir, EXPORT_PARTS_DIR), ignore_errors=True)
        return manifest

    # ---- OPD ----------------------------------------------------------------------------------------------------

    def _opd_token_sample(self, item: Any) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor, torch.Tensor, str]:
        """Replayed token sequence: the frozen early layers recompute the cutoff hidden states under no_grad (the
        PRM context cuts the graph there), the student replays the recorded banks, the teacher runs without PRM
        on the pointer-swapped original pre_attn."""
        microbatch = self._to_microbatch(item)
        real = microbatch.num_real_tokens
        replay_ctx = DualLevelOPDReplayContext(
            model=self.model,
            prm_stage1_bank_ids=microbatch.active_bank_ids,
            prm_active_mask=microbatch.prm_active_mask,
            moe_routed_experts=microbatch.routed_experts,
        )
        replay_ctx.enter_teacher_autonomous()
        with (
            torch.no_grad(),
            self.whitebox_teacher.teacher_context(require_moe_r3_replay=replay_ctx.require_moe_r3_replay),
        ):
            teacher_logits = self.adapter.forward_logits(microbatch, self.config.wave_banks, prm=False)[:real]
        with replay_ctx.student_replay_context():
            student_logits = self.adapter.forward_logits(microbatch, self.config.wave_banks)[:real]
            # the logits are the "hidden states" of an identity head: the KL chunks them and backpropagates into them
            loss, metrics = self.kl_loss_fn(
                student_hidden=student_logits,
                teacher_hidden=teacher_logits,
                lm_head=lambda logits: logits,
                return_token_kl=True,
            )
        return (
            loss,
            metrics,
            microbatch.active_bank_ids[:real],
            microbatch.prm_active_mask[:real],
            microbatch.sample_mode,
        )

    def _opd_hidden_sample(self, sample: dict[str, Any]):
        """Isomorphic test model: precomputed hidden states, PRM toggled by the pointer-swap teacher."""
        sample = validate_and_prepare_opd_replay(sample=sample, current_wave_banks=self.config.wave_banks)
        bank_ids = sample["prm_stage1_bank_ids"].to(self.device)
        batch = {**sample, "active_bank_ids": bank_ids}
        hidden = dict(
            hidden_states=batch["hidden_states"].to(self.device),
            active_bank_ids=bank_ids,
            prm_active_mask=batch["prm_active_mask"].to(self.device),
            use_cutoff=True,
        )
        routed_experts = sample.get("moe_routed_experts")
        if routed_experts is None:
            routed_experts = sample.get("routed_experts")
        if isinstance(routed_experts, torch.Tensor):
            routed_experts = routed_experts.to(self.device)
        replay_ctx = DualLevelOPDReplayContext(
            model=self.model,
            prm_stage1_bank_ids=bank_ids,
            prm_active_mask=hidden["prm_active_mask"],
            moe_routed_experts=routed_experts,
        )
        self._wait_for_sparse_weights()  # this model takes no PRM context: its mounted layers cannot wait
        replay_ctx.enter_teacher_autonomous()
        with (
            torch.no_grad(),
            self.whitebox_teacher.teacher_context(require_moe_r3_replay=replay_ctx.require_moe_r3_replay),
        ):
            h_teacher = self.model(**hidden)
        with replay_ctx.student_replay_context():
            h_student = self.model(**hidden)
            loss, metrics = self.kl_loss_fn(student_hidden=h_student, teacher_hidden=h_teacher, return_token_kl=True)
        return loss, metrics, bank_ids, hidden["prm_active_mask"], str(sample.get("mode", ""))

    def _train_step_opd(self, sample: Any) -> float:
        """One distillation step: teacher and student forward, chunked vocab-parallel KL, updates. Every token's
        divergence is kept with its banks for the per-bank p95 report."""
        items = sample if isinstance(sample, list) else [sample]
        started = time.perf_counter()
        lr_factor = self._begin_step()
        loss_sum = tokens = active_tokens = 0.0
        for item in items:
            is_hidden = isinstance(item, dict) and "hidden_states" in item
            loss, metrics, bank_ids, mask, mode = (
                self._opd_hidden_sample(item) if is_hidden else self._opd_token_sample(item)
            )
            self._bound_sparse_gradients()  # the KL backpropagated inside kl_loss_fn
            self.opd_kl.update(
                metrics["token_div"], metrics["token_reverse_kl"], metrics["token_forward_kl"], bank_ids, mask, mode
            )
            loss_sum += float(loss)
            tokens += float(mask.numel())
            active_tokens += float(mask.sum())
        if len(items) > 1:  # the KL backpropagates each sample's mean; a step is their mean
            for param in [*self._dense_params(), *self._sparse_params()]:
                if param.grad is not None:
                    param.grad.div_(len(items))
        return self._finish_step(loss_sum / len(items), tokens, active_tokens, lr_factor, started)

    def run_opd_phase(self, opd_iterator: Any | None = None) -> None:
        """White-box OPD with the sparse moments reset, the Reader and the EMA frozen."""
        self.attach_data(opd_data=opd_iterator)
        self._sync_sparse()
        if self._enter_phase("opd"):
            # CPT -> OPD transition: zero the sparse moments once (a mid-OPD resume keeps the restored ones)
            if self.sparse_optimizer is not None:
                self.sparse_optimizer.zero_moments(reset_steps=True)
            self.opd_kl = self._new_kl_accumulator()
        self.kl_loss_fn = ChunkedVocabParallelKL(
            lm_head=self.lm_head,
            chunk_size=self.config.chunk_size,
            mode=self.config.opd_kl_mode,
            temperature=self.config.opd_temperature,
            tp_group=self.tp_group if self.adapter is not None and self.adapter.vocab_parallel else None,
            tp_lm_heads=self.tp_lm_heads,
        )
        logger.info(
            "Starting OPD Phase: wave=%d, mode=%s, steps=%d (from %d).",
            self.config.wave_id,
            self.config.opd_kl_mode,
            self.config.opd_steps,
            self.phase_step,
        )
        while self.phase_step < self.config.opd_steps:
            samples = self._fetch_step_batches("opd", self.config.opd_grad_accum_steps)
            if samples is None:
                logger.warning("OPD replay ran dry after %d of %d steps.", self.phase_step, self.config.opd_steps)
                break
            self._train_step_opd(samples)
            self.phase_step += 1
            self.global_step += 1
            if self.global_step % self.config.checkpoint_interval == 0:
                self.save_checkpoint()

        self._sync_sparse()
        report = self._write_opd_kl_report()
        self._opd_steps_completed = self.phase_step
        self.opd_failure_reason = report["opd_failure_reason"]
        summary = {
            "wave_id": self.config.wave_id,
            "opd_passed": report["opd_passed"],
            "opd_failure_reason": report["opd_failure_reason"],
            "opd_steps_run": report["opd_steps_run"],
            "opd_steps_requested": report["opd_steps_requested"],
            "p95_kl": report["p95_kl"],
            "threshold": self.config.kl_acceptance_threshold,
            **report["replay_stats"],
        }
        if self.rank == 0:
            logger.info("PRM_OPD_SUMMARY %s", json.dumps(summary))
            if self.config.metrics_jsonl:
                with open(self.config.metrics_jsonl, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"event": "opd_summary", **summary}) + "\n")
        if not report["opd_passed"]:
            # phase_step stays where OPD stopped: a relaunch with --resume continues it once the replay has
            # more samples (or --opd-steps was raised). Nothing is sealed and the archive is not exported again.
            self.phase = PHASE_OPD_FAILED
            if self.rank == 0:
                logger.error("PRM_OPD_GATE_FAILED %s", json.dumps(summary))
            return
        self.phase_step = 0
        self._finish_passed_opd()
        if self.phase == "opd_done":
            logger.info("OPD Phase completed at step %d (p95 D_KL %.5f).", self.global_step, report["p95_kl"])

    def _finish_passed_opd(self) -> None:
        """After a passed OPD: Wave 1 seals its dense state unless the long-context gate blocks it (phase
        ``seal_blocked``, resumable); the later waves check that theirs never moved."""
        if self.config.wave_id == 1:
            self.seal_block_reasons = self._long_context_gate_problems()
            if self.seal_block_reasons:
                self.phase = PHASE_SEAL_BLOCKED
                self._save_sealed_dense_state(candidate=True)
                if self.rank == 0:
                    blocked = {"wave_id": 1, "report": self.config.long_context_gate_report}
                    logger.error(
                        "PRM_LONG_CONTEXT_GATE_FAILED %s",
                        json.dumps({**blocked, "problems": self.seal_block_reasons}),
                    )
                return
            self._seal_pre_attn()
        else:
            self._verify_pre_attn_unaltered()
        self.phase = "opd_done"

    def _opd_replay_stats(self) -> dict[str, int]:
        """The replay streams' counters summed over all ranks; ``opd_truncated_skipped`` (responses that did not
        fit ``max_seq_len`` and were dropped) and ``opd_left_truncated`` are always present."""
        stream = self._streams.get("opd")
        if isinstance(stream, TPBroadcastStream):
            stream = stream.stream  # None on the TP ranks that do not read
        local = stream.stats() if isinstance(stream, OPDReplayJSONLDataset) else {}
        gathered: list[dict[str, int] | None] = [local]
        if self._is_dist:
            gathered = [None] * self.world_size
            dist.all_gather_object(gathered, local)
        total = {"opd_truncated_skipped": 0, "opd_left_truncated": 0}
        for stats in gathered:
            for key, value in (stats or {}).items():
                total[key] = total.get(key, 0) + int(value)
        return total

    def _write_opd_kl_report(self) -> dict[str, Any]:
        """Merge the token divergences of all data-parallel ranks and write the per-bank p95 D_KL report."""
        accumulator = self.opd_kl
        if self._is_dist:
            # the TP ranks of one replica saw the same tokens: only its first TP rank contributes
            tp_rank = dist.get_group_rank(self.tp_group, self.rank) if _group_size(self.tp_group) > 1 else 0
            states: list[dict[str, Any] | None] = [None] * self.world_size
            dist.all_gather_object(states, self.opd_kl.state() if tp_rank == 0 else None)
            accumulator = self._new_kl_accumulator()
            accumulator.merge(states)
        report = accumulator.report(
            wave_id=self.config.wave_id,
            wave_banks=self.config.wave_banks,
            mode=self.config.opd_kl_mode,
            temperature=self.config.opd_temperature,
            **(
                {}
                if self.config.kl_acceptance_threshold is None
                else {"threshold": self.config.kl_acceptance_threshold}
            ),
        )
        # The gate, the same in every wave: all requested steps ran (a replay that ran dry did not finish the
        # distillation), tokens were distilled, and the per-bank p95 D_KL is within the threshold.
        threshold = self.config.kl_acceptance_threshold
        if self.phase_step < self.config.opd_steps:
            failure = OPD_FAILURE_REPLAY_EXHAUSTED
        elif report["global"]["all_tokens"] <= 0:
            failure = OPD_FAILURE_NO_TOKENS
        elif threshold is not None and not report["p95_kl"] <= threshold:
            failure = OPD_FAILURE_KL_THRESHOLD
        else:
            failure = None
        report.update(
            opd_passed=failure is None,
            opd_failure_reason=failure,
            opd_steps_run=int(self.phase_step),
            opd_steps_requested=int(self.config.opd_steps),
            replay_stats=self._opd_replay_stats(),
        )
        if self.rank == 0:
            write_opd_kl_report(self.config.opd_kl_report_path, report)
            logger.info("Per-bank p95 D_KL report written to %s", self.config.opd_kl_report_path)
        self.opd_kl_report = report
        return report

    # ---- lifecycle ----------------------------------------------------------------------------------------------

    def train_wave(
        self,
        cpt_data: Any | None = None,
        polish_data: Any | None = None,
        opd_data: Any | None = None,
        polish_long_data: Any | None = None,
    ) -> None:
        """Run the configured wave from its current phase: Fill -> Polish -> export -> OPD -> export again.

        OPD keeps training the banks, so the archive written before it is stale once OPD ran: the ``opd_done``
        export replaces it before the ``completed`` checkpoint, which therefore implies that archive exists.

        A wave whose OPD gate failed, or whose Wave 1 seal the long-context gate blocked, ends in phase
        ``opd_failed`` / ``seal_blocked`` with a checkpoint to resume from: it is not sealed, not exported
        again and never ``completed`` (``exit_code`` is non-zero)."""
        self.attach_data(cpt_data, polish_data, opd_data, polish_long_data)
        if self.phase == "init":
            self._begin_fresh_run()
        self.preflight_wave_start()

        if self.phase in ("init", "fill"):
            self.run_fill_phase()
        if self.phase in ("fill_done", "wave1_polish") and self.config.wave_id == 1:
            self.run_polish_phase()
        if self.phase in ("fill_done", "polish_done", "export"):
            self.run_export_phase()
            self.save_checkpoint()  # the OPD launch resumes from this ``export_done`` snapshot
        if self.config.cpt_only:
            if self.config.wave_id >= 2:
                self._verify_pre_attn_unaltered()
            logger.info(
                "Wave %d CPT finished (cpt-only): phase=%s, pre_attn not sealed.", self.config.wave_id, self.phase
            )
            return
        if self.phase in ("export_done", "opd", PHASE_OPD_FAILED):
            self.run_opd_phase()
        elif self.phase == PHASE_SEAL_BLOCKED:  # resumed after the gate blocked the seal: OPD itself had passed
            self._finish_passed_opd()
        if self.phase in (PHASE_OPD_FAILED, PHASE_SEAL_BLOCKED):
            self.save_checkpoint()
            logger.error(
                "Wave %d is NOT completed: phase=%s; fix the cause and relaunch with --resume.",
                self.config.wave_id,
                self.phase,
            )
            return
        if self.phase == "opd_done":
            self.run_export_phase(export_phase=EXPORT_PHASE_OPD_DONE, opd_steps=self._opd_steps_completed)

        self.phase = "completed"
        if self.config.wave_id >= 2:
            self._verify_pre_attn_unaltered()
        self.save_checkpoint()
        logger.info("Wave %d lifecycle finished successfully.", self.config.wave_id)

    @property
    def exit_code(self) -> int:
        """The process exit code of this wave as it stands: non-zero when a gate refused it."""
        return {PHASE_OPD_FAILED: EXIT_OPD_GATE_FAILED, PHASE_SEAL_BLOCKED: EXIT_LONG_CONTEXT_GATE_FAILED}.get(
            self.phase, 0
        )

    # ---- Stage 2 calibration benchmark --------------------------------------------------------------------------

    def _first_mount_dx(self, microbatch: CPTMicrobatch) -> torch.Tensor:
        """dX entering the first mounted layer: the graph is cut one layer earlier for this probe, so that
        layer's input is a graph tensor whose gradient came back through the frozen backbone."""
        first_mount = min(self.mounted_layers)
        layers = {layer_idx: layer for layer_idx, _, layer in iter_transformer_layers(self.model)}
        captured: list[torch.Tensor] = []

        def keep_output_grad(module: nn.Module, inputs: Any, output: Any) -> None:
            del module, inputs
            hidden = output[0] if isinstance(output, tuple) else output
            hidden.register_hook(lambda grad: captured.append(grad.detach().float().flatten()))

        handle = layers[first_mount - 1].register_forward_hook(keep_output_grad)
        try:
            self.model.zero_grad(set_to_none=True)
            with self._ema_recording_paused():
                logits = self.adapter.forward_logits(
                    microbatch, self.config.wave_banks, cutoff_layer_idx=first_mount - 1
                )
            loss, _ = masked_lm_cross_entropy(
                logits, microbatch.labels, microbatch.loss_mask, vocab_parallel=self.adapter.vocab_parallel
            )
            loss.backward()
        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)
        if not captured:
            raise RuntimeError(f"no gradient reached the input of the first mounted layer {first_mount}")
        return captured[0]

    def _measure_first_mount_dx_cosine(self, microbatch: CPTMicrobatch) -> tuple[float, bool]:
        """``(cosine, used BF16 dX whitelist)``: dX of the run's backward against the same backward with the
        frozen experts' dX forced to BF16 on every layer (``set_prm_v6_expert_mode``)."""
        from miles_plugins.models.kimi_k3 import mxfp4_experts  # heavy Megatron import, benchmark only

        enabled = mxfp4_experts.prm_v6_experts_enabled()
        whitelist = set(mxfp4_experts.prm_v6_bf16_dx_layers())
        native = self._first_mount_dx(microbatch)
        num_layers = max(layer_idx for layer_idx, _, _ in iter_transformer_layers(self.model)) + 1
        mxfp4_experts.set_prm_v6_expert_mode(enabled=enabled, bf16_dx_layers=set(range(num_layers)))
        try:
            reference = self._first_mount_dx(microbatch)
        finally:
            mxfp4_experts.set_prm_v6_expert_mode(enabled=enabled, bf16_dx_layers=whitelist)
        return float(F.cosine_similarity(native, reference, dim=0)), bool(whitelist)

    def _reduce_max(self, value: float) -> float:
        if not self._is_dist:
            return value
        tensor = self._comm_tensor([value], torch.float64)
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        return float(tensor.item())

    def _abort_stage2_on_oom(self, error: BaseException, completed: int, steps: int, marker_path: str | None):
        """A rank that ran out of memory leaves a marker file and dies. It must not enter another collective:
        its peers are still inside the step's TP / EP / DP collectives waiting for it, and a WORLD vote here
        would hang the job. The non-zero exit lets the launcher take the other ranks down."""
        logger.error("Stage 2 benchmark: out of memory on rank %d after %d steps: %s", self.rank, completed, error)
        if marker_path:
            os.makedirs(os.path.dirname(os.path.abspath(marker_path)), exist_ok=True)
            marker = {
                "schema": STAGE2_OOM_MARKER_SCHEMA,
                "oom_detected": True,
                "rank": self.rank,
                "sustained_steps": completed,
                "requested_steps": steps,
                "peak_hbm_gib": _hbm_gib(self.device),
                "error": str(error).splitlines()[0] if str(error) else type(error).__name__,
            }
            _write_json_atomically(marker_path, marker)
        raise Stage2OutOfMemoryError(
            f"Stage 2 benchmark hit an out-of-memory error on rank {self.rank} after {completed} of {steps} steps"
        ) from error

    def run_stage2_benchmark(
        self,
        cpt_data: Any,
        steps: int,
        cluster: dict[str, Any] | None = None,
        oom_marker_path: str | None = None,
    ) -> dict[str, Any]:
        """Run ``steps`` measured Fill steps on the real model and return the metrics document that
        ``yeto/prm_v6/stage2_k31_calibration.py --metrics-json`` reads. Every field is measured in this run.

        An out-of-memory error on this rank writes ``oom_marker_path`` (when given) and raises
        :class:`Stage2OutOfMemoryError` without another collective; no metrics document exists then."""
        from miles_plugins.kernels.frozen_block_fp8 import check_blackwell_accel_status
        from miles_plugins.kernels.mxfp4_transpose_mxfp8 import get_mxfp4_kernel_backend_info
        from miles_plugins.models.kimi_k3 import mxfp4_experts  # heavy Megatron imports, benchmark only

        if self.adapter is None:
            raise RuntimeError("the Stage 2 benchmark measures a token model (PRMTokenModelAdapter)")
        if oom_marker_path and os.path.exists(oom_marker_path):
            os.remove(oom_marker_path)  # an earlier run's marker says nothing about this one
        self._begin_fresh_run()
        self.attach_data(cpt_data=cpt_data)
        self.preflight_wave_start()
        self._enter_phase("fill")
        self._lr_constant = True
        accel = self.accel_status or check_blackwell_accel_status(self.device)

        queued_batches: list[list[Any]] = []
        probe: CPTMicrobatch | None = None
        while len(queued_batches) < max(steps, 8):
            fetched = self._fetch_step_batches("cpt", self.config.grad_accum_steps)
            if fetched is None:
                break
            queued_batches.append(fetched)
            for candidate_item in fetched:
                candidate = self._to_microbatch(candidate_item)
                if candidate.loss_mask is None or float(candidate.loss_mask.sum()) > 0.0:
                    probe = candidate
                    break
            if probe is not None:
                break
        if not queued_batches:
            raise RuntimeError("the Stage 2 benchmark got no data")
        if probe is None:
            probe = self._to_microbatch(queued_batches[0][0])
        batches = queued_batches.pop(0)
        dx_cosine, used_bf16_dx = self._measure_first_mount_dx_cosine(probe)
        with torch.no_grad():
            base_logits = self.adapter.forward_logits(probe, self.config.wave_banks, prm=False)

        total_banks = self._sparse_tables[0].total_banks
        bank_load = torch.zeros(total_banks, dtype=torch.float64)
        measured_tokens = measured_seconds = 0.0
        completed = 0
        while completed < steps and batches is not None:
            try:
                self._train_step_cpt(batches)
            except torch.OutOfMemoryError as error:
                self._abort_stage2_on_oom(error, completed, steps, oom_marker_path)
            ctx = self.adapter.last_context
            hit = ctx.active_bank_ids[ctx.prm_active_mask.bool()].flatten().cpu()
            bank_load += torch.bincount(hit, minlength=total_banks).to(torch.float64)
            if completed > 0 or steps == 1:  # the first step pays one-time compilation and allocation
                measured_tokens += self.last_metrics["tokens"]
                measured_seconds += self.last_metrics["step_seconds"]
            completed += 1
            self.phase_step += 1
            self.global_step += 1
            if self.global_step % self.config.checkpoint_interval == 0:
                self.save_checkpoint()
            if completed < steps:
                batches = (
                    queued_batches.pop(0)
                    if queued_batches
                    else self._fetch_step_batches("cpt", self.config.grad_accum_steps)
                )

        # every rank is at the same step boundary here and none ran out of memory: collectives are safe again
        self._sync_sparse()
        with torch.no_grad(), self.whitebox_teacher.teacher_context():
            teacher_logits = self.adapter.forward_logits(probe, self.config.wave_banks, prm=False)
        teacher_delta = self._reduce_max(float((teacher_logits.float() - base_logits.float()).abs().max()))
        if _group_size(self.dp_group) > 1:
            reduced = self._comm_tensor(bank_load.tolist(), torch.float64)
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM, group=self.dp_group)
            bank_load = reduced.cpu()
        routed = self.config.wave_banks if self.adapter.stage1_router is not None else range(total_banks)
        routed_load = bank_load[list(routed)]
        # read now, not from the startup report: the first expert GEMMs ran their self-tests since, and a
        # backend that failed one was replaced (by the Fake-QAT reference when none was left)
        w4a8 = get_mxfp4_kernel_backend_info(self.device)
        native_w4a8 = not w4a8["fake_qat"] and mxfp4_experts.prm_v6_experts_enabled()
        tmp_used = (
            shutil.disk_usage(self.config.checkpoint_dir).used if os.path.isdir(self.config.checkpoint_dir) else 0
        )
        return {
            "schema": STAGE2_METRICS_SCHEMA,
            "l27_dx_cosine_sim": dx_cosine,
            "first_mount_layer": min(self.mounted_layers),
            "used_bf16_dx_fallback": used_bf16_dx,
            "w4a8_fwd_active": native_w4a8,
            "mxfp8_dx_active": native_w4a8 and not used_bf16_dx,
            "router_active_banks": int((bank_load > 0).sum()),
            "router_load_max_mean_ratio": float(routed_load.max() / routed_load.mean().clamp_min(1e-12)),
            "bank_load_scores": {str(bank): float(load) for bank, load in enumerate(bank_load.tolist()) if load > 0},
            "teacher_pointer_swap_max_delta_logit": teacher_delta,
            "sustained_steps": completed,
            "requested_steps": steps,
            "oom_detected": False,  # a rank that ran out of memory raised above and left a marker file instead
            "measured_tokens_per_sec": measured_tokens / measured_seconds if measured_seconds > 0 else 0.0,
            "peak_hbm_gib": self._reduce_max(_hbm_gib(self.device)),
            "peak_cgroup_ram_tib": self._reduce_max(_cgroup_peak_ram_bytes()) / float(1 << 40),
            "tmp_data_watermark_gib": self._reduce_max(float(tmp_used)) / GIB,
            "final_loss": self.loss_history[-1] if self.loss_history else None,
            "accel": {"block_fp8": accel["block_fp8"]["backend"], "w4a8_mxfp8": w4a8["backend"]},
            "cluster": cluster or {},
            "code_fingerprint": _file_sha256(os.path.abspath(__file__)),
        }

    # ---- synthetic data for the isomorphic smoke model ----------------------------------------------------------

    def _make_synthetic_batch(self, batch_size: int = 2) -> dict[str, Any]:
        """Generate synthetic batch for internal self-tests."""
        dim = self.config.hidden_size
        top_m = min(len(self.config.wave_banks), 2)
        b_slice = torch.tensor(self.config.wave_banks[:top_m], dtype=torch.int64).unsqueeze(0)
        return {
            "hidden_states": torch.randn(batch_size, dim, device=self.device),
            "active_bank_ids": b_slice.repeat(batch_size, 1).to(self.device),
            "prm_active_mask": torch.ones(batch_size, dtype=torch.bool, device=self.device),
            "labels": torch.randint(0, self._legacy_vocab_size(), (batch_size,), device=self.device),
            "doc_hash64": int(torch.randint(0, 2**60, (1,)).item()),
        }

    def _make_synthetic_opd_sample(self, seq_len: int = 4) -> dict[str, Any]:
        """Generate synthetic OPD replay sample for internal self-tests."""
        dim = self.config.hidden_size
        top_m = min(len(self.config.wave_banks), 2)
        b_slice = torch.tensor(self.config.wave_banks[:top_m], dtype=torch.int64).unsqueeze(0)
        return {
            "hidden_states": torch.randn(seq_len, dim, device=self.device),
            "prm_stage1_bank_ids": b_slice.repeat(seq_len, 1).to(self.device),
            "prm_active_mask": torch.ones(seq_len, dtype=torch.bool, device=self.device),
            "moe_routed_experts": None,
        }


# ----------------------------------------------------------------------------------------------------
# CLI: the argv contract of yeto/prm_v6/launcher.py
# ----------------------------------------------------------------------------------------------------

REAL_MODEL_ONLY_ARGS = ("hf_checkpoint", "tokenizer_path", "jsonl_data", "uint32_data_dir", "opd_replay_jsonl")


def build_arg_parser() -> argparse.ArgumentParser:
    """The trainer's own flags. Anything else on the command line is passed through to Megatron / miles."""
    parser = argparse.ArgumentParser(
        description="PreRouteMem-V6 (PRM-V6) Wave Trainer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = parser.add_argument
    add("--synthetic-smoke", action="store_true", help="Run the small isomorphic CPU model instead of Kimi-K3.1.")
    add("--enable-prm-v6", action="store_true", help="Mount PRM-V6 (required for the real model).")
    add("--wave-id", type=int, default=1, help="Wave index (1 to total-waves).")
    add("--total-waves", type=int, default=4, help="Total number of waves.")
    add("--banks-per-wave", type=int, default=64, help="Number of banks per wave.")
    add("--prm-active-banks", type=str, default=None, help="Comma-separated bank ids of this wave.")
    add("--hidden-size", type=int, default=None, help="Model hidden size; checked against the built model.")
    add("--num-layers", "--prm-num-layers", type=int, default=93, help="Kimi-K3.1 layers: 93, 16 or 4.")
    add("--prm-model-type", type=str, default="kimi-k31", help="scripts/models/<type>.py the model is built from.")
    add("--prm-mount-layers", type=str, default=None, help="Comma-separated 0-based PRM mount layers.")
    add("--prm-router-layer-idx", type=int, default=None, help="Layer whose output Stage-1 routes on.")
    add("--prm-cutoff-layer-idx", type=int, default=None, help="Layers before it run under no_grad.")
    add("--prm-router-path", type=str, default=None, help="Fitted Hyb13Router state dict (Stage 2).")
    add("--hf-checkpoint", type=str, default=None, help="Kimi-K3.1 MXFP4 HF checkpoint directory.")
    add("--tokenizer-path", type=str, default=None, help="Tokenizer directory (default: --hf-checkpoint).")
    add("--random-init-for-smoke", action="store_true", help="Real architecture with random weights (16L tests).")
    add("--jsonl-data", type=str, default=None, help="CPT corpus: JSONL file, directory, glob or manifest.")
    add("--uint32-data-dir", type=str, default=None, help="CPT corpus as uint32 mmap shards.")
    add("--opd-replay-jsonl", type=str, default=None, help="OPD replay JSONL written by the rollout runner.")
    add("--seq-len", type=int, default=8192, help="Packed sequence length.")
    add("--prm-prepend-doc-metadata-header", action="store_true", help="Prepend title / repo / path to text docs.")
    add("--prm-carry-prev-anchor-tokens", type=int, default=0, help="Re-feed this much of a cut document's tail.")
    add("--prm-chunk-reroute-tokens", type=int, default=0, help="Re-route plain text every this many tokens.")
    add("--polish-long-seq-len", type=int, default=0, help="Wave 1 Polish long-sequence length (0: off).")
    add("--polish-long-seq-ratio", type=float, default=0.0, help="Share of Polish steps, at its end, run long.")
    add("--global-batch-size", type=int, default=None, help="Sequences per optimizer step over all dense-DP ranks.")
    add("--micro-batch-size", type=int, default=1, help="Sequences per forward; K3.1's DSA needs 1.")
    add("--allow-gbs-round-down", action="store_true", help="Round an indivisible global batch size down.")
    add("--fill-steps", type=int, default=10, help="Training steps for fill phase.")
    add("--polish-steps", type=int, default=5, help="Training steps for polish phase.")
    add("--opd-steps", type=int, default=5, help="Training steps for OPD phase.")
    add("--cpt-only", action="store_true", help="Stop after the export; checkpoint, no OPD, no pre_attn seal.")
    add("--checkpoint-dir", type=str, default="/tmp/prm_ckpt", help="Local NVMe checkpoint directory.")
    add("--checkpoint-interval", type=int, default=5, help="Checkpoint frequency in steps.")
    add("--export-dir", type=str, default="/tmp/prm_export", help="Quantized export directory.")
    add("--sealed-sha256-path", type=str, default=None, help="Path to sealed pre_attn JSON.")
    add("--sealed-dense-state-path", type=str, default=None, help="Wave 1's sealed pre_attn + Reader + EMA.")
    add(
        "--prm-init-archive-dir",
        type=str,
        default=None,
        help="Optional int4_sym_g32 archive to warm-start active wave banks (Stage 5 subset tempering).",
    )
    add("--opd-kl-report-path", "--opd-report-path", type=str, default=None, help="Per-bank p95 D_KL report.")
    add("--opd-kl-mode", choices=list(OPD_KL_MODES), default=DEFAULT_OPD_KL_MODE, help="KL mode.")
    add("--opd-temperature", type=float, default=1.0, help="Distillation temperature.")
    add("--opd-kl-threshold", type=float, default=0.030, help="Per-bank p95 D_KL every wave's OPD must reach.")
    add("--long-context-gate-report", type=str, default=None, help="Wave 1: 64k/256k report gating the seal.")
    add("--prm-min-sqnr-db", type=float, default=DEFAULT_MIN_SQNR_DB, help="int4_sym_g32 export SQNR floor (dB).")
    add("--prm-skip-sqnr-check", action="store_true", help="Record the export SQNR without enforcing the floor.")
    add("--distributed-backend", type=str, default="nccl", help="torch.distributed backend (gloo for CPU tests).")
    add("--ep-size", type=int, default=1, help="Expert-parallel size.")
    add("--dp-size", type=int, default=None, help="Data-parallel size; checked against the derived layout.")
    add("--edp-size", type=int, default=None, help="Expert data-parallel size; checked against the layout.")
    add("--tp-size", type=int, default=1, help="Tensor-parallel size.")
    add("--pp-size", type=int, default=1, help="Pipeline-parallel size; PRM-V6 supports 1.")
    add("--sequence-parallel", action="store_true", help="Megatron sequence parallelism.")
    add("--require-native-blackwell-accel", action="store_true", help="Refuse any Fake-QAT kernel fallback.")
    add("--block-fp8-backbone", action="store_true", help="Convert the frozen backbone projections to Block-FP8.")
    add("--no-moe-recompute", action="store_true", help="Do not recompute MoE activations.")
    add("--sparse-grad", action="store_true", help="Sparse COO bank gradients.")
    add("--lr-sparse", type=float, default=1e-3, help="Sparse bank learning rate.")
    add("--lr-reader", "--lr-dense", type=float, default=1e-4, help="Dense PRM Reader learning rate.")
    add("--lr-pre-attn", type=float, default=DEFAULT_LR_PRE_ATTN, help="pre_attn learning rate.")
    add("--lr-warmup-steps", type=int, default=0, help="Linear warmup steps.")
    add("--lr-decay-style", choices=["cosine", "constant"], default="cosine", help="Learning-rate schedule.")
    add("--metrics-jsonl", type=str, default=None, help="Append every step's metrics to this file (rank 0).")
    add("--prm-slot-stats-interval", type=int, default=100, help="Log PKM slot utilization every N steps (0: off).")
    add("--resume", action="store_true", help="Resume from the newest checkpoint step all ranks hold.")
    add("--stage2-benchmark-steps", type=int, default=0, help="Run this many measured steps and exit.")
    add("--stage2-metrics-out", type=str, default=None, help="Where the Stage 2 benchmark writes its metrics.")
    return parser


def _wave_banks(args: argparse.Namespace) -> list[int]:
    if args.prm_active_banks:
        banks = sorted(int(bank) for bank in args.prm_active_banks.split(",") if bank.strip())
        if len(banks) != args.banks_per_wave:
            raise SystemExit(f"--prm-active-banks lists {len(banks)} banks, --banks-per-wave is {args.banks_per_wave}")
        return banks
    start = (args.wave_id - 1) * args.banks_per_wave
    return list(range(start, start + args.banks_per_wave))


def _config_from_args(args: argparse.Namespace, **overrides: Any) -> PRMCPTConfig:
    fields = dict(
        wave_id=args.wave_id,
        total_waves=args.total_waves,
        banks_per_wave=args.banks_per_wave,
        wave_banks=_wave_banks(args),
        fill_steps=args.fill_steps,
        polish_steps=args.polish_steps,
        opd_steps=args.opd_steps,
        cpt_only=args.cpt_only,
        lr_reader=args.lr_reader,
        lr_pre_attn=args.lr_pre_attn,
        lr_sparse=args.lr_sparse,
        lr_warmup_steps=args.lr_warmup_steps,
        lr_decay_style=args.lr_decay_style,
        checkpoint_dir=args.checkpoint_dir,
        export_dir=args.export_dir,
        sealed_sha256_path=args.sealed_sha256_path,
        sealed_dense_state_path=args.sealed_dense_state_path,
        init_archive_dir=args.prm_init_archive_dir,
        opd_kl_report_path=args.opd_kl_report_path,
        opd_kl_mode=args.opd_kl_mode,
        opd_temperature=args.opd_temperature,
        kl_acceptance_threshold=args.opd_kl_threshold,
        prm_chunk_reroute_tokens=args.prm_chunk_reroute_tokens,
        polish_long_seq_len=args.polish_long_seq_len,
        polish_long_seq_ratio=args.polish_long_seq_ratio,
        long_context_gate_report=args.long_context_gate_report,
        min_sqnr_db=args.prm_min_sqnr_db,
        skip_sqnr_check=args.prm_skip_sqnr_check,
        slot_stats_interval=args.prm_slot_stats_interval,
        checkpoint_interval=args.checkpoint_interval,
        distributed_backend=args.distributed_backend,
        metrics_jsonl=args.metrics_jsonl,
    )
    fields.update(overrides)
    return PRMCPTConfig(**fields)


def _write_stage2_metrics(path: str, metrics: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    logger.info("Stage 2 measured metrics written to %s", path)


def _run_trainer(
    trainer: PRMCPTTrainer,
    args: argparse.Namespace,
    cpt_data: Any,
    opd_data: Any,
    cluster: dict,
    polish_long_data: Any | None = None,
) -> int:
    """Run the benchmark or the wave; returns the process exit code (non-zero when a gate refused the wave)."""
    if args.stage2_benchmark_steps > 0:
        if not args.stage2_metrics_out:
            raise SystemExit("--stage2-benchmark-steps needs --stage2-metrics-out")
        metrics = trainer.run_stage2_benchmark(
            cpt_data,
            args.stage2_benchmark_steps,
            cluster=cluster,
            oom_marker_path=stage2_oom_marker_path(args.stage2_metrics_out, trainer.rank),
        )
        if trainer.rank == 0:
            _write_stage2_metrics(args.stage2_metrics_out, metrics)
        return 0
    if args.resume:
        trainer.resume_from_checkpoint(
            cpt_data=cpt_data, opd_data=opd_data, polish_long_data=polish_long_data, allow_fresh=args.fill_steps > 0
        )
    trainer.train_wave(cpt_data=cpt_data, opd_data=opd_data, polish_long_data=polish_long_data)
    return trainer.exit_code


def _main_synthetic(args: argparse.Namespace, passthrough: list[str]) -> int:
    """``--synthetic-smoke``: the isomorphic CPU model on synthetic hidden states, with the real cross entropy."""
    from miles_plugins.models.kimi_k3.prm_v6.freeze_and_cutoff import IsomorphicKimiK31BlockAttnResModel

    given = [name for name in REAL_MODEL_ONLY_ARGS if vars(args)[name]]
    if given or passthrough:
        raise SystemExit(f"--synthetic-smoke takes no real-model arguments: {given + passthrough}")
    if args.stage2_benchmark_steps > 0:
        raise SystemExit("the Stage 2 benchmark measures the real model; drop --synthetic-smoke")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device("cpu")
    if world_size > 1 and not dist.is_initialized():
        if args.distributed_backend == "nccl" and not torch.cuda.is_available():  # nccl is CUDA's backend
            raise SystemExit("--distributed-backend nccl needs CUDA; pass --distributed-backend gloo on CPU")
        dist.init_process_group(backend=args.distributed_backend, rank=rank, world_size=world_size)
    if args.require_native_blackwell_accel:
        from miles_plugins.kernels.frozen_block_fp8 import check_blackwell_accel_status

        check_blackwell_accel_status(device, require_native=True)

    hidden_size = args.hidden_size or 64
    torch.manual_seed(1234)  # every rank builds the same replica
    config = _config_from_args(args, hidden_size=hidden_size)
    model = IsomorphicKimiK31BlockAttnResModel(
        hidden_size=hidden_size,
        num_layers=4,
        cutoff_layer=2,
        prm_mount_layers=(2, 3),
        total_banks=config.banks_per_wave * config.total_waves,
    ).to(device)
    lm_head = nn.Linear(hidden_size, 1024, bias=False).to(device)
    trainer = PRMCPTTrainer(
        model=model,
        config=config,
        lm_head=lm_head,
        device=device,
        dp_group=dist.group.WORLD if world_size > 1 else None,
    )
    torch.manual_seed(1234 + rank)  # each data-parallel rank draws its own synthetic data
    exit_code = _run_trainer(trainer, args, None, None, cluster={})
    if dist.is_initialized():
        dist.destroy_process_group()
    return exit_code


# ----------------------------------------------------------------------------------------------------
# The real Megatron Kimi-K3.1 path (CUDA only; imports Megatron lazily so CPU processes never load it)
# ----------------------------------------------------------------------------------------------------

# Set by ``_main_megatron`` before the model is built, applied to the TransformerConfig by ``get_prm_k31_spec``.
_PRM_SPEC_RUNTIME: dict[str, Any] = {}
THIS_MODULE = "miles.backends.megatron_utils.prm_cpt_trainer"


def get_prm_k31_spec(args: Any, config: Any, vp_stage: Any) -> Any:
    """The model's own spec function, plus the PRM-V6 runtime objects a command line cannot carry: this rank's
    sharding layout, its stripe / bank process groups and the sparse-gradient switch."""
    from megatron.core.transformer.spec_utils import import_module

    spec = import_module(_PRM_SPEC_RUNTIME["base_spec"])(args, config, vp_stage)
    for name, value in _PRM_SPEC_RUNTIME["config_fields"].items():
        setattr(config, name, value)
    return spec


def _grouped_expert_support_present() -> bool:
    """The frozen experts' grouped ``m_splits`` path exists: the autograd Function and the kernel's per-expert
    dispatch. ``m_splits`` travels in the Function's ``*options``, so its signature cannot be asked for it."""
    from miles_plugins.kernels import mxfp4_transpose_mxfp8  # deferred with the Megatron-side import below
    from miles_plugins.models.kimi_k3 import mxfp4_experts  # heavy Megatron import, real-model path only

    has_function = hasattr(
        mxfp4_experts, "PRMMXFP4GroupedLinearFunction"
    )  # config-access-exempt: an older mxfp4_experts without the PRM-V6 grouped Function must fail the guard
    has_dispatch = hasattr(
        mxfp4_transpose_mxfp8, "_grouped_apply"
    )  # config-access-exempt: an older kernel module without the m_splits dispatch must fail the guard
    return has_function and has_dispatch


def _apply_prm_env_guards(args: argparse.Namespace) -> int:
    """Refuse environment switches that would silently corrupt the run: exits with status 2 on a problem, returns
    0 otherwise. Every rank sees the same environment, so all ranks exit together."""
    from miles_plugins.kernels.mxfp4_transpose_mxfp8 import REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV
    from miles_plugins.models.kimi_k3 import mxfp4_experts  # heavy Megatron imports, real-model path only
    from miles_plugins.models.linear_attn import KDA_BLOCK_FP8_ENV

    problems = []
    if os.environ.get(KDA_BLOCK_FP8_ENV) == "1":
        problems.append(
            f"{KDA_BLOCK_FP8_ENV}=1 quantizes the KDA projections before the checkpoint is loaded (random "
            "weights); use --block-fp8-backbone, which converts after loading"
        )
    if mxfp4_experts.prm_v6_experts_enabled() and not _grouped_expert_support_present():
        problems.append(
            f"{mxfp4_experts.ENABLE_PRM_V6_ENV}=1 needs grouped-expert m_splits support in mxfp4_experts (task 1.3)"
        )
    if os.environ.get(REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV) == "1" and not args.require_native_blackwell_accel:
        problems.append(
            f"{REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV}=1 without --require-native-blackwell-accel: the CLI flag is "
            "the source of truth, pass it"
        )
    if args.pp_size != 1:
        problems.append("PRM-V6 needs --pp-size 1: the lookahead residual cannot cross a pipeline stage")
    if not args.enable_prm_v6:
        problems.append("this trainer trains PRM-V6: pass --enable-prm-v6")
    if problems:
        for problem in problems:
            logger.error("PRM-V6 startup guard: %s", problem)
        sys.exit(2)
    if os.environ.get("NCCL_NVLS_ENABLE") == "1" and int(os.environ.get("RANK", "0")) == 0:
        logger.warning("NCCL_NVLS_ENABLE=1: the K3 production recipe ran with 0; A/B it during calibration.")
    return 0


def _parallel_layout(args: argparse.Namespace, world_size: int) -> tuple[int, int, int]:
    """``(dense DP, expert DP, gradient accumulation)`` derived from the world size, checked against the CLI."""
    model_parallel = args.tp_size * args.pp_size
    if world_size % model_parallel or world_size % (args.ep_size * args.pp_size):
        raise SystemExit(f"WORLD_SIZE {world_size} does not divide into TP {args.tp_size} / EP {args.ep_size}")
    dense_dp, expert_dp = world_size // model_parallel, world_size // (args.ep_size * args.pp_size)
    if args.edp_size is not None and args.edp_size != expert_dp:
        raise SystemExit(f"--edp-size {args.edp_size} != world / EP = {expert_dp}")
    if args.dp_size is not None and args.dp_size not in (dense_dp, expert_dp):
        raise SystemExit(f"--dp-size {args.dp_size} is neither the dense DP {dense_dp} nor the expert DP {expert_dp}")
    if args.global_batch_size is None:
        raise SystemExit("--global-batch-size is required")
    per_step = dense_dp * args.micro_batch_size
    if args.global_batch_size % per_step:
        if not args.allow_gbs_round_down or args.global_batch_size < per_step:
            raise SystemExit(
                f"--global-batch-size {args.global_batch_size} is not a multiple of dense DP {dense_dp} x "
                f"micro batch {args.micro_batch_size} (the dense DP is world / TP, not the expert DP "
                f"{expert_dp}); fix the plan or pass --allow-gbs-round-down"
            )
        logger.warning(
            "--global-batch-size %d rounded down to %d.",
            args.global_batch_size,
            args.global_batch_size // per_step * per_step,
        )
    return dense_dp, expert_dp, args.global_batch_size // per_step


def _megatron_argv(args: argparse.Namespace, dense_dp: int, grad_accum: int, passthrough: list[str]) -> list[str]:
    """The one place the trainer's flag names become Megatron / miles flag names."""
    from miles.utils.external_utils.model_args_utils import load_model_args

    os.environ["MODEL_ARGS_NUM_LAYERS"] = str(args.num_layers)  # kimi-k31.py reads the layer count from here
    argv = [
        *load_model_args(args.prm_model_type).split(),
        "--train-backend", "megatron",
        "--hf-checkpoint", args.hf_checkpoint,
        "--tensor-model-parallel-size", str(args.tp_size),
        "--pipeline-model-parallel-size", str(args.pp_size),
        "--context-parallel-size", "1",
        "--expert-model-parallel-size", str(args.ep_size),
        "--expert-tensor-parallel-size", "1",
        "--seq-length", str(args.seq_len),
        "--micro-batch-size", str(args.micro_batch_size),
        "--global-batch-size", str(grad_accum * dense_dp * args.micro_batch_size),
        "--bf16",
        "--no-gradient-accumulation-fusion",  # no Megatron DDP here, so TE linears must write param.grad
        "--debug-disable-optimizer",
        "--distributed-backend", args.distributed_backend,
        "--enable-prm-v6",
        "--prm-active-banks", ",".join(str(bank) for bank in _wave_banks(args)),
    ]  # fmt: skip
    if args.sequence_parallel:
        argv.append("--sequence-parallel")
    for flag, value in (
        ("--prm-mount-layers", args.prm_mount_layers),
        ("--prm-router-layer-idx", args.prm_router_layer_idx),
        ("--prm-cutoff-layer-idx", args.prm_cutoff_layer_idx),
    ):
        if value is not None:
            argv += [flag, str(value)]
    return argv + passthrough


def _add_prm_plugin_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    from miles_plugins.models.kimi_k3.model import add_prm_v6_args

    add_prm_v6_args(parser)
    return parser


def _new_group_of(rank: int, rank_sets: list[tuple[int, ...]]) -> Any | None:
    """Create every process group of ``rank_sets`` (all ranks must create all of them, in the same order) and
    return the one ``rank`` belongs to."""
    mine = None
    for ranks in rank_sets:
        group = dist.new_group(ranks=list(ranks))
        if rank in ranks:
            mine = group
    return mine


def _sharding_runtime(args: argparse.Namespace, world_size: int, expert_dp: int) -> dict[str, Any]:
    """This rank's two-level bank layout and the groups its table communicates over."""
    from miles_plugins.models.kimi_k3.prm_v6.sharding import TwoLevelShardingLayout

    gpus_per_node = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    layout = TwoLevelShardingLayout(
        num_nodes=world_size // gpus_per_node,
        ep_size=args.ep_size,
        dp_size=expert_dp,
        gpus_per_node=gpus_per_node,
        wave_bank_ids=tuple(_wave_banks(args)),
    )
    rank = dist.get_rank()
    stripe_sets = sorted({layout.stripe_group_ranks(r) for r in range(world_size)})
    bank_sets = sorted({layout.bank_ep_group_ranks(r) for r in range(world_size)})
    reduce_group = _new_group_of(rank, stripe_sets) if layout.stripe_width > 1 else None
    bank_ep_group = _new_group_of(rank, bank_sets) if layout.nodes_per_ep_group > 1 else None
    return {
        "layout": layout,
        "config_fields": {
            "prm_sharding_layout": layout,
            "prm_reduce_group": reduce_group,
            "prm_bank_ep_group": bank_ep_group,
            "prm_sparse_grad": args.sparse_grad,
        },
    }


@contextlib.contextmanager
def _hide_prm_modules_from_hf_load(model: nn.Module) -> Iterator[None]:
    """mbridge maps every parameter to an HF weight, and the base checkpoint has no PRM-V6 weights."""
    hidden = [(layer, layer.prm_module) for _, _, layer in resolve_prm_mounted_layers(model)]
    for layer, _ in hidden:
        layer.prm_module = None
    try:
        yield
    finally:
        for layer, prm_module in hidden:
            layer.prm_module = prm_module


def load_stage1_router_state(router: nn.Module, source: str | dict[str, Any]) -> None:
    """Load a fitted Hyb13Router from a state-dict file (or the state dict itself).

    Two of its buffers are sized by the fit, not by the constructor, and take the saved shape before the state
    loads: ``idf_weights`` (empty until ``fit`` sizes it to the vocabulary) and the SoftWhite projection
    ``softwhite_proj [eff_dim, hidden]`` with the centroids ``[total_banks, eff_dim]``, whose ``eff_dim`` is the
    whitening dimension the router was fitted with (256 by default, 512 for some fits).
    """
    state = torch.load(source, map_location="cpu") if isinstance(source, str) else source
    saved_idf = state.get("idf_weights")
    if saved_idf is not None and saved_idf.shape != router.idf_weights.shape:
        router.idf_weights = torch.empty_like(saved_idf, device=router.idf_weights.device)
    eff_dim = stage1_router_whitening_dim(state, router.hidden_size)
    if eff_dim is not None and eff_dim != router.softwhite_proj.shape[0]:
        device = router.softwhite_proj.device
        router.whitening_dim = router.eff_dim = eff_dim
        router.softwhite_proj = torch.zeros((eff_dim, router.hidden_size), dtype=torch.float32, device=device)
        router.centroids = torch.zeros((router.total_banks, eff_dim), dtype=torch.float32, device=device)
    router.load_state_dict(state)


def stage1_router_whitening_dim(state: dict[str, Any], hidden_size: int) -> int | None:
    """The whitening dimension a saved Hyb13Router was fitted with: the rows of its ``softwhite_proj``. None
    when the state has no such projection (another schema, which ``Hyb13Router.load_state_dict`` refuses)."""
    projection = state.get("softwhite_proj")
    if not isinstance(projection, torch.Tensor) or projection.dim() != 2:
        return None
    if projection.shape[1] != hidden_size:
        raise ValueError(
            f"the Stage-1 router was fitted on hidden size {projection.shape[1]}, this model has {hidden_size}"
        )
    return int(projection.shape[0])


def _build_stage1_router(args: argparse.Namespace, config: Any, device: torch.device) -> Any | None:
    from miles_plugins.models.kimi_k3.prm_v6.router_hyb13 import Hyb13Router

    state = torch.load(args.prm_router_path, map_location="cpu") if args.prm_router_path else None
    # the fitted router decides its whitening dimension; a constructor default would not fit a 512-dim fit
    whitening_dim = None if state is None else stage1_router_whitening_dim(state, config.hidden_size)
    router = Hyb13Router(
        hidden_size=config.hidden_size,
        total_banks=config.prm_total_banks,
        top_m=config.prm_top_m,
        turn_window=config.prm_turn_window,
        **({} if whitening_dim is None else {"whitening_dim": whitening_dim}),
    )
    if state is not None:
        load_stage1_router_state(router, state)
    elif args.random_init_for_smoke:
        logger.warning("No --prm-router-path: random Stage-1 centroids (smoke run only).")
        generator = torch.Generator().manual_seed(7)
        router.centroids.copy_(F.normalize(torch.randn(router.centroids.shape, generator=generator), dim=-1))
    elif args.fill_steps + args.polish_steps + args.stage2_benchmark_steps > 0:
        raise SystemExit("CPT needs the fitted Stage-1 router: pass --prm-router-path")
    else:
        return None  # OPD replays the recorded bank ids
    return router.to(device)


def _polish_long_enabled(args: argparse.Namespace) -> bool:
    """Wave 1 Polish mixes long sequences in: a length, a share of its steps, and Polish steps to apply it to."""
    return (
        args.wave_id == 1 and args.polish_long_seq_len > 0 and args.polish_long_seq_ratio > 0 and args.polish_steps > 0
    )


def _jsonl_cpt_stream(args: argparse.Namespace, seq_len: int, dp_rank: int, dp_world: int) -> JSONLCPTStreamDataset:
    from miles.utils.processing_utils import load_tokenizer

    return JSONLCPTStreamDataset(
        args.jsonl_data,
        tokenizer=load_tokenizer(args.tokenizer_path or args.hf_checkpoint, trust_remote_code=True),
        seq_len=seq_len,
        dp_rank=dp_rank,
        dp_world_size=dp_world,
        strict_schema=True,
        prepend_doc_metadata_header=args.prm_prepend_doc_metadata_header,
        carry_prev_anchor_tokens=args.prm_carry_prev_anchor_tokens,
    )


def _build_polish_long_stream(args: argparse.Namespace, tp_size: int) -> Any | None:
    """The long-sequence stream of the last Wave 1 Polish steps: the JSONL corpus read again from its start in
    ``--polish-long-seq-len`` windows, with its own cursor. None when the mix is off."""
    from miles.backends.training_utils.parallel import get_parallel_state

    if not _polish_long_enabled(args):
        return None
    parallel_state = get_parallel_state()
    stream = None
    if parallel_state.tp.rank == 0:
        stream = _jsonl_cpt_stream(
            args, args.polish_long_seq_len, parallel_state.intra_dp.rank, parallel_state.intra_dp.size
        )
    if tp_size > 1:
        tp_group = parallel_state.tp.group
        stream = TPBroadcastStream(stream, tp_group, dist.get_global_rank(tp_group, 0))
    return stream


def _build_data_streams(args: argparse.Namespace, config: PRMCPTConfig, tp_size: int) -> tuple[Any, Any]:
    """CPT and OPD streams. Only the TP group's first rank reads; the corpus is sharded over the dense DP."""
    from miles.backends.training_utils.parallel import get_parallel_state

    parallel_state = get_parallel_state()
    reads = parallel_state.tp.rank == 0
    dp_rank, dp_world = parallel_state.intra_dp.rank, parallel_state.intra_dp.size
    cpt = opd = None
    if reads and args.jsonl_data:
        cpt = _jsonl_cpt_stream(args, args.seq_len, dp_rank, dp_world)
    elif reads and args.uint32_data_dir:
        cpt = Uint32CPTStream(StreamingUint32MmapDataset(args.uint32_data_dir), args.seq_len, dp_rank, dp_world)
    if reads and args.opd_replay_jsonl:
        opd = OPDReplayJSONLDataset(
            args.opd_replay_jsonl,
            wave_banks=config.wave_banks,
            dp_rank=dp_rank,
            dp_world_size=dp_world,
            # Wave 1 OPD also replays long sequences when Polish mixed them in
            max_seq_len=max(args.seq_len, args.polish_long_seq_len) if _polish_long_enabled(args) else args.seq_len,
            loop=True,
        )
    if tp_size > 1:
        tp_group = parallel_state.tp.group
        src = dist.get_global_rank(tp_group, 0)
        has_cpt, has_opd = bool(args.jsonl_data or args.uint32_data_dir), bool(args.opd_replay_jsonl)
        cpt = TPBroadcastStream(cpt, tp_group, src) if has_cpt else None
        opd = TPBroadcastStream(opd, tp_group, src) if has_opd else None
    return cpt, opd


def _check_polish_long_args(args: argparse.Namespace) -> None:
    if args.polish_long_seq_len <= 0 and args.polish_long_seq_ratio <= 0:
        return
    if not 0.0 < args.polish_long_seq_ratio <= 1.0 or args.polish_long_seq_len <= args.seq_len:
        raise SystemExit(
            "--polish-long-seq-len must exceed --seq-len and --polish-long-seq-ratio must be in (0, 1]; pass both "
            "or neither"
        )
    if not args.jsonl_data:
        raise SystemExit("--polish-long-seq-len reads the JSONL corpus: pass --jsonl-data")
    if args.sequence_parallel and args.polish_long_seq_len % args.tp_size:
        raise SystemExit(
            f"--polish-long-seq-len {args.polish_long_seq_len} must be a multiple of --tp-size {args.tp_size} "
            "under --sequence-parallel"
        )


def _main_megatron(args: argparse.Namespace, passthrough: list[str]) -> int:
    """Build the real Kimi-K3.1 with PRM-V6 mounted and train the wave. Order matters: check the kernels, load
    the checkpoint, then freeze, then convert the frozen backbone to Block-FP8, then report the kernels again."""
    if not torch.cuda.is_available():
        raise SystemExit(
            "the real Kimi-K3.1 path needs CUDA (Megatron, Transformer Engine); on a CPU host pass --synthetic-smoke"
        )
    if not args.hf_checkpoint:
        raise SystemExit("--hf-checkpoint is required (with --random-init-for-smoke it supplies the config only)")
    needs_cpt = args.fill_steps + args.polish_steps + args.stage2_benchmark_steps > 0
    if needs_cpt and not (args.jsonl_data or args.uint32_data_dir):
        raise SystemExit("CPT steps need --jsonl-data or --uint32-data-dir")
    if args.opd_steps > 0 and not args.cpt_only and not args.opd_replay_jsonl:
        raise SystemExit("OPD steps need --opd-replay-jsonl (or pass --cpt-only / --opd-steps 0)")
    _check_polish_long_args(args)
    # Unsafe production defaults (checkpoint interval, local export dir, sealed paths, sparse grads, GBS / dense
    # DP, native-accel pairing, MILES_K31_KDA_BLOCK_FP8) stop every rank here, before a weight is loaded.
    # --random-init-for-smoke and --stage2-benchmark-steps > 0 are exempt.
    check_trainer_production_launch(args)
    _apply_prm_env_guards(args)

    from megatron.core.enums import ModelType
    from megatron.training.training import get_model

    from miles.backends.megatron_utils.checkpoint import _load_hf_weights_with_mbridge
    from miles.backends.megatron_utils.initialize import init
    from miles.backends.megatron_utils.model_provider import get_model_provider_func
    from miles.backends.training_utils.parallel import get_parallel_state
    from miles.utils.arguments import parse_args
    from miles_plugins.kernels.frozen_block_fp8 import (
        check_blackwell_accel_status,
        quantize_frozen_backbone_to_block_fp8,
    )
    from miles_plugins.kernels.mxfp4_transpose_mxfp8 import set_require_native_blackwell_accel

    world_size = int(os.environ["WORLD_SIZE"])
    dense_dp, expert_dp, grad_accum = _parallel_layout(args, world_size)
    sys.argv = [sys.argv[0], *_megatron_argv(args, dense_dp, grad_accum, passthrough)]
    megatron_args = parse_args(add_custom_arguments=_add_prm_plugin_args, entry="train")
    init(megatron_args)
    # The kernels' own startup self-tests, on this rank's device, before the model is built and loaded: under
    # --require-native-blackwell-accel a broken kernel stops the run here, not at the first step.
    check_blackwell_accel_status(require_native=args.require_native_blackwell_accel)

    runtime = _sharding_runtime(args, world_size, expert_dp)
    _PRM_SPEC_RUNTIME.update(base_spec=megatron_args.backend.spec, config_fields=runtime["config_fields"])
    with megatron_args.backend.mutable():
        megatron_args.backend.spec = [THIS_MODULE, "get_prm_k31_spec"]
        # no Megatron DDP: its gradient buffers are fixed at wrap time and would miss pre_attn unfrozen in Polish
        (model,) = get_model(
            get_model_provider_func(megatron_args, role="actor"), ModelType.encoder_or_decoder, wrap_with_ddp=False
        )
    if args.hidden_size is not None and args.hidden_size != model.config.hidden_size:
        raise SystemExit(f"--hidden-size {args.hidden_size} != the built model's {model.config.hidden_size}")
    if not args.random_init_for_smoke:
        with _hide_prm_modules_from_hf_load(model):
            _load_hf_weights_with_mbridge([model], megatron_args, args.hf_checkpoint)

    device = next(model.parameters()).device
    config = _config_from_args(
        args,
        hidden_size=model.config.hidden_size,
        mounted_layers=list(model.config.prm_mount_layers),
        grad_accum_steps=grad_accum,
        opd_grad_accum_steps=grad_accum,
        # a long-sequence Polish step keeps about the token count of a normal one
        polish_long_grad_accum_steps=max(1, grad_accum * args.seq_len // max(args.polish_long_seq_len, 1)),
        checkpoint_shard_bytes=None,
        checkpoint_safety_margin_bytes=10 << 30,
        local_shard_count=int(os.environ.get("LOCAL_WORLD_SIZE", "1")),
        validate_fs=True,
        pkm_grid_size=model.config.prm_pkm_grid_size,
        pkm_heads=model.config.prm_pkm_heads,
        # Waves 2-4 start from Wave 1's sealed, non-zero EMA: PRM is not a zero perturbation there
        check_step0_identity=args.wave_id == 1 and not args.resume,
        # each TP rank feeds its own sequence shard to a replicated table only when the table is not striped
        ema_reduce_over_tp=args.sequence_parallel and runtime["layout"].stripe_width == 1,
    )
    apply_prm_stage_freeze(
        model,
        stage="fill" if config.wave_id == 1 else "wave2_4_cpt",
        mount_layers=config.mounted_layers,
        active_banks=config.wave_banks,
    )
    if args.block_fp8_backbone or os.environ.get("MILES_PRM_BLOCK_FP8_BACKBONE") == "1":
        quantize_frozen_backbone_to_block_fp8(model)
    set_require_native_blackwell_accel(args.require_native_blackwell_accel)
    accel_status = check_blackwell_accel_status(device, require_native=args.require_native_blackwell_accel)
    if not args.no_moe_recompute:
        logger.info("MoE activation recompute follows the Megatron --recompute-* passthrough flags.")

    coords = runtime["layout"].coords(dist.get_rank())
    parallel_state = get_parallel_state()
    adapter = PRMTokenModelAdapter(
        model,
        stage1_router=_build_stage1_router(args, model.config, device),
        forward_fn=megatron_forward_logits,
        vocab_parallel=args.tp_size > 1,
        sequence_pad_multiple=args.tp_size if args.sequence_parallel else 1,
        chunk_reroute_tokens=args.prm_chunk_reroute_tokens,
    )
    trainer = PRMCPTTrainer(
        model=None,
        adapter=adapter,
        config=config,
        tp_group=parallel_state.tp.group,
        dp_group=parallel_state.intra_dp.group,
        edp_group=parallel_state.edp.group,
        device=device,
        topology=ShardTopology(
            world_size=world_size,
            dp_rank=coords.dp_rank,
            dp_world_size=expert_dp,
            ep_rank=coords.ep_rank,
            ep_size=args.ep_size,
        ),
        accel_status=accel_status,
    )
    trainer.sync_dense_prm_state_at_startup()
    cpt_data, opd_data = _build_data_streams(args, config, args.tp_size)
    gpus_per_node = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    cluster = {
        "num_nodes": world_size // gpus_per_node,
        "gpus_per_node": gpus_per_node,
        "gpu_type": accel_status["device_name"],
    }
    exit_code = _run_trainer(
        trainer,
        args,
        cpt_data,
        opd_data,
        cluster=cluster,
        polish_long_data=_build_polish_long_stream(args, args.tp_size),
    )
    dist.barrier()
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """torchrun entry point. Without ``--synthetic-smoke`` this builds the real Megatron Kimi-K3.1.

    Returns the process exit code: 0, ``EXIT_OPD_GATE_FAILED`` when the wave's OPD did not pass (the wave is
    checkpointed in phase ``opd_failed``, not sealed, not completed) or ``EXIT_LONG_CONTEXT_GATE_FAILED`` when
    the long-context gate blocked the Wave 1 seal. Every rank returns the same code.
    """
    args, passthrough = build_arg_parser().parse_known_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    if args.synthetic_smoke:
        return _main_synthetic(args, passthrough)
    return _main_megatron(args, passthrough)


if __name__ == "__main__":
    # Run the importable module, not ``__main__``: ``get_prm_k31_spec`` is resolved by module path and must see
    # the same ``_PRM_SPEC_RUNTIME``.
    from miles.backends.megatron_utils.prm_cpt_trainer import main as _canonical_main

    sys.exit(_canonical_main())
