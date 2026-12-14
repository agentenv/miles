# miles/backends/megatron_utils/prm_fit_router.py
"""Offline fit of the PRM-V6 Stage-1 Hyb1+3 router: ``python -m miles.backends.megatron_utils.prm_fit_router``.

Produces the ``router_hyb13.pt`` that ``prm_cpt_trainer.py --prm-router-path`` loads (``load_stage1_router_state``):

1. Corpus: the CPT JSONL the trainer reads, through the same ``JSONLCPTStreamDataset`` (same tokenizer, ``seq_len``,
   packing and ``strict_schema``), and the same per-document turn spans, ``[System + Tools]`` lengths and causal
   anchors (``runtime_context.packed_sample_documents``). Documents split by ``doc_hash`` into a fit set and a
   held-out set (``--holdout-fraction``, ``--seed``), deterministically and independently of corpus order.
2. Pass 1 (CPU, no model): IDF weights from the fit documents, and the content-turn counts. Fewer than
   ``16 x --prm-total-banks`` fit turns stops here, before any forward.
3. Pass 2: the frozen Kimi-K3.1 prefix (embedding + layers ``0..--prm-router-layer-idx``, read from the HF safetensors
   checkpoint, no Megatron) runs each document up to its last anchor; every turn is pooled to one ``[hidden]`` vector
   and the hidden states are dropped. Memory grows with the number of turns, not with the corpus length.
4. SoftWhite + Sinkhorn-Knopp balanced clustering on the fit turns (``Hyb13Router.fit_from_pooled_turns``).
5. Held-out routing (bit-identical to ``route_turns``): fewer than 64 active banks, or a bank load ``max / mean``
   above 2.5, rejects the router: no ``--output`` is written and the exit status is non-zero. Either way
   ``--report-out`` records the corpus, sample counts, turn counts, held-out metrics, seed, router layer and, when
   accepted, the router file's SHA-256.

``--synthetic-smoke`` replaces the checkpoint with a random tiny K3.1-shaped prefix and the tokenizer with bytes, for
CPU runs without weights.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Iterator
from typing import Any

import torch

from miles.data.jsonl_cpt_stream import JSONLCPTStreamDataset, PackedCPTSample
from miles.platforms import current_platform
from miles_plugins.models.kimi_k3.prm_v6.frozen_prefix import (
    KDA_BACKENDS,
    DictTensorSource,
    KimiK31FrozenPrefix,
    KimiK31PrefixConfig,
    load_kimi_k31_prefix,
    resolve_kda_backend,
    synthetic_hf_config,
    synthetic_hf_tensors,
)
from miles_plugins.models.kimi_k3.prm_v6.router_hyb13 import (
    MIN_TURNS_PER_BANK,
    Hyb13Router,
    InsufficientRouterTurnsError,
    content_turn_windows,
)
from miles_plugins.models.kimi_k3.prm_v6.runtime_context import DEFAULT_PRM_ROUTER_LAYER_IDX, packed_sample_documents

logger = logging.getLogger(__name__)

REPORT_SCHEMA = "prm_v6.stage1_router_fit.v1"
MIN_HOLDOUT_ACTIVE_BANKS = 64
MAX_HOLDOUT_LOAD_MAX_OVER_MEAN = 2.5
BANKS_PER_WAVE = 64
EXIT_OK = 0
EXIT_INSUFFICIENT_TURNS = 3
EXIT_QUALITY_REJECTED = 4
SYNTHETIC_VOCAB = 512
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


@dataclasses.dataclass(frozen=True)
class FitSettings:
    """What the fit reads and how; every field lands in the report."""

    jsonl_data: tuple[str, ...]
    seq_len: int
    router_layer_idx: int
    total_banks: int
    top_m: int
    turn_window: int
    seed: int
    holdout_fraction: float
    max_samples: int | None
    max_turns: int | None
    num_iters: int
    sinkhorn_iters: int
    tau: float
    forward_batch_tokens: int


@dataclasses.dataclass
class CorpusScan:
    """Pass 1: how many packed samples the fit uses and what they hold."""

    num_samples: int = 0
    fit_segments: int = 0
    holdout_segments: int = 0
    fit_turns: int = 0
    holdout_turns: int = 0
    fit_doc_hashes: set[int] = dataclasses.field(default_factory=set)
    holdout_doc_hashes: set[int] = dataclasses.field(default_factory=set)
    real_tokens: int = 0
    idf_documents: int = 0


@dataclasses.dataclass
class PooledCorpus:
    """Pass 2: one pooled vector per content turn, and the PRM-active tokens of each held-out turn."""

    fit_vectors: torch.Tensor
    holdout_vectors: torch.Tensor
    holdout_active_tokens: torch.Tensor
    forwarded_tokens: int


@dataclasses.dataclass
class FitResult:
    router: Hyb13Router
    scan: CorpusScan
    pooled: PooledCorpus
    quality: dict[str, Any]


# --------------------------------------------------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Segment:
    """One document (or the piece of one a sample boundary cut) of a packed sample, positions document-relative."""

    doc_hash: int
    tokens: torch.Tensor
    spans: list[tuple[int, int, int]]
    sys_len: int
    holdout: bool

    def pool_windows(self) -> list[tuple[int, int]]:
        return content_turn_windows(self.spans, self.sys_len)


def is_holdout_document(doc_hash: int, seed: int, holdout_fraction: float) -> bool:
    """Deterministic document split: a keyed hash of ``doc_hash``, so every piece of a document lands on the same
    side and the split does not depend on corpus order or packing."""
    digest = hashlib.sha256(f"prm-v6-router-holdout:{seed}:{doc_hash}".encode()).digest()
    return int.from_bytes(digest[:8], "little") / float(1 << 64) < holdout_fraction


def _sample_segments(sample: PackedCPTSample, settings: FitSettings) -> Iterator[_Segment]:
    offsets, spans, sys_lens = packed_sample_documents(sample)
    for doc_idx, doc_hash in enumerate(sample.doc_hashes):  # the tail padding has no doc hash and no turn
        start, end = offsets[doc_idx], offsets[doc_idx + 1]
        yield _Segment(
            doc_hash=int(doc_hash),
            tokens=sample.input_ids[start:end],
            spans=spans[doc_idx],
            sys_len=sys_lens[doc_idx],
            holdout=is_holdout_document(int(doc_hash), settings.seed, settings.holdout_fraction),
        )


def _iter_samples(dataset: JSONLCPTStreamDataset, limit: Callable[[int], bool]) -> Iterator[PackedCPTSample]:
    """The dataset's samples until ``limit(samples_so_far)`` says stop (checked before each sample is read)."""
    iterator = iter(dataset)
    count = 0
    while not limit(count):
        sample = next(iterator, None)
        if sample is None:
            return
        count += 1
        yield sample


def scan_corpus(
    make_dataset: Callable[[], JSONLCPTStreamDataset], settings: FitSettings, router: Hyb13Router, vocab_size: int
) -> CorpusScan:
    """Pass 1: fit the router's IDF weights on the fit documents and count the content turns on both sides. Stops
    after ``--max-samples`` samples or once ``--max-turns`` turns are reached (at a sample boundary)."""
    scan = CorpusScan()

    def reached(count: int) -> bool:
        if settings.max_samples is not None and count >= settings.max_samples:
            return True
        return settings.max_turns is not None and scan.fit_turns + scan.holdout_turns >= settings.max_turns

    def fit_documents() -> Iterator[torch.Tensor]:
        for sample in _iter_samples(make_dataset(), reached):
            scan.num_samples += 1
            scan.real_tokens += int(sample.num_real_tokens)
            for segment in _sample_segments(sample, settings):
                turns = len(segment.pool_windows())
                if segment.holdout:
                    scan.holdout_segments += 1
                    scan.holdout_turns += turns
                    scan.holdout_doc_hashes.add(segment.doc_hash)
                else:
                    scan.fit_segments += 1
                    scan.fit_turns += turns
                    scan.fit_doc_hashes.add(segment.doc_hash)
                    yield segment.tokens

    scan.idf_documents = router.fit_idf(fit_documents(), vocab_size)
    return scan


def pool_corpus(
    make_dataset: Callable[[], JSONLCPTStreamDataset],
    settings: FitSettings,
    num_samples: int,
    prefix: KimiK31FrozenPrefix,
    router: Hyb13Router,
) -> PooledCorpus:
    """Pass 2: run the frozen prefix over the same ``num_samples`` samples and pool every content turn. Documents are
    batched up to ``--forward-batch-tokens`` tokens (isolated by ``cu_seqlens``) and each is cut after its last
    anchor: the router layer's output there depends on no later token."""
    fit, holdout, holdout_active = [], [], []
    batch: list[tuple[_Segment, int]] = []
    forwarded = 0

    def flush() -> None:
        nonlocal forwarded
        if not batch:
            return
        tokens = torch.cat([segment.tokens[:length] for segment, length in batch])
        cu_seqlens = [0]
        for _, length in batch:
            cu_seqlens.append(cu_seqlens[-1] + length)
        hidden = prefix(tokens, cu_seqlens)
        forwarded += int(tokens.shape[0])
        for (segment, length), start in zip(batch, cu_seqlens[:-1], strict=True):
            pooled = router.pool_sequence_turns(
                hidden[start : start + length],
                segment.spans,
                token_ids=segment.tokens,
                system_prefix_len=segment.sys_len,
            )
            if segment.holdout:
                holdout.append(pooled.vectors.cpu())
                holdout_active.append(pooled.active_tokens)
            else:
                fit.append(pooled.vectors.cpu())
        batch.clear()
        del hidden  # the [tokens, hidden] states are not kept past their pooled vectors

    batch_tokens = 0
    for sample in _iter_samples(make_dataset(), lambda count: count >= num_samples):
        for segment in _sample_segments(sample, settings):
            windows = segment.pool_windows()
            if not windows:
                continue
            length = max(end for _, end in windows)
            if batch and batch_tokens + length > settings.forward_batch_tokens:
                flush()
                batch_tokens = 0
            batch.append((segment, length))
            batch_tokens += length
    flush()

    hidden_size = router.hidden_size
    return PooledCorpus(
        fit_vectors=torch.cat(fit) if fit else torch.zeros(0, hidden_size),
        holdout_vectors=torch.cat(holdout) if holdout else torch.zeros(0, hidden_size),
        holdout_active_tokens=torch.cat(holdout_active) if holdout_active else torch.zeros(0, dtype=torch.int64),
        forwarded_tokens=forwarded,
    )


# --------------------------------------------------------------------------------------------------------------------
# Held-out routing quality
# --------------------------------------------------------------------------------------------------------------------


def _load_summary(load: torch.Tensor) -> dict[str, float]:
    mean = float(load.mean())
    return {
        "active_banks": int((load > 0).sum()),
        "max": float(load.max()),
        "mean": mean,
        "min": float(load.min()),
        "p50": float(load.quantile(0.5)),
        "p90": float(load.quantile(0.9)),
        "max_over_mean": float(load.max()) / mean if mean > 0 else float("inf"),
    }


def holdout_quality(router: Hyb13Router, vectors: torch.Tensor, active_tokens: torch.Tensor) -> dict[str, Any]:
    """Route the held-out turns and judge the bank load. The gate reads the per-turn load (every turn adds one to
    each of its ``top_m`` banks, the unit Sinkhorn balances); the PRM-active-token load the trainer's Stage 2 metric
    counts is reported alongside, as are the per-wave sums."""
    total_banks = router.total_banks
    report: dict[str, Any] = {
        "holdout_turns": int(vectors.shape[0]),
        "thresholds": {
            "min_active_banks": MIN_HOLDOUT_ACTIVE_BANKS,
            "max_load_max_over_mean": MAX_HOLDOUT_LOAD_MAX_OVER_MEAN,
        },
    }
    if vectors.shape[0] == 0:
        report.update(active_banks=0, load_max_over_mean=None, passed=False, failures=["no held-out turn to judge"])
        return report
    bank_ids = router.route_pooled_turns(vectors.to(router.centroids.device)).cpu()
    flat = bank_ids.reshape(-1)
    turn_load = torch.bincount(flat, minlength=total_banks).to(torch.float64)
    token_load = torch.zeros(total_banks, dtype=torch.float64).index_add_(
        0, flat, active_tokens.repeat_interleave(router.top_m).to(torch.float64)
    )
    turn_summary, token_summary = _load_summary(turn_load), _load_summary(token_load)
    failures = []
    if turn_summary["active_banks"] < MIN_HOLDOUT_ACTIVE_BANKS:
        failures.append(f"active banks {turn_summary['active_banks']} < {MIN_HOLDOUT_ACTIVE_BANKS}")
    if turn_summary["max_over_mean"] > MAX_HOLDOUT_LOAD_MAX_OVER_MEAN:
        failures.append(f"load max/mean {turn_summary['max_over_mean']:.4f} > {MAX_HOLDOUT_LOAD_MAX_OVER_MEAN}")
    waves = [
        {
            "banks": [start, min(start + BANKS_PER_WAVE, total_banks)],
            "turn_load": float(turn_load[start : start + BANKS_PER_WAVE].sum()),
            "token_load": float(token_load[start : start + BANKS_PER_WAVE].sum()),
            "active_banks": int((turn_load[start : start + BANKS_PER_WAVE] > 0).sum()),
        }
        for start in range(0, total_banks, BANKS_PER_WAVE)
    ]
    report.update(
        active_banks=turn_summary["active_banks"],
        load_max_over_mean=turn_summary["max_over_mean"],
        turn_load=turn_summary,
        token_load=token_summary,
        waves=waves,
        bank_turn_load=[int(x) for x in turn_load.tolist()],
        passed=not failures,
        failures=failures,
    )
    return report


# --------------------------------------------------------------------------------------------------------------------
# Fit
# --------------------------------------------------------------------------------------------------------------------


def fit_stage1_router(
    settings: FitSettings,
    *,
    make_dataset: Callable[[], JSONLCPTStreamDataset],
    prefix: KimiK31FrozenPrefix,
    device: torch.device,
) -> FitResult:
    """Scan, pool, fit and judge. Raises :class:`InsufficientRouterTurnsError` right after the scan (no forward ran)
    when the fit set has fewer than ``16 x total_banks`` content turns."""
    config = prefix.config
    router = Hyb13Router(
        hidden_size=config.hidden_size,
        total_banks=settings.total_banks,
        top_m=settings.top_m,
        turn_window=settings.turn_window,
    ).to(device)
    scan = scan_corpus(make_dataset, settings, router, config.vocab_size)
    required = MIN_TURNS_PER_BANK * settings.total_banks
    logger.info("Pass 1: %d samples, %d fit / %d held-out turns", scan.num_samples, scan.fit_turns, scan.holdout_turns)
    if scan.fit_turns < required:
        raise InsufficientRouterTurnsError(
            f"the fit set holds {scan.fit_turns} content turns; {MIN_TURNS_PER_BANK} x {settings.total_banks} = "
            f"{required} are required (add corpus or lower --holdout-fraction)"
        )
    pooled = pool_corpus(make_dataset, settings, scan.num_samples, prefix, router)
    if pooled.fit_vectors.shape[0] != scan.fit_turns or pooled.holdout_vectors.shape[0] != scan.holdout_turns:
        raise RuntimeError(
            f"pass 2 pooled {pooled.fit_vectors.shape[0]} / {pooled.holdout_vectors.shape[0]} turns, pass 1 counted "
            f"{scan.fit_turns} / {scan.holdout_turns}: the corpus changed between the passes"
        )
    router.fit_from_pooled_turns(
        pooled.fit_vectors,
        num_iters=settings.num_iters,
        sinkhorn_iters=settings.sinkhorn_iters,
        tau=settings.tau,
        seed=settings.seed,
    )
    quality = holdout_quality(router, pooled.holdout_vectors, pooled.holdout_active_tokens)
    return FitResult(router=router, scan=scan, pooled=pooled, quality=quality)


# --------------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit the PRM-V6 Stage-1 Hyb1+3 router offline from CPT JSONL and the frozen K3.1 prefix.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = parser.add_argument
    add(
        "--jsonl-data",
        nargs="+",
        required=True,
        help="CPT JSONL files, directories, globs or manifests (as the trainer).",
    )
    add("--hf-checkpoint", type=str, default=None, help="Kimi-K3.1 HF safetensors checkpoint (93 / 16 / 4 layers).")
    add("--tokenizer-path", type=str, default=None, help="Tokenizer directory (default: --hf-checkpoint).")
    add("--synthetic-smoke", action="store_true", help="Random tiny K3.1-shaped prefix and a byte tokenizer (CPU).")
    add("--output", type=str, required=True, help="Where the accepted router state dict (router_hyb13.pt) goes.")
    add("--report-out", type=str, required=True, help="Fit and held-out quality report (JSON), written in every case.")
    add("--overwrite", action="store_true", help="Replace an existing --output (removed if this fit is rejected).")
    add("--seq-len", type=int, default=8192, help="Packed sequence length: the trainer's --seq-len.")
    add("--prm-router-layer-idx", type=int, default=DEFAULT_PRM_ROUTER_LAYER_IDX, help="Layer whose output is routed.")
    add("--prm-total-banks", type=int, default=256, help="Banks M (the trainer's --prm-total-banks).")
    add("--prm-top-m", type=int, default=4, help="Banks per turn (the trainer's --prm-top-m).")
    add("--prm-turn-window", type=int, default=2048, help="Pooled content tokens per turn (--prm-turn-window).")
    add("--seed", type=int, default=42, help="Held-out split key and router fit seed.")
    add("--holdout-fraction", type=float, default=0.1, help="Fraction of documents held out for the quality gate.")
    add("--max-samples", type=int, default=None, help="Stop after this many packed samples.")
    add("--max-turns", type=int, default=None, help="Stop at the first sample boundary with this many turns.")
    add("--num-iters", type=int, default=20, help="Balanced k-means iterations.")
    add("--sinkhorn-iters", type=int, default=10, help="Sinkhorn iterations per k-means step.")
    add("--tau", type=float, default=0.1, help="Assignment temperature.")
    add("--forward-batch-tokens", type=int, default=32768, help="Tokens per prefix forward.")
    add(
        "--device",
        type=str,
        default=None,
        help="Torch device (default: the platform accelerator if present, else cpu).",
    )
    add("--dtype", choices=sorted(DTYPES), default="bfloat16", help="Prefix compute dtype (training: bf16).")
    add("--kda-backend", choices=KDA_BACKENDS, default="auto", help="fla chunk_kda (CUDA) or the torch port.")
    add("--keep-experts-bf16", action="store_true", help="Dequantize the MXFP4 experts once at load (more memory).")
    return parser


def _settings_from_args(args: argparse.Namespace) -> FitSettings:
    if not 0.0 < args.holdout_fraction < 1.0:
        raise SystemExit(f"--holdout-fraction must be in (0, 1), got {args.holdout_fraction}")
    if args.prm_total_banks < MIN_HOLDOUT_ACTIVE_BANKS:
        raise SystemExit(
            f"--prm-total-banks {args.prm_total_banks} cannot reach {MIN_HOLDOUT_ACTIVE_BANKS} active banks"
        )
    if not 0 < args.prm_top_m <= args.prm_total_banks:
        raise SystemExit(f"--prm-top-m must be in [1, {args.prm_total_banks}], got {args.prm_top_m}")
    return FitSettings(
        jsonl_data=tuple(args.jsonl_data),
        seq_len=args.seq_len,
        router_layer_idx=args.prm_router_layer_idx,
        total_banks=args.prm_total_banks,
        top_m=args.prm_top_m,
        turn_window=args.prm_turn_window,
        seed=args.seed,
        holdout_fraction=args.holdout_fraction,
        max_samples=args.max_samples,
        max_turns=args.max_turns,
        num_iters=args.num_iters,
        sinkhorn_iters=args.sinkhorn_iters,
        tau=args.tau,
        forward_batch_tokens=args.forward_batch_tokens,
    )


def _default_device() -> torch.device:
    """The platform's accelerator when this process has one, else the CPU."""
    accelerator = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    if accelerator is not None and accelerator.type == current_platform.device_type:
        return current_platform.current_device()
    return torch.device("cpu")


def _byte_tokenizer(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def _build_prefix_and_tokenizer(
    args: argparse.Namespace, device: torch.device, tokenizer: Any | None
) -> tuple[KimiK31FrozenPrefix, Any, dict[str, Any]]:
    """The frozen prefix, the tokenizer, and what the report says about them."""
    dtype = DTYPES[args.dtype]
    if args.synthetic_smoke:
        hf_config = synthetic_hf_config(vocab_size=SYNTHETIC_VOCAB)
        source = DictTensorSource(synthetic_hf_tensors(hf_config, seed=args.seed))
        prefix = KimiK31FrozenPrefix(
            KimiK31PrefixConfig.from_hf_config(hf_config),
            source,
            args.prm_router_layer_idx,
            device=device,
            dtype=dtype,
            kda_backend=resolve_kda_backend(args.kda_backend, device),
        )
        model_info = {"checkpoint": "synthetic-smoke", "shards_read": []}
        tokenizer = tokenizer or _byte_tokenizer
    else:
        if not args.hf_checkpoint:
            raise SystemExit("--hf-checkpoint is required (or pass --synthetic-smoke)")
        prefix, source = load_kimi_k31_prefix(
            args.hf_checkpoint,
            args.prm_router_layer_idx,
            device=device,
            dtype=dtype,
            kda_backend=args.kda_backend,
            keep_experts_bf16=args.keep_experts_bf16,
        )
        model_info = {"checkpoint": os.path.abspath(args.hf_checkpoint), "shards_read": source.shards_read()}
        if tokenizer is None:
            from miles.utils.processing_utils import load_tokenizer  # deferred: transformers, as the trainer does

            tokenizer = load_tokenizer(args.tokenizer_path or args.hf_checkpoint, trust_remote_code=True)
    config = prefix.config
    model_info.update(
        router_layer_idx=args.prm_router_layer_idx,
        layers_run=[f"L{i}:{config.layer_kind(i)}" for i in range(args.prm_router_layer_idx + 1)],
        hidden_size=config.hidden_size,
        vocab_size=config.vocab_size,
        dtype=args.dtype,
        kda_backend=prefix.layers[0].attention.backend,
    )
    return prefix, tokenizer, model_info


def _corpus_info(files: list[str]) -> list[dict[str, Any]]:
    return [{"path": path, "bytes": os.path.getsize(path)} for path in files]


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def _save_router(router: Hyb13Router, path: str) -> str:
    """Write the state dict atomically (the file appears only complete) and return its SHA-256."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save({name: tensor.detach().cpu().clone() for name, tensor in router.state_dict().items()}, tmp)
    os.replace(tmp, path)
    return _file_sha256(path)


def _scan_report(scan: CorpusScan) -> dict[str, Any]:
    return {
        "packed_samples": scan.num_samples,
        "real_tokens": scan.real_tokens,
        "fit_documents": len(scan.fit_doc_hashes),
        "holdout_documents": len(scan.holdout_doc_hashes),
        "fit_segments": scan.fit_segments,
        "holdout_segments": scan.holdout_segments,
        "fit_turns": scan.fit_turns,
        "holdout_turns": scan.holdout_turns,
        "idf_documents": scan.idf_documents,
    }


def main(argv: list[str] | None = None, *, tokenizer: Any | None = None) -> int:
    """Run the fit; returns the exit status. ``tokenizer`` replaces the one loaded from disk (tests)."""
    args = build_arg_parser().parse_args(argv)
    settings = _settings_from_args(args)
    if os.path.exists(args.output) and not args.overwrite:
        raise SystemExit(f"{args.output} exists; pass --overwrite to replace it")
    device = torch.device(args.device) if args.device else _default_device()
    torch.manual_seed(settings.seed)
    started = time.time()
    prefix, tokenizer, model_info = _build_prefix_and_tokenizer(args, device, tokenizer)
    vocab_size = prefix.config.vocab_size
    eos = {"eos_token_id": vocab_size - 1, "pad_token_id": vocab_size - 2} if args.synthetic_smoke else {}

    def make_dataset() -> JSONLCPTStreamDataset:
        # the trainer's own construction (_build_data_streams), single reader
        return JSONLCPTStreamDataset(
            list(settings.jsonl_data),
            tokenizer=tokenizer,
            seq_len=settings.seq_len,
            vocab_size=vocab_size,
            strict_schema=True,
            **eos,
        )

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "settings": dataclasses.asdict(settings),
        "min_fit_turns": MIN_TURNS_PER_BANK * settings.total_banks,
        "model": model_info,
        "corpus": {"sources": list(settings.jsonl_data), "files": _corpus_info(make_dataset().files)},
        "router_layer_idx": settings.router_layer_idx,
        "seed": settings.seed,
    }
    try:
        result = fit_stage1_router(settings, make_dataset=make_dataset, prefix=prefix, device=device)
    except InsufficientRouterTurnsError as error:
        report.update(status="insufficient_turns", error=str(error), output=None, seconds=time.time() - started)
        _remove_stale_output(args)
        _write_json(args.report_out, report)
        logger.error("Stage-1 router fit refused: %s", error)
        return EXIT_INSUFFICIENT_TURNS

    report.update(
        corpus_scan=_scan_report(result.scan),
        forwarded_tokens=result.pooled.forwarded_tokens,
        holdout=result.quality,
        seconds=time.time() - started,
    )
    if not result.quality["passed"]:
        _remove_stale_output(args)
        report.update(status="rejected", output=None)
        _write_json(args.report_out, report)
        logger.error("Stage-1 router rejected on the held-out set: %s", "; ".join(result.quality["failures"]))
        return EXIT_QUALITY_REJECTED
    sha256 = _save_router(result.router, args.output)
    report.update(status="accepted", output={"path": os.path.abspath(args.output), "sha256": sha256})
    _write_json(args.report_out, report)
    logger.info(
        "Stage-1 router accepted: %d active banks, load max/mean %.3f -> %s (sha256 %s)",
        result.quality["active_banks"],
        result.quality["load_max_over_mean"],
        args.output,
        sha256,
    )
    return EXIT_OK


def _remove_stale_output(args: argparse.Namespace) -> None:
    """A rejected fit leaves no router at ``--output`` (an older one there would not match this report)."""
    if args.overwrite and os.path.exists(args.output):
        os.remove(args.output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    sys.exit(main())
