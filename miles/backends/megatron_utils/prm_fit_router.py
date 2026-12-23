# miles/backends/megatron_utils/prm_fit_router.py
"""Offline fit of the PRM-V6 Stage-1 Hyb1+3 router: ``python -m miles.backends.megatron_utils.prm_fit_router``.

Produces the ``router_hyb13.pt`` that ``prm_cpt_trainer.py --prm-router-path`` loads (``load_stage1_router_state``):

1. Corpus: the CPT JSONL the trainer reads, through the same ``JSONLCPTStreamDataset`` (same tokenizer, ``seq_len``,
   packing and ``strict_schema``), and the same per-document turn spans, ``[System + Tools]`` lengths and causal
   anchors (``runtime_context.packed_sample_documents``). Documents split by ``doc_hash`` into a fit set and a
   held-out set (``--holdout-fraction``, ``--seed``), deterministically and independently of corpus order.
   ``--source-weights`` keeps a deterministic fraction of each input file's documents, and a document with more
   than ``--max-turns-per-doc`` content turns contributes that many, drawn evenly from a ``(seed, doc_hash)`` key,
   on both sides of the split: one long trace cannot own the centroids.
2. Pass 1 (CPU, no model): IDF weights from the fit documents (a document read in several packed pieces counts
   once), and the content-turn counts. Fewer than ``16 x --prm-total-banks`` fit turns stops here, before any
   forward.
3. Pass 2: the frozen Kimi-K3.1 prefix (embedding + layers ``0..--prm-router-layer-idx``, read from the HF safetensors
   checkpoint, no Megatron) runs each document up to its last anchor; every turn is pooled to one ``[hidden]`` vector
   and the hidden states are dropped. Memory grows with the number of turns, not with the corpus length.
4. Truncated power SoftWhite (``--whitening-dim``, ``--softwhite-alpha``) onto the unit sphere + Sinkhorn-Knopp
   balanced clustering on the fit turns, banks ordered in four semantic waves (``Hyb13Router.fit_from_pooled_turns``).
5. Held-out routing (bit-identical to ``route_turns``): fewer than ``--min-holdout-active-banks`` active banks,
   fewer than ``--min-wave-active-banks`` in any wave, or a bank load ``max / mean`` above 2.5, rejects the router:
   no ``--output`` is written and the exit status is non-zero. Either way ``--report-out`` records the corpus,
   sample counts, turn counts, held-out metrics (with the PC-1 variance share of the fit turns and the same-source
   vs cross-source bank overlap), seed, router layer and, when accepted, the router file's SHA-256.

``--synthetic-smoke`` replaces the checkpoint with a random tiny K3.1-shaped prefix and the tokenizer with bytes, for
CPU runs without weights.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import dataclasses
import fnmatch
import hashlib
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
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
    NUM_WAVES,
    Hyb13Router,
    InsufficientRouterTurnsError,
    content_turn_windows,
)
from miles_plugins.models.kimi_k3.prm_v6.runtime_context import DEFAULT_PRM_ROUTER_LAYER_IDX, packed_sample_documents

logger = logging.getLogger(__name__)

REPORT_SCHEMA = "prm_v6.stage1_router_fit.v2"
# Held-out gate defaults (256 banks in four waves of 64); a smaller router is held to at most all of its banks.
MIN_HOLDOUT_ACTIVE_BANKS = 200
MIN_WAVE_ACTIVE_BANKS = 50
MAX_HOLDOUT_LOAD_MAX_OVER_MEAN = 2.5
# Reported, not gated: a first principal component above this share of the fit turns' variance means the pooled
# turns mostly move along one direction (a shared offset the whitening did not see, or too narrow a corpus).
MAX_HEALTHY_PC1_VARIANCE_RATIO = 0.40
DEFAULT_MAX_TURNS_PER_DOC = 8
SOURCE_PURITY_PAIRS = 20000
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
    max_turns_per_doc: int = DEFAULT_MAX_TURNS_PER_DOC  # <= 0: no cap
    source_weights: tuple[tuple[str, float], ...] = ()  # (file pattern, weight); files matching none weigh 1
    whitening_dim: int = 256
    softwhite_alpha: float = 0.5
    min_holdout_active_banks: int = MIN_HOLDOUT_ACTIVE_BANKS
    min_wave_active_banks: int = MIN_WAVE_ACTIVE_BANKS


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
    # turns left out by --max-turns-per-doc, and the content-turn count of every document over the cap (pass 2
    # draws the same turns from it)
    capped_turns: int = 0
    capped_doc_turns: dict[int, int] = dataclasses.field(default_factory=dict)
    # per input file (index into source_files): documents used, documents --source-weights left out, turns used
    source_files: tuple[str, ...] = ()
    source_documents: collections.Counter = dataclasses.field(default_factory=collections.Counter)
    source_skipped_documents: collections.Counter = dataclasses.field(default_factory=collections.Counter)
    source_turns: collections.Counter = dataclasses.field(default_factory=collections.Counter)


@dataclasses.dataclass
class PooledCorpus:
    """Pass 2: one pooled vector per content turn, and the PRM-active tokens and input file of each held-out
    turn (``holdout_sources`` indexes ``source_files``)."""

    fit_vectors: torch.Tensor
    holdout_vectors: torch.Tensor
    holdout_active_tokens: torch.Tensor
    forwarded_tokens: int
    holdout_sources: torch.Tensor
    source_files: tuple[str, ...]


@dataclasses.dataclass
class FitResult:
    router: Hyb13Router
    scan: CorpusScan
    pooled: PooledCorpus
    quality: dict[str, Any]


# --------------------------------------------------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------------------------------------------------


class SourceTrackedCPTDataset(JSONLCPTStreamDataset):
    """The trainer's dataset, which also remembers the input file every document was read from: a packed sample
    names its documents by ``doc_indices`` only. Documents are numbered in reading order, so the first document
    index of each file is all that is kept."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._source_file_idx: list[int] = []
        self._source_first_doc_idx: list[int] = []

    def _scan(self, *args: Any, **kwargs: Any):
        found = super()._scan(*args, **kwargs)
        if found is not None:
            file_idx, doc_idx = int(found[2]), int(found[4])
            if not self._source_file_idx or self._source_file_idx[-1] != file_idx:
                self._source_file_idx.append(file_idx)
                self._source_first_doc_idx.append(doc_idx)
        return found

    def source_of(self, doc_idx: int) -> int:
        """Index into ``files`` of the file document ``doc_idx`` (already read) came from."""
        return self._source_file_idx[bisect.bisect_right(self._source_first_doc_idx, doc_idx) - 1]


@dataclasses.dataclass(frozen=True)
class _Segment:
    """One document (or the piece of one a sample boundary cut) of a packed sample, positions document-relative.
    ``source`` indexes the dataset's ``files`` (0 when the dataset does not track sources)."""

    doc_hash: int
    tokens: torch.Tensor
    spans: list[tuple[int, int, int]]
    sys_len: int
    holdout: bool
    source: int = 0

    def pool_windows(self) -> list[tuple[int, int]]:
        return content_turn_windows(self.spans, self.sys_len)


def _unit_hash(key: str) -> float:
    """A keyed hash in ``[0, 1)``."""
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") / float(1 << 64)


def is_holdout_document(doc_hash: int, seed: int, holdout_fraction: float) -> bool:
    """Deterministic document split: a keyed hash of ``doc_hash``, so every piece of a document lands on the same
    side and the split does not depend on corpus order or packing."""
    return _unit_hash(f"prm-v6-router-holdout:{seed}:{doc_hash}") < holdout_fraction


def is_source_kept(doc_hash: int, seed: int, keep_probability: float) -> bool:
    """Whether ``--source-weights`` keeps this document: a keyed hash of ``doc_hash`` against its file's share."""
    return keep_probability >= 1.0 or _unit_hash(f"prm-v6-router-source:{seed}:{doc_hash}") < keep_probability


def capped_turn_ordinals(doc_hash: int, seed: int, num_turns: int, max_turns: int) -> frozenset[int]:
    """The ``max_turns`` content turns (by ordinal in the document) a document of ``num_turns > max_turns`` turns
    contributes: one per equal stretch of the document, at an offset keyed by ``(seed, doc_hash)``. Every turn is
    equally likely, and the choice depends on neither corpus order nor packing."""
    offset = _unit_hash(f"prm-v6-router-turn-cap:{seed}:{doc_hash}")
    return frozenset(min(num_turns - 1, int((i + offset) * num_turns / max_turns)) for i in range(max_turns))


def parse_source_weights(items: Sequence[str] | None) -> tuple[tuple[str, float], ...]:
    """``--source-weights``: ``pattern=weight`` items, an inline JSON object or the path of a JSON object file.
    Raises ValueError on anything else."""
    weights: dict[str, float] = {}
    for item in items or ():
        if item.lstrip().startswith("{"):
            mapping = json.loads(item)
        elif os.path.isfile(item):
            with open(item, encoding="utf-8") as f:
                mapping = json.load(f)
        else:
            pattern, separator, value = item.rpartition("=")
            if not separator or not pattern:
                raise ValueError(f"--source-weights item {item!r} is not pattern=weight, JSON or a JSON file")
            mapping = {pattern: value}
        if not isinstance(mapping, dict):
            raise ValueError(f"--source-weights {item!r} must hold a JSON object of pattern -> weight")
        for pattern, value in mapping.items():
            weight = float(value)
            if not 0.0 <= weight < float("inf"):
                raise ValueError(f"--source-weights {pattern!r}: weight {value!r} must be finite and >= 0")
            weights[str(pattern)] = weight
    return tuple(weights.items())


def source_keep_probabilities(files: Sequence[str], source_weights: Sequence[tuple[str, float]]) -> list[float]:
    """Per input file, the fraction of its documents the fit keeps: its weight over the largest weight (a file
    matching no pattern weighs 1; a pattern is a path, a base name or a glob of either; the last match wins).
    Documents are only ever left out, never repeated, so the heaviest source is read in full."""
    weights = [1.0] * len(files)
    unmatched = {pattern for pattern, _ in source_weights}
    for index, path in enumerate(files):
        names = (path, os.path.basename(path))
        for pattern, weight in source_weights:
            if any(name == pattern or fnmatch.fnmatchcase(name, pattern) for name in names):
                weights[index] = weight
                unmatched.discard(pattern)
    if unmatched:
        raise ValueError(f"--source-weights patterns match no input file: {sorted(unmatched)}")
    heaviest = max(weights, default=0.0)
    if source_weights and heaviest <= 0.0:
        raise ValueError("--source-weights leaves no input file with a positive weight")
    return [weight / heaviest for weight in weights] if source_weights else weights


def _keep_probabilities(dataset: JSONLCPTStreamDataset, settings: FitSettings) -> list[float]:
    if settings.source_weights and not isinstance(dataset, SourceTrackedCPTDataset):
        raise ValueError("--source-weights needs a SourceTrackedCPTDataset: this dataset does not name its sources")
    return source_keep_probabilities(dataset.files, settings.source_weights)


class _DocTurnCursor:
    """Content-turn ordinals inside a document. The pieces of a document a sample boundary cut are read one right
    after the other, so only the document being read is remembered."""

    def __init__(self) -> None:
        self._doc_hash: int | None = None
        self._next_ordinal = 0

    def advance(self, doc_hash: int, num_turns: int) -> tuple[bool, int]:
        """``(this piece opens a new document, ordinal of its first content turn)``."""
        new_document = doc_hash != self._doc_hash
        if new_document:
            self._doc_hash, self._next_ordinal = doc_hash, 0
        first_ordinal = self._next_ordinal
        self._next_ordinal += num_turns
        return new_document, first_ordinal


def _turns_under_cap(first_ordinal: int, num_turns: int, max_turns_per_doc: int) -> int:
    """How many of a piece's turns still fit under the document cap: over a whole document these sum to
    ``min(cap, turns)``, the number :func:`capped_turn_ordinals` selects."""
    if max_turns_per_doc <= 0:
        return num_turns
    return max(0, min(max_turns_per_doc, first_ordinal + num_turns) - min(max_turns_per_doc, first_ordinal))


def _select_capped_turns(
    segment: _Segment, first_ordinal: int, doc_turns: int | None, settings: FitSettings
) -> _Segment:
    """The segment with only the content turns its document contributes (all of them when ``doc_turns`` is None:
    the document is within the cap)."""
    if doc_turns is None:
        return segment
    selected = capped_turn_ordinals(segment.doc_hash, settings.seed, doc_turns, settings.max_turns_per_doc)
    kept, ordinal = [], first_ordinal
    for span in segment.spans:
        if not content_turn_windows([span], segment.sys_len):
            continue
        if ordinal in selected:
            kept.append(span)
        ordinal += 1
    return dataclasses.replace(segment, spans=kept)


def _sample_segments(
    sample: PackedCPTSample, settings: FitSettings, dataset: JSONLCPTStreamDataset | None = None
) -> Iterator[_Segment]:
    offsets, spans, sys_lens = packed_sample_documents(sample)
    tracked = isinstance(dataset, SourceTrackedCPTDataset)
    for doc_idx, doc_hash in enumerate(sample.doc_hashes):  # the tail padding has no doc hash and no turn
        start, end = offsets[doc_idx], offsets[doc_idx + 1]
        yield _Segment(
            doc_hash=int(doc_hash),
            tokens=sample.input_ids[start:end],
            spans=spans[doc_idx],
            sys_len=sys_lens[doc_idx],
            holdout=is_holdout_document(int(doc_hash), settings.seed, settings.holdout_fraction),
            source=dataset.source_of(int(sample.doc_indices[doc_idx])) if tracked else 0,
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


def _merge_document_pieces(pieces: Iterable[tuple[int, torch.Tensor]]) -> Iterator[torch.Tensor]:
    """One token-set tensor per document from its consecutive ``(doc_hash, tokens)`` pieces: the IDF document
    frequency then counts a document once, however many packed pieces it was read in."""
    current: int | None = None
    merged: torch.Tensor | None = None
    for doc_hash, tokens in pieces:
        unique = torch.unique(tokens)
        if doc_hash == current and merged is not None:
            merged = torch.unique(torch.cat([merged, unique]))
            continue
        if merged is not None:
            yield merged
        current, merged = doc_hash, unique
    if merged is not None:
        yield merged


def scan_corpus(
    make_dataset: Callable[[], JSONLCPTStreamDataset], settings: FitSettings, router: Hyb13Router, vocab_size: int
) -> CorpusScan:
    """Pass 1: fit the router's IDF weights on the fit documents and count the content turns on both sides, after
    ``--source-weights`` and ``--max-turns-per-doc``. Stops after ``--max-samples`` samples or once ``--max-turns``
    turns are reached (at a sample boundary)."""
    scan = CorpusScan()
    dataset = make_dataset()
    keep_probabilities = _keep_probabilities(dataset, settings)
    scan.source_files = tuple(dataset.files)
    cursor = _DocTurnCursor()

    def reached(count: int) -> bool:
        if settings.max_samples is not None and count >= settings.max_samples:
            return True
        return settings.max_turns is not None and scan.fit_turns + scan.holdout_turns >= settings.max_turns

    def count_segment(segment: _Segment) -> bool:
        """Account for one segment; False when --source-weights leaves its document out."""
        turns = len(segment.pool_windows())
        new_document, first_ordinal = cursor.advance(segment.doc_hash, turns)
        if not is_source_kept(segment.doc_hash, settings.seed, keep_probabilities[segment.source]):
            scan.source_skipped_documents[segment.source] += int(new_document)
            return False
        used = _turns_under_cap(first_ordinal, turns, settings.max_turns_per_doc)
        if used < turns or segment.doc_hash in scan.capped_doc_turns:
            scan.capped_doc_turns[segment.doc_hash] = first_ordinal + turns
        scan.capped_turns += turns - used
        scan.source_documents[segment.source] += int(new_document)
        scan.source_turns[segment.source] += used
        if segment.holdout:
            scan.holdout_segments += 1
            scan.holdout_turns += used
            scan.holdout_doc_hashes.add(segment.doc_hash)
        else:
            scan.fit_segments += 1
            scan.fit_turns += used
            scan.fit_doc_hashes.add(segment.doc_hash)
        return True

    def fit_pieces() -> Iterator[tuple[int, torch.Tensor]]:
        for sample in _iter_samples(dataset, reached):
            scan.num_samples += 1
            scan.real_tokens += int(sample.num_real_tokens)
            for segment in _sample_segments(sample, settings, dataset):
                if count_segment(segment) and not segment.holdout:
                    yield segment.doc_hash, segment.tokens

    scan.idf_documents = router.fit_idf(_merge_document_pieces(fit_pieces()), vocab_size)
    return scan


def pool_corpus(
    make_dataset: Callable[[], JSONLCPTStreamDataset],
    settings: FitSettings,
    num_samples: int,
    prefix: KimiK31FrozenPrefix,
    router: Hyb13Router,
    capped_doc_turns: dict[int, int] | None = None,
) -> PooledCorpus:
    """Pass 2: run the frozen prefix over the same ``num_samples`` samples and pool the content turns pass 1
    counted (``capped_doc_turns``: its ``CorpusScan.capped_doc_turns``). Documents are batched up to
    ``--forward-batch-tokens`` tokens (isolated by ``cu_seqlens``) and each is cut after its last anchor: the
    router layer's output there depends on no later token."""
    capped_doc_turns = capped_doc_turns or {}
    dataset = make_dataset()
    keep_probabilities = _keep_probabilities(dataset, settings)
    cursor = _DocTurnCursor()
    fit, holdout, holdout_active, holdout_sources = [], [], [], []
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
                holdout_sources.append(torch.full((pooled.vectors.shape[0],), segment.source, dtype=torch.int64))
            else:
                fit.append(pooled.vectors.cpu())
        batch.clear()
        del hidden  # the [tokens, hidden] states are not kept past their pooled vectors

    batch_tokens = 0
    for sample in _iter_samples(dataset, lambda count: count >= num_samples):
        for segment in _sample_segments(sample, settings, dataset):
            _, first_ordinal = cursor.advance(segment.doc_hash, len(segment.pool_windows()))
            if not is_source_kept(segment.doc_hash, settings.seed, keep_probabilities[segment.source]):
                continue
            segment = _select_capped_turns(segment, first_ordinal, capped_doc_turns.get(segment.doc_hash), settings)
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
    empty_ids = torch.zeros(0, dtype=torch.int64)
    return PooledCorpus(
        fit_vectors=torch.cat(fit) if fit else torch.zeros(0, hidden_size),
        holdout_vectors=torch.cat(holdout) if holdout else torch.zeros(0, hidden_size),
        holdout_active_tokens=torch.cat(holdout_active) if holdout_active else empty_ids,
        forwarded_tokens=forwarded,
        holdout_sources=torch.cat(holdout_sources) if holdout_sources else empty_ids,
        source_files=tuple(dataset.files),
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


def wave_bank_ranges(total_banks: int) -> list[tuple[int, int]]:
    """``[start, end)`` of each wave: the ``NUM_WAVES`` equal runs the router orders its banks in, or one run of
    all banks when ``total_banks`` does not divide into them (the router then does not reorder either)."""
    if total_banks < NUM_WAVES or total_banks % NUM_WAVES:
        return [(0, total_banks)]
    size = total_banks // NUM_WAVES
    return [(start, start + size) for start in range(0, total_banks, size)]


def source_purity(
    bank_ids: torch.Tensor, sources: torch.Tensor, source_files: Sequence[str], total_banks: int, seed: int
) -> dict[str, Any] | None:
    """Do turns of one input file share banks more than turns of different files? Mean Jaccard overlap of the
    ``top_m`` bank sets over up to ``SOURCE_PURITY_PAIRS`` random same-source turn pairs and as many cross-source
    pairs (drawn from ``seed``), and their ratio. A router that hashes at random scores the two alike (ratio near
    1). None with fewer than two sources among the turns."""
    num_turns = bank_ids.shape[0]
    if num_turns < 2 or torch.unique(sources).numel() < 2:
        return None
    generator = torch.Generator().manual_seed(seed)
    left = torch.randint(num_turns, (8 * SOURCE_PURITY_PAIRS,), generator=generator)
    right = torch.randint(num_turns, (8 * SOURCE_PURITY_PAIRS,), generator=generator)
    same_source = sources[left] == sources[right]
    member = torch.zeros(num_turns, total_banks, dtype=torch.bool).scatter_(1, bank_ids, True)

    def mean_jaccard(pairs: torch.Tensor) -> tuple[float | None, int]:
        a, b = left[pairs][:SOURCE_PURITY_PAIRS], right[pairs][:SOURCE_PURITY_PAIRS]
        if a.numel() == 0:
            return None, 0
        intersection = (member[a] & member[b]).sum(dim=1).to(torch.float64)
        union = (member[a] | member[b]).sum(dim=1).to(torch.float64)
        return float((intersection / union).mean()), int(a.numel())

    same, same_pairs = mean_jaccard(same_source & (left != right))
    cross, cross_pairs = mean_jaccard(~same_source)
    return {
        "sources": [source_files[i] if i < len(source_files) else str(i) for i in torch.unique(sources).tolist()],
        "same_source_pairs": same_pairs,
        "cross_source_pairs": cross_pairs,
        "same_source_jaccard": same,
        "cross_source_jaccard": cross,
        "purity_ratio": same / cross if same is not None and cross else None,  # None: no pair, or zero overlap
    }


def holdout_quality(
    router: Hyb13Router,
    vectors: torch.Tensor,
    active_tokens: torch.Tensor,
    *,
    min_active_banks: int = MIN_HOLDOUT_ACTIVE_BANKS,
    min_wave_active_banks: int = MIN_WAVE_ACTIVE_BANKS,
    sources: torch.Tensor | None = None,
    source_files: Sequence[str] = (),
    seed: int = 42,
) -> dict[str, Any]:
    """Route the held-out turns and judge the bank load. The gate reads the per-turn load (every turn adds one to
    each of its ``top_m`` banks, the unit Sinkhorn balances): enough active banks overall and in every wave, and no
    bank far above the mean. Both floors are capped by the number of banks they count over. The PRM-active-token
    load the trainer's Stage 2 metric counts is reported alongside, as are the per-wave sums, the PC-1 variance
    share of the fit turns (``router.fit_stats``) and, with ``sources`` (the input file of each turn), the
    :func:`source_purity` of the routing."""
    total_banks = router.total_banks
    waves = wave_bank_ranges(total_banks)
    min_active_banks = min(min_active_banks, total_banks)
    pc1_variance_ratio = router.fit_stats.get("pc1_variance_ratio")
    report: dict[str, Any] = {
        "holdout_turns": int(vectors.shape[0]),
        "thresholds": {
            "min_active_banks": min_active_banks,
            "min_wave_active_banks": [min(min_wave_active_banks, end - start) for start, end in waves],
            "max_load_max_over_mean": MAX_HOLDOUT_LOAD_MAX_OVER_MEAN,
            "max_healthy_pc1_variance_ratio": MAX_HEALTHY_PC1_VARIANCE_RATIO,
        },
        "pc1_variance_ratio": pc1_variance_ratio,
        "pc1_healthy": None if pc1_variance_ratio is None else pc1_variance_ratio < MAX_HEALTHY_PC1_VARIANCE_RATIO,
        "retained_variance_ratio": router.fit_stats.get("retained_variance_ratio"),
        "source_purity": None,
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
    wave_reports = [
        {
            "banks": [start, end],
            "turn_load": float(turn_load[start:end].sum()),
            "token_load": float(token_load[start:end].sum()),
            "active_banks": int((turn_load[start:end] > 0).sum()),
        }
        for start, end in waves
    ]
    failures = []
    if turn_summary["active_banks"] < min_active_banks:
        failures.append(f"active banks {turn_summary['active_banks']} < {min_active_banks}")
    for wave_idx, (wave, floor) in enumerate(
        zip(wave_reports, report["thresholds"]["min_wave_active_banks"], strict=True)
    ):
        if wave["active_banks"] < floor:
            start, end = wave["banks"]
            failures.append(
                f"wave {wave_idx} (banks {start}..{end - 1}) active banks {wave['active_banks']} < {floor}"
            )
    if turn_summary["max_over_mean"] > MAX_HOLDOUT_LOAD_MAX_OVER_MEAN:
        failures.append(f"load max/mean {turn_summary['max_over_mean']:.4f} > {MAX_HOLDOUT_LOAD_MAX_OVER_MEAN}")
    if sources is not None:
        report["source_purity"] = source_purity(bank_ids, sources, source_files, total_banks, seed)
    report.update(
        active_banks=turn_summary["active_banks"],
        load_max_over_mean=turn_summary["max_over_mean"],
        turn_load=turn_summary,
        token_load=token_summary,
        waves=wave_reports,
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
        whitening_dim=settings.whitening_dim,
        softwhite_alpha=settings.softwhite_alpha,
    ).to(device)
    scan = scan_corpus(make_dataset, settings, router, config.vocab_size)
    required = MIN_TURNS_PER_BANK * settings.total_banks
    logger.info("Pass 1: %d samples, %d fit / %d held-out turns", scan.num_samples, scan.fit_turns, scan.holdout_turns)
    if scan.fit_turns < required:
        raise InsufficientRouterTurnsError(
            f"the fit set holds {scan.fit_turns} content turns; {MIN_TURNS_PER_BANK} x {settings.total_banks} = "
            f"{required} are required (add corpus, lower --holdout-fraction, or raise --max-turns-per-doc: "
            f"it left out {scan.capped_turns} turns)"
        )
    pooled = pool_corpus(
        make_dataset, settings, scan.num_samples, prefix, router, capped_doc_turns=scan.capped_doc_turns
    )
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
    quality = holdout_quality(
        router,
        pooled.holdout_vectors,
        pooled.holdout_active_tokens,
        min_active_banks=settings.min_holdout_active_banks,
        min_wave_active_banks=settings.min_wave_active_banks,
        sources=pooled.holdout_sources,
        source_files=pooled.source_files,
        seed=settings.seed,
    )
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
    add(
        "--max-turns-per-doc",
        type=int,
        default=DEFAULT_MAX_TURNS_PER_DOC,
        help="Content turns one document contributes at most, drawn evenly by (seed, doc_hash); <= 0: no cap.",
    )
    add(
        "--source-weights",
        nargs="+",
        default=None,
        metavar="FILE=WEIGHT",
        help="Relative share of each input file's documents to keep: pattern=weight items (path, base name or "
        "glob), a JSON object or a JSON file. Unlisted files weigh 1; the heaviest is read in full.",
    )
    add("--whitening-dim", type=int, default=256, help="Principal directions the SoftWhite projection keeps.")
    add("--softwhite-alpha", type=float, default=0.5, help="SoftWhite power: 0 keeps the scale, 1 whitens fully.")
    add(
        "--min-holdout-active-banks",
        type=int,
        default=MIN_HOLDOUT_ACTIVE_BANKS,
        help="Held-out gate: active banks required (at most --prm-total-banks).",
    )
    add(
        "--min-wave-active-banks",
        type=int,
        default=MIN_WAVE_ACTIVE_BANKS,
        help="Held-out gate: active banks required in every wave (at most the banks of a wave).",
    )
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
    if not 0 < args.prm_top_m <= args.prm_total_banks:
        raise SystemExit(f"--prm-top-m must be in [1, {args.prm_total_banks}], got {args.prm_top_m}")
    if args.whitening_dim < 1:
        raise SystemExit(f"--whitening-dim must be positive, got {args.whitening_dim}")
    if not 0.0 <= args.softwhite_alpha <= 1.0:
        raise SystemExit(f"--softwhite-alpha must be in [0, 1], got {args.softwhite_alpha}")
    if args.min_holdout_active_banks < 0 or args.min_wave_active_banks < 0:
        raise SystemExit("--min-holdout-active-banks and --min-wave-active-banks must not be negative")
    try:
        source_weights = parse_source_weights(args.source_weights)
    except ValueError as error:
        raise SystemExit(str(error)) from error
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
        max_turns_per_doc=args.max_turns_per_doc,
        source_weights=source_weights,
        whitening_dim=args.whitening_dim,
        softwhite_alpha=args.softwhite_alpha,
        min_holdout_active_banks=args.min_holdout_active_banks,
        min_wave_active_banks=args.min_wave_active_banks,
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
        "capped_documents": len(scan.capped_doc_turns),
        "capped_turns": scan.capped_turns,
        "sources": [
            {
                "path": path,
                "documents": scan.source_documents[index],
                "skipped_documents": scan.source_skipped_documents[index],
                "turns": scan.source_turns[index],
            }
            for index, path in enumerate(scan.source_files)
        ],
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

    def make_dataset() -> SourceTrackedCPTDataset:
        # the trainer's own construction (_build_data_streams), single reader, with each document's input file
        return SourceTrackedCPTDataset(
            list(settings.jsonl_data),
            tokenizer=tokenizer,
            seq_len=settings.seq_len,
            vocab_size=vocab_size,
            strict_schema=True,
            **eos,
        )

    files = make_dataset().files
    try:
        source_keep_probabilities(files, settings.source_weights)  # a pattern matching no file stops here
    except ValueError as error:
        raise SystemExit(str(error)) from error
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "settings": dataclasses.asdict(settings),
        "min_fit_turns": MIN_TURNS_PER_BANK * settings.total_banks,
        "model": model_info,
        "corpus": {"sources": list(settings.jsonl_data), "files": _corpus_info(files)},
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
