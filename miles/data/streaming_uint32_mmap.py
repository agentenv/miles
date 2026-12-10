# miles/data/streaming_uint32_mmap.py
"""Ray-free mmap streaming dataset for uint32 token shards and rolling prefetch manager."""

import ctypes
import glob
import logging
import mmap
import os
import struct
import sys
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

import torch

logger = logging.getLogger(__name__)

MAGIC = b"PRMIDX01"
VERSION = 1


def _madvise_buffer(mm: mmap.mmap, advice: int) -> None:
    """Call madvise on mmap buffer if supported by platform."""
    try:
        if sys.platform in ("linux", "darwin"):
            libc = ctypes.CDLL(None)
            madvise_func = libc.madvise
            madvise_func.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            madvise_func.restype = ctypes.c_int
            buf_ptr = ctypes.c_void_p.from_buffer(mm)
            madvise_func(buf_ptr, len(mm), advice)
    except Exception:
        pass


class StreamingUint32MmapDataset:
    """Zero-shm streaming dataset reading uint32 tokens via mmap.

    Guarantees no truncation for vocab_size = 163,840 (> 65535) and enforces
    max_seen_doc_count = 1 via 64-bit document hash tracking.
    """

    def __init__(
        self,
        shard_dir: str,
        shard_pattern: str = "shard_*.bin",
        max_seen_doc_count: int = 1,
        memory_limit_mb: int = 256,
    ):
        self.shard_dir = os.path.abspath(shard_dir)
        self.shard_pattern = shard_pattern
        self.max_seen_doc_count = max_seen_doc_count
        self.memory_limit_mb = memory_limit_mb

        self.bin_files = sorted(glob.glob(os.path.join(self.shard_dir, self.shard_pattern)))
        self.seen_doc_hashes: Set[int] = set()

    def __len__(self) -> int:
        total_docs = 0
        for bin_file in self.bin_files:
            idx_file = bin_file[:-4] + ".idx"
            if os.path.isfile(idx_file):
                with open(idx_file, "rb") as f:
                    header = f.read(32)
                    if len(header) == 32 and header[:8] == MAGIC:
                        num_docs = struct.unpack("<Q", header[16:24])[0]
                        total_docs += num_docs
        return total_docs

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        # Constants for madvise
        MADV_SEQUENTIAL = 2
        MADV_DONTNEED = 4

        for bin_path in self.bin_files:
            idx_path = bin_path[:-4] + ".idx"
            if not os.path.isfile(idx_path):
                continue

            with open(bin_path, "rb") as bf, open(idx_path, "rb") as idx_f:
                bin_len = os.path.getsize(bin_path)
                if bin_len == 0:
                    continue

                bin_mm = mmap.mmap(bf.fileno(), 0, access=mmap.ACCESS_READ)
                _madvise_buffer(bin_mm, MADV_SEQUENTIAL)

                # Read index header (32 bytes)
                idx_header = idx_f.read(32)
                if len(idx_header) < 32:
                    bin_mm.close()
                    continue

                magic, ver, _, num_docs, total_tokens = struct.unpack("<8sIIQQ", idx_header)
                if magic != MAGIC or ver != VERSION:
                    bin_mm.close()
                    raise ValueError(f"Corrupt or invalid index magic {magic} in {idx_path}")

                # Read offsets table
                offset_table_bytes = idx_f.read(num_docs * 8)
                offsets = struct.unpack(f"<{num_docs}Q", offset_table_bytes) if num_docs > 0 else ()

                for offset in offsets:
                    idx_f.seek(offset)
                    doc_meta_bytes = idx_f.read(28)  # 8 + 8 + 4 + 4 + 4
                    if len(doc_meta_bytes) < 28:
                        break

                    doc_hash64, start_offset, total_len, sys_len, num_turns = struct.unpack(
                        "<QQIII", doc_meta_bytes
                    )

                    # Enforcement: max_seen_doc_count == 1
                    if doc_hash64 in self.seen_doc_hashes:
                        bin_mm.close()
                        raise RuntimeError(
                            f"Duplicate document hash {doc_hash64:016x} encountered in {bin_path}; "
                            f"max_seen_doc_count={self.max_seen_doc_count} violated!"
                        )
                    self.seen_doc_hashes.add(doc_hash64)

                    # Read turn spans
                    spans_bytes = idx_f.read(num_turns * 8)
                    spans = []
                    for t in range(num_turns):
                        s_start, s_end = struct.unpack_from("<II", spans_bytes, t * 8)
                        spans.append((s_start, s_end))

                    # Read uint32 tokens slice directly from mmap
                    byte_start = start_offset * 4
                    byte_end = (start_offset + total_len) * 4
                    raw_token_bytes = bin_mm[byte_start:byte_end]

                    token_ids = list(struct.unpack(f"<{total_len}I", raw_token_bytes))
                    input_ids_tensor = torch.tensor(token_ids, dtype=torch.int64)

                    # Mask: system prompt tokens are masked False, content tokens are True
                    prm_active_mask = torch.ones(total_len, dtype=torch.bool)
                    if sys_len > 0:
                        prm_active_mask[:min(sys_len, total_len)] = False

                    yield {
                        "doc_hash64": doc_hash64,
                        "input_ids": input_ids_tensor,
                        "total_len": total_len,
                        "system_prefix_len": sys_len,
                        "num_turns": num_turns,
                        "turn_spans": spans,
                        "prm_active_mask": prm_active_mask,
                    }

                # Discard page cache when finished with this shard
                _madvise_buffer(bin_mm, MADV_DONTNEED)
                bin_mm.close()


class RollingShardPrefetchManager:
    """Manages local rolling cache of dataset shards, evicting only completed steps."""

    def __init__(
        self,
        local_cache_dir: str,
        max_cache_bytes: int = 300 * 1024 * 1024 * 1024,
    ):
        self.local_cache_dir = os.path.abspath(local_cache_dir)
        self.max_cache_bytes = max_cache_bytes
        os.makedirs(self.local_cache_dir, exist_ok=True)
        self.completed_shards: Set[str] = set()

    def record_completed(self, shard_name: str) -> None:
        """Mark a shard as fully consumed by completed training steps."""
        self.completed_shards.add(shard_name)

    def evict_completed(self, target_shards: Optional[List[str]] = None) -> List[str]:
        """Evict ONLY shards that have been marked as completed.

        Never touches upcoming or active shards. Returns list of deleted shard files.
        """
        shards_to_delete = target_shards if target_shards is not None else list(self.completed_shards)
        evicted = []
        for s in shards_to_delete:
            if s not in self.completed_shards:
                logger.warning(f"Refusing to evict uncompleted shard: {s}")
                continue

            bin_file = os.path.join(self.local_cache_dir, s)
            idx_file = os.path.join(self.local_cache_dir, s[:-4] + ".idx" if s.endswith(".bin") else s + ".idx")

            if os.path.isfile(bin_file):
                os.remove(bin_file)
                evicted.append(bin_file)
            if os.path.isfile(idx_file):
                os.remove(idx_file)
                evicted.append(idx_file)

        return evicted
