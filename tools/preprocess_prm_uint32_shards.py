#!/usr/bin/env python3
# tools/preprocess_prm_uint32_shards.py
"""Offline pre-tokenization tool for PRM-V6 training.

Encodes datasets into uint32 binary token shards (shard_XXXXXX.bin) with structured
sidecar index files (shard_XXXXXX.idx) supporting vocabulary sizes > 65,535 (such as
Kimi-K3.1 vocab_size = 163,840) without integer overflow or truncation.

Binary Format Specification:
----------------------------
1. Token Array File (shard_XXXXXX.bin):
   - Contiguous raw array of unsigned 32-bit little-endian integers (<u4).
   - Token ID range: [0, 4,294,967,295].
   - Byte offset of token i = i * 4 bytes.

2. Sidecar Index File (shard_XXXXXX.idx):
   - Header (32 bytes):
     - Magic: 8 bytes ASCII "PRMIDX01"
     - Version: uint32 (1)
     - Reserved: uint32 (0)
     - Total Docs: uint64 (<u8)
     - Total Tokens: uint64 (<u8)
   - Offset Table:
     - total_docs * uint64 (<u8): byte offset of each document record within .idx.
   - Document Records:
     - doc_hash64: uint64 (<u8)
     - start_offset: uint64 (<u8) (token index in .bin)
     - total_len: uint32 (<u4) (token count)
     - system_prefix_len: uint32 (<u4) (system prompt tokens to mask)
     - num_turns: uint32 (<u4)
     - turn_spans: num_turns * (start: uint32, end: uint32) (<u4)
"""

import argparse
import hashlib
import json
import os
import struct
import sys
from typing import Any, Dict, List, Optional, Tuple


MAGIC = b"PRMIDX01"
VERSION = 1


def compute_doc_hash64(doc_id: str) -> int:
    """Compute deterministic 64-bit unsigned hash from document ID or string."""
    digest = hashlib.md5(doc_id.encode("utf-8")).digest()
    return struct.unpack("<Q", digest[:8])[0]


class ShardWriter:
    """Writes uint32 token stream and corresponding .idx sidecar."""

    def __init__(self, output_dir: str, shard_idx: int):
        self.output_dir = output_dir
        self.shard_idx = shard_idx
        self.bin_filename = f"shard_{shard_idx:06d}.bin"
        self.idx_filename = f"shard_{shard_idx:06d}.idx"
        self.bin_path = os.path.join(output_dir, self.bin_filename)
        self.idx_path = os.path.join(output_dir, self.idx_filename)

        self.bin_file = open(self.bin_path, "wb")
        self.tokens_written = 0
        self.doc_records: List[bytes] = []

    def write_doc(
        self,
        doc_hash64: int,
        tokens: List[int],
        system_prefix_len: int = 0,
        turn_spans: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        """Append one document's uint32 tokens and register its index entry."""
        total_len = len(tokens)
        if total_len == 0:
            return

        start_offset = self.tokens_written
        # Write uint32 tokens
        bin_data = struct.pack(f"<{total_len}I", *tokens)
        self.bin_file.write(bin_data)
        self.tokens_written += total_len

        spans = turn_spans or [(system_prefix_len, total_len)]
        num_turns = len(spans)

        rec = struct.pack("<QQIII", doc_hash64, start_offset, total_len, system_prefix_len, num_turns)
        for s_start, s_end in spans:
            rec += struct.pack("<II", s_start, s_end)

        self.doc_records.append(rec)

    def close(self) -> Tuple[int, int]:
        """Close bin file and write structured .idx file. Returns (doc_count, token_count)."""
        self.bin_file.close()

        num_docs = len(self.doc_records)
        total_tokens = self.tokens_written

        # Compute offsets table
        header_len = 32
        offset_table_len = num_docs * 8
        first_doc_offset = header_len + offset_table_len

        offsets: List[int] = []
        curr_offset = first_doc_offset
        for rec in self.doc_records:
            offsets.append(curr_offset)
            curr_offset += len(rec)

        with open(self.idx_path, "wb") as f:
            # 1. Header (32 bytes)
            header = struct.pack("<8sIIQQ", MAGIC, VERSION, 0, num_docs, total_tokens)
            f.write(header)

            # 2. Offset table
            if num_docs > 0:
                table_bytes = struct.pack(f"<{num_docs}Q", *offsets)
                f.write(table_bytes)

            # 3. Document records
            for rec in self.doc_records:
                f.write(rec)

        return num_docs, total_tokens


def preprocess_jsonl(
    input_path: str,
    output_dir: str,
    shard_size_tokens: int = 1_000_000,
    tokenizer_name: Optional[str] = None,
    default_system_prefix_len: int = 0,
) -> None:
    """Preprocess JSONL file into uint32 binary shards."""
    os.makedirs(output_dir, exist_ok=True)

    tokenizer = None
    if tokenizer_name:
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
        except Exception as e:
            print(f"Warning: Could not load tokenizer '{tokenizer_name}': {e}. Using fallback tokenizer.", file=sys.stderr)

    current_shard_idx = 0
    writer = ShardWriter(output_dir, current_shard_idx)
    shard_tokens = 0
    total_docs = 0
    total_tokens = 0

    with open(input_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)

            # Document ID or hash
            doc_id = item.get("doc_id") or item.get("id") or f"doc_{line_idx}"
            doc_hash64 = item.get("doc_hash64")
            if doc_hash64 is None:
                doc_hash64 = compute_doc_hash64(str(doc_id))

            # Tokens
            if "tokens" in item:
                tokens = [int(t) for t in item["tokens"]]
            elif "input_ids" in item:
                tokens = [int(t) for t in item["input_ids"]]
            elif tokenizer is not None and "text" in item:
                tokens = tokenizer.encode(item["text"])
            elif "text" in item:
                # Fallback simple deterministic token encoding
                tokens = [ord(c) % 163840 for c in item["text"]]
            else:
                continue

            sys_len = item.get("system_prefix_len", default_system_prefix_len)
            turn_spans = item.get("turn_spans")
            if turn_spans:
                turn_spans = [(int(s[0]), int(s[1])) for s in turn_spans]

            if shard_tokens > 0 and (shard_tokens + len(tokens)) > shard_size_tokens:
                d_cnt, t_cnt = writer.close()
                total_docs += d_cnt
                total_tokens += t_cnt
                current_shard_idx += 1
                writer = ShardWriter(output_dir, current_shard_idx)
                shard_tokens = 0

            writer.write_doc(doc_hash64, tokens, sys_len, turn_spans)
            shard_tokens += len(tokens)

    if writer.tokens_written > 0:
        d_cnt, t_cnt = writer.close()
        total_docs += d_cnt
        total_tokens += t_cnt

    print(f"Successfully preprocessed {total_docs} docs ({total_tokens} tokens) into {current_shard_idx + 1} shards.")


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess PRM dataset into uint32 binary shards (.bin) and .idx sidecars."
    )
    parser.add_argument("--input-file", "-i", type=str, required=True, help="Path to input JSONL file.")
    parser.add_argument("--output-dir", "-o", type=str, required=True, help="Output directory for shards.")
    parser.add_argument("--shard-size", type=int, default=1_000_000, help="Max tokens per shard (default: 1,000,000).")
    parser.add_argument("--tokenizer", type=str, default=None, help="HuggingFace tokenizer name or directory.")
    parser.add_argument("--system-prefix-len", type=int, default=0, help="Default system prompt length in tokens.")

    args = parser.parse_args()
    preprocess_jsonl(
        input_path=args.input_file,
        output_dir=args.output_dir,
        shard_size_tokens=args.shard_size,
        tokenizer_name=args.tokenizer,
        default_system_prefix_len=args.system_prefix_len,
    )


if __name__ == "__main__":
    main()
