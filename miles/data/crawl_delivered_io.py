# miles/data/crawl_delivered_io.py
"""Batch discovery, strict SHA-256 verification, streaming zstd reader, and sharded JSONL writer."""

from __future__ import annotations

import hashlib
import io
import json
import os
import posixpath
import subprocess
import threading
import zipfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_HASH_CHUNK_BYTES = 1024 * 1024


class BatchVerificationError(RuntimeError):
    """Raised when a delivered batch fails _SUCCESS or SHA-256 verification."""


@dataclass(frozen=True)
class BatchSpec:
    """One discovered delivered batch (either a directory or a zip archive)."""

    source_name: str
    batch_id: str
    path: Path
    is_zip: bool
    outer_sha256_path: Path | None = None


@dataclass(frozen=True)
class BatchVerificationResult:
    """Audit record returned after verifying one delivered batch."""

    source_name: str
    batch_id: str
    path: str
    is_zip: bool
    outer_sha256: str | None
    outer_sha256_verified: bool
    success_marker: str
    files_verified: int
    bytes_verified: int


@dataclass
class ShardInfo:
    """Metadata and checksum for one emitted JSONL shard."""

    rel_path: str
    source: str
    records: int = 0
    bytes_written: int = 0
    chars: int = 0
    estimated_tokens: int = 0
    estimated_tokens_cjk_aware: int = 0
    sha256: str = ""


def _normalize_rel_path(rel_path: str) -> str:
    """Normalize a batch-relative POSIX path and forbid path traversal."""
    cleaned = rel_path.strip().replace("\\", "/")
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned or cleaned.startswith("/"):
        raise BatchVerificationError(f"Unsafe absolute or empty relative path: {rel_path!r}")
    norm = posixpath.normpath(cleaned)
    if norm in (".", "..") or norm.startswith("../") or "/../" in norm:
        raise BatchVerificationError(f"Path traversal rejected: {rel_path!r}")
    return norm


def sha256_file(path: Path) -> tuple[str, int]:
    """Stream-compute ``(hex_sha256, byte_size)`` of a local file."""
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
    return hasher.hexdigest(), total


def parse_sha256sums(content: str, *, origin: str) -> list[tuple[str, str]]:
    """Parse ``SHA256SUMS.txt`` lines into ``[(expected_hex, norm_rel_path), ...]``."""
    entries: list[tuple[str, str]] = []
    for line_no, raw in enumerate(content.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise BatchVerificationError(f"Malformed SHA256SUMS entry in {origin}:{line_no}: {raw!r}")
        digest, rel = parts[0].lower(), parts[1].lstrip()
        if rel.startswith("*"):
            rel = rel[1:]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise BatchVerificationError(f"Invalid SHA-256 digest in {origin}:{line_no}: {digest!r}")
        entries.append((digest, _normalize_rel_path(rel)))
    if not entries:
        raise BatchVerificationError(f"SHA256SUMS.txt is empty in {origin}")
    return entries


def parse_outer_sha256_file(path: Path) -> str:
    """Parse a single-archive ``.zip.sha256`` file and return lowercase 64-char hex digest."""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        digest = line.split()[0].lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise BatchVerificationError(f"Invalid outer SHA-256 digest in {path}: {digest!r}")
        return digest
    raise BatchVerificationError(f"Empty outer SHA-256 file: {path}")


class BatchReader:
    """Read-only accessor for either an extracted batch directory or a ``.zip`` archive."""

    def __init__(self, spec: BatchSpec):
        self.spec = spec
        self._zf: zipfile.ZipFile | None = None
        self._zip_prefix: str = ""
        self._zip_sizes: dict[str, int] = {}

    def __enter__(self) -> BatchReader:
        if self.spec.is_zip:
            try:
                self._zf = zipfile.ZipFile(self.spec.path, "r")
            except (zipfile.BadZipFile, OSError) as e:
                raise BatchVerificationError(f"Cannot open zip archive {self.spec.path}: {e}") from e
            infos = [info for info in self._zf.infolist() if not info.is_dir()]
            names = [info.filename for info in infos]
            self._zip_sizes = {info.filename: info.file_size for info in infos}
            self._zip_prefix = self._detect_zip_prefix(names)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    @staticmethod
    def _detect_zip_prefix(names: Sequence[str]) -> str:
        if not names:
            return ""
        if "_SUCCESS" in names or "SHA256SUMS.txt" in names:
            return ""
        roots = {n.split("/", 1)[0] for n in names if "/" in n}
        if len(roots) == 1 and all("/" in n for n in names):
            return next(iter(roots)) + "/"
        return ""

    def _resolve_dir_path(self, rel_path: str) -> Path:
        norm = _normalize_rel_path(rel_path)
        root = self.spec.path.resolve()
        target = (root / norm).resolve()
        if target != root and root not in target.parents:
            raise BatchVerificationError(f"Path escapes batch root: {rel_path!r}")
        return target

    def exists(self, rel_path: str) -> bool:
        try:
            norm = _normalize_rel_path(rel_path)
        except BatchVerificationError:
            return False
        if self.spec.is_zip:
            return (self._zip_prefix + norm) in self._zip_sizes
        return self._resolve_dir_path(norm).is_file()

    def file_size(self, rel_path: str) -> int:
        norm = _normalize_rel_path(rel_path)
        if self.spec.is_zip:
            member = self._zip_prefix + norm
            if member not in self._zip_sizes:
                raise FileNotFoundError(f"Member {member} not found in {self.spec.path}")
            return self._zip_sizes[member]
        return self._resolve_dir_path(norm).stat().st_size

    def open_binary(self, rel_path: str) -> io.BufferedIOBase | zipfile.ZipExtFile:
        norm = _normalize_rel_path(rel_path)
        if self.spec.is_zip:
            assert self._zf is not None
            member = self._zip_prefix + norm
            if member not in self._zip_sizes:
                raise FileNotFoundError(f"Member {member} not found in {self.spec.path}")
            return self._zf.open(member, "r")
        return self._resolve_dir_path(norm).open("rb")

    def read_bytes(self, rel_path: str, max_bytes: int | None = None) -> tuple[bytes, bool]:
        with self.open_binary(rel_path) as fh:
            if max_bytes is None:
                return fh.read(), False
            data = fh.read(max_bytes + 1)
            if len(data) > max_bytes:
                return data[:max_bytes], True
            return data, False

    def read_text(self, rel_path: str) -> str:
        data, _ = self.read_bytes(rel_path)
        return data.decode("utf-8")

    def sha256_member(self, rel_path: str) -> tuple[str, int]:
        hasher = hashlib.sha256()
        total = 0
        with self.open_binary(rel_path) as fh:
            while True:
                chunk = fh.read(_HASH_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
                total += len(chunk)
        return hasher.hexdigest(), total

    def list_record_shards(self) -> list[str]:
        if self.spec.is_zip:
            prefix = self._zip_prefix
            rels = [
                n[len(prefix) :]
                for n in self._zip_sizes
                if n.startswith(prefix)
                and n[len(prefix) :].startswith("data/records-")
                and n.endswith((".jsonl.zst", ".jsonl"))
            ]
            return sorted(rels)
        data_dir = self.spec.path / "data"
        if not data_dir.is_dir():
            return []
        return sorted(
            f"data/{p.name}"
            for p in data_dir.iterdir()
            if p.is_file() and p.name.startswith("records-") and p.name.endswith((".jsonl.zst", ".jsonl"))
        )


def _is_batch_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return (
        (path / "_SUCCESS").exists()
        or (path / "SHA256SUMS.txt").exists()
        or ((path / "data").is_dir() and any((path / "data").glob("records-*.jsonl*")))
    )


def _sort_source_batches(specs: list[BatchSpec]) -> list[BatchSpec]:
    """Sort batches within one source: non-pilot before pilot, newer batch_id first."""
    non_pilot = sorted((s for s in specs if "pilot" not in s.batch_id.lower()), key=lambda s: s.batch_id, reverse=True)
    pilot = sorted((s for s in specs if "pilot" in s.batch_id.lower()), key=lambda s: s.batch_id, reverse=True)
    return non_pilot + pilot


def _discover_in_source_dir(source_name: str, source_dir: Path) -> list[BatchSpec]:
    """Discover zip and/or extracted batches under a source dir; prefer zip to avoid double reading."""
    by_id: dict[str, BatchSpec] = {}
    for entry in sorted(source_dir.iterdir()):
        if entry.is_file() and entry.name.endswith(".zip"):
            batch_id = entry.name[:-4]
            sha_path = entry.with_name(entry.name + ".sha256")
            by_id[batch_id] = BatchSpec(
                source_name=source_name,
                batch_id=batch_id,
                path=entry,
                is_zip=True,
                outer_sha256_path=sha_path if sha_path.is_file() else None,
            )
        elif _is_batch_dir(entry):
            batch_id = entry.name
            if batch_id not in by_id:
                by_id[batch_id] = BatchSpec(
                    source_name=source_name,
                    batch_id=batch_id,
                    path=entry,
                    is_zip=False,
                    outer_sha256_path=None,
                )
    return _sort_source_batches(list(by_id.values()))


def discover_batches(
    input_path: str | os.PathLike[str],
    *,
    sources_filter: Sequence[str] = (),
    source_name_override: str | None = None,
) -> list[BatchSpec]:
    """Discover delivered batches from a root directory, source directory, batch dir, or zip."""
    root = Path(input_path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Input path does not exist: {root}")

    allowed = {s.strip() for s in sources_filter if s.strip()}
    specs: list[BatchSpec] = []

    if root.is_file():
        if not root.name.endswith(".zip"):
            raise ValueError(f"Single-file input must be a .zip batch archive, got: {root}")
        src = source_name_override or root.parent.name
        sha_path = root.with_name(root.name + ".sha256")
        specs.append(
            BatchSpec(
                source_name=src,
                batch_id=root.name[:-4],
                path=root,
                is_zip=True,
                outer_sha256_path=sha_path if sha_path.is_file() else None,
            )
        )
    elif _is_batch_dir(root):
        src = source_name_override or root.parent.name
        specs.append(BatchSpec(source_name=src, batch_id=root.name, path=root, is_zip=False))
    else:
        direct = _discover_in_source_dir(source_name_override or root.name, root)
        if direct:
            specs.extend(direct)
        else:
            for child in sorted(root.iterdir()):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                if allowed and child.name not in allowed:
                    continue
                specs.extend(_discover_in_source_dir(child.name, child))

    if allowed:
        specs = [s for s in specs if s.source_name in allowed]
    if not specs:
        raise FileNotFoundError(f"No delivered batches found under {root} (sources_filter={sorted(allowed)})")
    return specs


def verify_batch(spec: BatchSpec, *, require_outer_sha256: bool = False) -> BatchVerificationResult:
    """Strictly verify a batch's outer ``.zip.sha256``, ``_SUCCESS``, and ``SHA256SUMS.txt``."""
    outer_sha: str | None = None
    outer_verified = False
    if spec.is_zip:
        if spec.outer_sha256_path is not None and spec.outer_sha256_path.is_file():
            expected_outer = parse_outer_sha256_file(spec.outer_sha256_path)
            actual_outer, _ = sha256_file(spec.path)
            if actual_outer != expected_outer:
                raise BatchVerificationError(
                    f"[{spec.source_name}/{spec.batch_id}] outer zip SHA-256 mismatch: "
                    f"expected={expected_outer} actual={actual_outer}"
                )
            outer_sha = actual_outer
            outer_verified = True
        elif require_outer_sha256:
            raise BatchVerificationError(
                f"[{spec.source_name}/{spec.batch_id}] required outer .zip.sha256 missing for {spec.path}"
            )

    with BatchReader(spec) as reader:
        if not reader.exists("_SUCCESS"):
            raise BatchVerificationError(f"[{spec.source_name}/{spec.batch_id}] missing _SUCCESS marker")
        success_marker = reader.read_text("_SUCCESS").strip()

        if not reader.exists("SHA256SUMS.txt"):
            raise BatchVerificationError(f"[{spec.source_name}/{spec.batch_id}] missing SHA256SUMS.txt")
        sums_content = reader.read_text("SHA256SUMS.txt")
        entries = parse_sha256sums(sums_content, origin=f"{spec.source_name}/{spec.batch_id}/SHA256SUMS.txt")

        bytes_checked = 0
        for expected_hex, rel_path in entries:
            if not reader.exists(rel_path):
                raise BatchVerificationError(
                    f"[{spec.source_name}/{spec.batch_id}] file listed in SHA256SUMS.txt is missing: {rel_path}"
                )
            actual_hex, nbytes = reader.sha256_member(rel_path)
            if actual_hex != expected_hex:
                raise BatchVerificationError(
                    f"[{spec.source_name}/{spec.batch_id}] SHA-256 mismatch for {rel_path}: "
                    f"expected={expected_hex} actual={actual_hex}"
                )
            bytes_checked += nbytes

        if not reader.list_record_shards():
            raise BatchVerificationError(
                f"[{spec.source_name}/{spec.batch_id}] no data/records-*.jsonl(.zst) shards found"
            )

    return BatchVerificationResult(
        source_name=spec.source_name,
        batch_id=spec.batch_id,
        path=str(spec.path),
        is_zip=spec.is_zip,
        outer_sha256=outer_sha,
        outer_sha256_verified=outer_verified,
        success_marker=success_marker,
        files_verified=len(entries),
        bytes_verified=bytes_checked,
    )


def iter_record_lines(reader: BatchReader, rel_path: str) -> Iterator[tuple[int, bytes]]:
    """Yield ``(1_based_line_no, raw_line_bytes_without_lf)`` from a ``.jsonl.zst`` or ``.jsonl``."""
    if rel_path.endswith(".jsonl"):
        with reader.open_binary(rel_path) as fh:
            for line_no, raw in enumerate(fh, start=1):
                stripped = raw.rstrip(b"\r\n")
                if stripped:
                    yield line_no, stripped
        return

    try:
        import zstandard  # deferred: optional runtime dependency with CLI fallback
    except ImportError:
        zstandard = None

    if zstandard is not None:
        dctx = zstandard.ZstdDecompressor()
        with reader.open_binary(rel_path) as raw_fh:
            with dctx.stream_reader(raw_fh, closefd=False) as zstream:
                buffered = io.BufferedReader(zstream, buffer_size=1024 * 1024)
                for line_no, raw in enumerate(buffered, start=1):
                    stripped = raw.rstrip(b"\r\n")
                    if stripped:
                        yield line_no, stripped
        return

    with reader.open_binary(rel_path) as raw_fh:
        proc = subprocess.Popen(
            ["zstd", "-dc"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        feed_err: list[BaseException] = []

        def _feed() -> None:
            try:
                while True:
                    chunk = raw_fh.read(_HASH_CHUNK_BYTES)
                    if not chunk:
                        break
                    proc.stdin.write(chunk)
            except BaseException as exc:  # pragma: no cover
                feed_err.append(exc)
            finally:
                proc.stdin.close()

        feeder = threading.Thread(target=_feed, daemon=True)
        feeder.start()
        for line_no, raw in enumerate(proc.stdout, start=1):
            stripped = raw.rstrip(b"\r\n")
            if stripped:
                yield line_no, stripped
        feeder.join()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace")
        rc = proc.wait()
        if feed_err:
            raise feed_err[0]
        if rc != 0:
            raise RuntimeError(f"zstd -dc failed (rc={rc}) for {rel_path}: {stderr_out.strip()}")


def dumps_jsonl_line(obj: Any) -> bytes:
    """Serialize one JSONL line safely: escape U+0085/U+2028/U+2029 so splitters never break records."""
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if "\u0085" in s:
        s = s.replace("\u0085", "\\u0085")
    if " " in s:
        s = s.replace(" ", "\\u2028")
    if " " in s:
        s = s.replace(" ", "\\u2029")
    return (s + "\n").encode("utf-8")


class ShardedJSONLWriter:
    """Writes UTF-8 JSONL records into size-bounded ``part-NNNNN.jsonl`` files."""

    def __init__(self, out_root: Path, source: str, max_shard_bytes: int):
        self.out_root = out_root
        self.source = source
        self.max_shard_bytes = max(1, int(max_shard_bytes))
        self.source_dir = out_root / source
        self.source_dir.mkdir(parents=True, exist_ok=True)
        self.shards: list[ShardInfo] = []
        self._fh: Any = None
        self._hasher: Any = None
        self._cur: ShardInfo | None = None

    def _open_next(self) -> None:
        self._close_current()
        idx = len(self.shards) + 1
        rel = f"{self.source}/part-{idx:05d}.jsonl"
        self._cur = ShardInfo(rel_path=rel, source=self.source)
        self._fh = (self.out_root / rel).open("wb")
        self._hasher = hashlib.sha256()

    def _close_current(self) -> None:
        if self._fh is not None and self._cur is not None:
            self._fh.close()
            self._cur.sha256 = self._hasher.hexdigest()
            self.shards.append(self._cur)
        self._fh = None
        self._hasher = None
        self._cur = None

    def write(self, record: dict[str, Any], *, chars: int, est_tokens: int, est_tokens_cjk: int) -> int:
        payload = dumps_jsonl_line(record)
        if self._cur is None or (
            self._cur.bytes_written > 0 and self._cur.bytes_written + len(payload) > self.max_shard_bytes
        ):
            self._open_next()
        assert self._fh is not None and self._cur is not None and self._hasher is not None
        self._fh.write(payload)
        self._hasher.update(payload)
        self._cur.records += 1
        self._cur.bytes_written += len(payload)
        self._cur.chars += chars
        self._cur.estimated_tokens += est_tokens
        self._cur.estimated_tokens_cjk_aware += est_tokens_cjk
        return len(payload)

    def close(self) -> list[ShardInfo]:
        self._close_current()
        return list(self.shards)


__all__ = [
    "BatchReader",
    "BatchSpec",
    "BatchVerificationError",
    "BatchVerificationResult",
    "ShardInfo",
    "ShardedJSONLWriter",
    "discover_batches",
    "dumps_jsonl_line",
    "iter_record_lines",
    "parse_outer_sha256_file",
    "parse_sha256sums",
    "sha256_file",
    "verify_batch",
]
