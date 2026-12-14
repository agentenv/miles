# miles_plugins/optim/nvme_dual_slot_ckpt.py
"""Dual-slot NVMe checkpointer with atomic pointer flips and page cache eviction.

Supports one independent snapshot per sparse-shard rank on node-local NVMe, with the
dataloader cursor and parallel topology persisted next to each shard.

Every save carries a ``save_seq`` that only grows within a rank directory, and the trainer's ``phase``. A
snapshot is identified by ``(step, phase, save_seq)``: two saves at the same step (the last Fill / Polish step
and the ``export_done`` snapshot that follows it) are different snapshots, and all ranks must resume from the
same one.
"""

import hashlib
import json
import logging
import os
import pickle
import shutil
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from typing import Any, NamedTuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

SHARED_FS_TYPES = {
    "juicefs",
    "fuse.juicefs",
    "nfs",
    "nfs4",
    "lustre",
    "gpfs",
    "cifs",
    "smb",
    "fuse",
}


def _drop_page_cache(fd: int) -> None:
    """Advise the OS kernel to drop page cache for the given file descriptor."""
    if hasattr(os, "posix_fadvise") and hasattr(
        os, "POSIX_FADV_DONTNEED"
    ):  # config-access-exempt: posix_fadvise is Linux-only and absent on macOS Python builds
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            import fcntl

            # F_NOCACHE = 48 on Darwin
            fcntl.fcntl(fd, 48, 1)
        except Exception:
            pass


def _get_fs_type(path: str) -> str | None:
    """Retrieve the filesystem type for a path on Linux via /proc/mounts."""
    if not os.path.exists("/proc/mounts"):
        return None
    try:
        real_path = os.path.realpath(path)
        best_match_mount = ""
        best_match_fstype = None
        with open("/proc/mounts", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    mount_point = parts[1]
                    fstype = parts[2].lower()
                    if real_path.startswith(mount_point) and len(mount_point) > len(best_match_mount):
                        best_match_mount = mount_point
                        best_match_fstype = fstype
        return best_match_fstype
    except Exception:
        return None


DATA_FILE = "checkpoint.pt"
DATA_TMP_FILE = DATA_FILE + ".tmp"
META_FILE = "meta.json"
TRAINER_STATE_FILE = "trainer_state.json"
LATEST_FILE = "LATEST.json"

# Default single-rank layout keeps the historical names; per-rank layouts use slot_a/slot_b.
_SINGLE_RANK_SLOTS = ("slot_0", "slot_1")
_PER_RANK_SLOTS = ("slot_a", "slot_b")


@dataclass(frozen=True)
class DataloaderCursor:
    """Exact data-stream position of one rank, persisted in ``trainer_state.json``."""

    file_idx: int
    byte_offset: int
    doc_idx: int
    consumed_tokens: int
    seen_doc_count: int
    seen_hashes_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DataloaderCursor":
        return cls(**_require_fields(cls, data, "dataloader_cursor"))


@dataclass(frozen=True)
class ShardTopology:
    """Parallel layout a shard was written under; resume must match it."""

    world_size: int
    dp_rank: int
    dp_world_size: int
    ep_rank: int
    ep_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ShardTopology":
        return cls(**_require_fields(cls, data, "topology"))


@dataclass(frozen=True)
class LoadedCheckpoint:
    state_dict: dict[str, Any]
    step: int
    slot_name: str
    trainer_state: dict[str, Any]
    dataloader_cursor: DataloaderCursor | None
    topology: ShardTopology | None


def _require_fields(cls, data: dict[str, Any], what: str) -> dict[str, Any]:
    names = [f.name for f in fields(cls)]
    missing = [name for name in names if name not in data]
    if missing:
        raise ValueError(f"{what} is missing required fields {missing}")
    return {name: data[name] for name in names}


def compute_seen_hashes_digest(seen_hashes: Iterable[int]) -> str:
    """Order-independent SHA-256 digest of the seen-document hash set."""
    hasher = hashlib.sha256()
    for value in sorted(seen_hashes):
        hasher.update(f"{value}\n".encode())
    return hasher.hexdigest()


def rank_dir_name(rank_id: int) -> str:
    return f"rank_{rank_id:04d}"


def _file_sha256(file_path: str) -> str:
    """SHA-256 of a file, dropping its page cache afterwards."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            hasher.update(chunk)
        _drop_page_cache(f.fileno())
    return hasher.hexdigest()


def _read_json(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
        _drop_page_cache(f.fileno())
    return data


def _write_json_durable(path: str, payload: dict[str, Any]) -> None:
    """Write JSON to ``path`` via fsynced temp file + ``os.replace``; drop its page cache."""
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
        _drop_page_cache(f.fileno())
    os.replace(tmp_path, path)


def _fsync_dir(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _load_state_dict(data_path: str) -> dict[str, Any]:
    """Load a ``checkpoint.pt`` whose SHA-256 the caller verified against the slot's ``meta.json``.

    Checkpoints hold tensors and plain containers only and load under ``weights_only=True`` (the default from
    PyTorch 2.6). One written before the OPD reservoirs became tensors pickles numpy arrays, which that mode
    refuses: such a file, written by this trainer to this rank's own disk, is loaded once more without it.
    """
    with open(data_path, "rb") as f:
        try:
            state_dict = torch.load(f, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError as exc:
            logger.warning(
                f"{data_path} does not load with weights_only=True ({str(exc).splitlines()[0]}); it predates the "
                "tensor-only checkpoint format, loading it as a trusted local file."
            )
            f.seek(0)
            state_dict = torch.load(f, map_location="cpu", weights_only=False)
        _drop_page_cache(f.fileno())
    return state_dict


def _intact_slot_meta(slot_dir: str) -> dict[str, Any] | None:
    """Return ``meta.json`` if the slot's data (and trainer state, when recorded) verify."""
    meta_path = os.path.join(slot_dir, META_FILE)
    data_path = os.path.join(slot_dir, DATA_FILE)
    if not os.path.isfile(meta_path) or not os.path.isfile(data_path):
        return None
    try:
        meta = _read_json(meta_path)
        if not meta.get("sha256") or _file_sha256(data_path) != meta["sha256"]:
            return None
        state_sha = meta.get("trainer_state_sha256")
        if state_sha is not None:
            state_path = os.path.join(slot_dir, TRAINER_STATE_FILE)
            if not os.path.isfile(state_path) or _file_sha256(state_path) != state_sha:
                return None
        return meta
    except Exception:
        return None


class SnapshotKey(NamedTuple):
    """Identity of one save. Metas written before ``save_seq`` existed read as ``phase=""``, ``save_seq=0``."""

    step: int
    phase: str
    save_seq: int

    @classmethod
    def from_meta(cls, meta: dict[str, Any]) -> "SnapshotKey":
        return cls(step=int(meta["step"]), phase=str(meta.get("phase") or ""), save_seq=int(meta.get("save_seq") or 0))

    def recency(self) -> tuple[int, int, str]:
        """Sort key, newest last: ``save_seq`` is the write order; the step orders metas that predate it."""
        return (self.save_seq, self.step, self.phase)


def _raw_save_seq(path: str) -> int:
    """``save_seq`` recorded in a ``meta.json`` / ``LATEST.json``, 0 when the file is absent or unreadable."""
    try:
        return int(_read_json(path).get("save_seq") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return 0


def _slot_dirs(rank_dir: str) -> list[str]:
    candidates = (os.path.join(rank_dir, name) for name in (*_SINGLE_RANK_SLOTS, *_PER_RANK_SLOTS))
    return [slot_dir for slot_dir in candidates if os.path.isdir(slot_dir)]


def intact_snapshots(rank_dir: str) -> dict[SnapshotKey, str]:
    """Map each fully verified snapshot in ``rank_dir`` to the slot directory holding it."""
    snapshots: dict[SnapshotKey, str] = {}
    for slot_dir in _slot_dirs(rank_dir):
        meta = _intact_slot_meta(slot_dir)
        if meta is not None:
            snapshots[SnapshotKey.from_meta(meta)] = slot_dir
    return snapshots


def intact_steps(rank_dir: str) -> dict[int, str]:
    """Map each fully verified step in ``rank_dir`` to the slot directory holding it (the newer save when both
    slots hold the same step)."""
    snapshots = intact_snapshots(rank_dir)
    return {key.step: snapshots[key] for key in sorted(snapshots, key=SnapshotKey.recency)}


def _newest(common: set[SnapshotKey]) -> SnapshotKey | None:
    return max(common, key=SnapshotKey.recency) if common else None


def find_common_consistent_snapshot(rank_dirs: Iterable[str]) -> SnapshotKey | None:
    """Newest ``(step, phase, save_seq)`` that every rank directory holds as an intact snapshot, else None.

    A rank interrupted while writing save N still has save N-1 in its other slot, so the cluster resumes from the
    newest snapshot all shards agree on instead of each rank's latest. Agreeing on the step alone is not enough:
    one rank's ``fill`` snapshot and another's ``export_done`` snapshot of the same step would restore different
    phases, and the ranks would then run different collectives.
    """
    common: set[SnapshotKey] | None = None
    for rank_dir in rank_dirs:
        snapshots = set(intact_snapshots(rank_dir))
        common = snapshots if common is None else common & snapshots
        if not common:
            return None
    return _newest(common or set())


def find_common_consistent_step(rank_dirs: Iterable[str]) -> int | None:
    """Step of :func:`find_common_consistent_snapshot`, else None."""
    snapshot = find_common_consistent_snapshot(rank_dirs)
    return None if snapshot is None else snapshot.step


def find_common_consistent_snapshot_across_ranks(
    checkpointer: "DualSlotNVMeCheckpointer", group: dist.ProcessGroup | None = None
) -> SnapshotKey | None:
    """Distributed variant for node-local NVMe: ranks exchange their intact ``(step, phase, save_seq)`` sets and
    every rank gets the newest snapshot all of them hold. Pass it to ``load_resume_state(snapshot=...)``."""
    local = sorted(intact_snapshots(checkpointer.rank_dir))
    if not (dist.is_available() and dist.is_initialized()):
        return _newest(set(local))
    gathered: list[list[tuple[int, str, int]] | None] = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered, [tuple(key) for key in local], group=group)
    common = set.intersection(*({SnapshotKey(*key) for key in keys or []} for keys in gathered))
    return _newest(common)


def find_common_consistent_step_across_ranks(
    checkpointer: "DualSlotNVMeCheckpointer", group: dist.ProcessGroup | None = None
) -> int | None:
    """Step of :func:`find_common_consistent_snapshot_across_ranks` (the intersection is over
    ``(step, phase, save_seq)``, never over the step alone), else None."""
    snapshot = find_common_consistent_snapshot_across_ranks(checkpointer, group)
    return None if snapshot is None else snapshot.step


class DualSlotNVMeCheckpointer:
    """Manages preallocated dual-slot checkpoints on local NVMe.

    Default layout (``rank_id=None``): ``<ckpt_dir>/slot_0|slot_1``. Per-shard layout for
    multi-node runs where every rank owns a distinct sparse shard:
    ``<ckpt_dir>/rank_{rank_id:04d}/slot_a|slot_b``. Each slot holds ``checkpoint.pt``,
    ``trainer_state.json`` (with the dataloader cursor and topology) and ``meta.json`` carrying
    both checksums; ``LATEST.json`` is flipped atomically only after a slot fully verifies.

    Enforces local NVMe paths, checks disk space requirements, flushes page cache,
    and rolls back to the other slot on interrupted writes.
    """

    def __init__(
        self,
        ckpt_dir: str,
        shard_bytes: int,
        safety_margin_bytes: int = 10 * 1024 * 1024 * 1024,
        validate_fs: bool = True,
        rank_id: int | None = None,
        local_shard_count: int = 1,
    ):
        """``local_shard_count``: shard ranks sharing this disk (e.g. 8 per node); each needs two slots."""
        self.ckpt_dir = os.path.abspath(ckpt_dir)
        self.shard_bytes = shard_bytes
        self.safety_margin_bytes = safety_margin_bytes
        self.validate_fs = validate_fs
        self.rank_id = rank_id
        self.local_shard_count = local_shard_count

        # Preflight check 1: Reject /workspace or shared directory path
        norm_dir = os.path.normpath(self.ckpt_dir)
        if norm_dir == "/workspace" or norm_dir.startswith("/workspace/"):
            raise ValueError(
                f"Shared filesystem path '{self.ckpt_dir}' rejected. "
                "DualSlotNVMeCheckpointer strictly requires local NVMe storage."
            )

        # Preflight check 2: Reject shared network filesystem types
        if self.validate_fs:
            fs_type = _get_fs_type(self.ckpt_dir)
            if fs_type and any(shared in fs_type for shared in SHARED_FS_TYPES):
                raise ValueError(
                    f"Filesystem type '{fs_type}' for '{self.ckpt_dir}' rejected. "
                    "DualSlotNVMeCheckpointer requires local NVMe storage."
                )

        self.rank_dir = self.ckpt_dir if rank_id is None else os.path.join(self.ckpt_dir, rank_dir_name(rank_id))
        os.makedirs(self.rank_dir, exist_ok=True)

        self.slot_names = _SINGLE_RANK_SLOTS if rank_id is None else _PER_RANK_SLOTS
        self.slot_paths = {name: os.path.join(self.rank_dir, name) for name in self.slot_names}
        for path in self.slot_paths.values():
            os.makedirs(path, exist_ok=True)

        self.latest_pointer_path = os.path.join(self.rank_dir, LATEST_FILE)

        # Preflight check 3: free space + what this rank's own slots already hold (a save overwrites it)
        # >= local_shards * 2 * shard_bytes + safety_margin. Without the credit a relaunch on a disk sized for
        # exactly two slots per shard would be refused because of its own earlier checkpoints.
        required_bytes = self.local_shard_count * 2 * self.shard_bytes + self.safety_margin_bytes
        free_bytes = shutil.disk_usage(self.rank_dir).free
        own_bytes = self.slot_usage_bytes()
        if free_bytes + own_bytes < required_bytes:
            raise RuntimeError(
                f"Insufficient NVMe space in {self.rank_dir}: free={free_bytes} bytes (+ {own_bytes} bytes in "
                f"this rank's own slots), required={required_bytes} bytes "
                f"({self.local_shard_count} * 2 * {self.shard_bytes} + {self.safety_margin_bytes})"
            )

    def slot_usage_bytes(self) -> int:
        """Bytes this rank's two slots hold on disk now."""
        total = 0
        for slot_dir in self.slot_paths.values():
            with os.scandir(slot_dir) as entries:
                for entry in entries:
                    if entry.is_file(follow_symlinks=False):
                        total += entry.stat(follow_symlinks=False).st_size
        return total

    def _compute_checksum(self, file_path: str) -> str:
        """Compute SHA-256 checksum of a file while dropping page cache."""
        return _file_sha256(file_path)

    def _is_slot_intact(self, slot_name: str) -> bool:
        """Verify whether a slot directory contains a valid, uncorrupted checkpoint."""
        slot_dir = self.slot_paths.get(slot_name)
        return bool(slot_dir) and _intact_slot_meta(slot_dir) is not None

    def get_latest_slot_name(self) -> str | None:
        """Return the slot name referenced by LATEST.json if present."""
        if os.path.isfile(self.latest_pointer_path):
            try:
                return _read_json(self.latest_pointer_path).get("latest_slot")
            except Exception:
                return None
        return None

    def intact_steps(self) -> dict[int, str]:
        return intact_steps(self.rank_dir)

    def intact_snapshots(self) -> dict[SnapshotKey, str]:
        return intact_snapshots(self.rank_dir)

    def _next_save_seq(self) -> int:
        """One more than every ``save_seq`` this rank directory still records (slot metas and ``LATEST.json``).

        The ranks save in lockstep, start from cleared slots (:meth:`reset_slots`) and, on resume, drop what is
        newer than the common snapshot (:meth:`_adopt_restored_slot`), so they all number a save the same."""
        recorded = [os.path.join(slot_dir, META_FILE) for slot_dir in self.slot_paths.values()]
        return 1 + max(_raw_save_seq(path) for path in (*recorded, self.latest_pointer_path))

    def _clear_slot(self, slot_name: str) -> None:
        """Make the slot unverifiable and free its space: ``meta.json`` goes first, so a crash in between leaves
        data nothing vouches for."""
        slot_dir = self.slot_paths[slot_name]
        for name in (META_FILE, DATA_FILE, DATA_TMP_FILE, TRAINER_STATE_FILE):
            path = os.path.join(slot_dir, name)
            if os.path.exists(path):
                os.remove(path)
        _fsync_dir(slot_dir)

    def reset_slots(self) -> None:
        """A run that does not resume: drop whatever an earlier run left in this rank's directory, so its
        snapshots can never be mixed into this run's resume and ``save_seq`` starts at 1 on every rank."""
        stale = sorted(key.step for key in self.intact_snapshots())
        if os.path.exists(self.latest_pointer_path):
            os.remove(self.latest_pointer_path)
        for slot_name in self.slot_names:
            self._clear_slot(slot_name)
        _fsync_dir(self.rank_dir)
        if stale:
            logger.warning(f"Fresh run: discarded stale checkpoints of steps {stale} in {self.rank_dir}.")

    def _adopt_restored_slot(self, slot_name: str, meta: dict[str, Any]) -> None:
        """After restoring ``slot_name``: point ``LATEST.json`` at it, so the next save goes to the other slot,
        and drop the other slot unless it holds an intact older snapshot. What it held was newer than the
        snapshot all ranks agreed on (or unverifiable): left in place, its ``save_seq`` would put this rank's
        numbering ahead of its peers', and a later resume could prefer it over this run's saves."""
        restored = SnapshotKey.from_meta(meta)
        _write_json_durable(self.latest_pointer_path, self._latest_payload(slot_name, meta))
        for other in self.slot_names:
            if other == slot_name:
                continue
            other_meta = _intact_slot_meta(self.slot_paths[other])
            if other_meta is None or SnapshotKey.from_meta(other_meta).recency() > restored.recency():
                self._clear_slot(other)
        _fsync_dir(self.rank_dir)

    def _latest_payload(self, slot_name: str, meta: dict[str, Any]) -> dict[str, Any]:
        key = SnapshotKey.from_meta(meta)
        return {
            "latest_slot": slot_name,
            "step": key.step,
            "phase": key.phase,
            "save_seq": key.save_seq,
            "sha256": meta["sha256"],
            "rank_id": self.rank_id,
        }

    def save_checkpoint(
        self,
        step: int,
        state_dict: dict[str, Any],
        trainer_state: dict[str, Any] | None = None,
        dataloader_cursor: DataloaderCursor | dict[str, Any] | None = None,
        topology: ShardTopology | dict[str, Any] | None = None,
    ) -> str:
        """Write this rank's shard to the inactive slot and atomically flip LATEST.json.

        When any of ``trainer_state`` / ``dataloader_cursor`` / ``topology`` is given they are
        written to ``trainer_state.json`` before the flip and covered by ``meta.json``'s
        checksum. The target slot's ``meta.json`` and old ``checkpoint.pt`` are removed before the new data is
        written: a crash at any later point leaves the slot unverifiable and resume falls back to the other
        slot, and the disk never holds more than two shards of this rank (the other slot and the one being
        written), which is what the preflight reserves.

        ``meta.json`` and ``LATEST.json`` record ``save_seq`` and the ``phase`` of ``trainer_state``.
        """
        current_active = self.get_latest_slot_name()
        first, second = self.slot_names
        target_slot = second if current_active == first else first
        target_dir = self.slot_paths[target_slot]

        save_seq = self._next_save_seq()  # read before the target slot's meta is gone
        meta_path = os.path.join(target_dir, META_FILE)
        self._clear_slot(target_slot)

        data_sha = self._write_state_dict(target_dir, state_dict)
        meta = {
            "step": step,
            "phase": str((trainer_state or {}).get("phase") or ""),
            "save_seq": save_seq,
            "slot": target_slot,
            "rank_id": self.rank_id,
            "sha256": data_sha,
            "file": DATA_FILE,
        }
        state_path = os.path.join(target_dir, TRAINER_STATE_FILE)
        # Legacy callers pass none of the three and write trainer_state.json themselves after this returns; it
        # then stays outside meta.json's checksum.
        if trainer_state is not None or dataloader_cursor is not None or topology is not None:
            payload = self._trainer_state_payload(step, trainer_state, dataloader_cursor, topology)
            _write_json_durable(state_path, payload)
            meta["trainer_state_sha256"] = _file_sha256(state_path)
        _write_json_durable(meta_path, meta)
        _fsync_dir(target_dir)

        _write_json_durable(self.latest_pointer_path, self._latest_payload(target_slot, meta))
        _fsync_dir(self.rank_dir)

        logger.info(f"Checkpoint successfully written to {target_dir} (step={step}, save_seq={save_seq}).")
        return target_dir

    def _write_state_dict(self, target_dir: str, state_dict: dict[str, Any]) -> str:
        data_path = os.path.join(target_dir, DATA_FILE)
        tmp_data_path = os.path.join(target_dir, DATA_TMP_FILE)
        torch.save(state_dict, tmp_data_path)
        with open(tmp_data_path, "rb") as f:
            os.fsync(f.fileno())
            _drop_page_cache(f.fileno())
        sha256_hash = _file_sha256(tmp_data_path)
        os.replace(tmp_data_path, data_path)
        return sha256_hash

    def _trainer_state_payload(
        self,
        step: int,
        trainer_state: dict[str, Any] | None,
        dataloader_cursor: DataloaderCursor | dict[str, Any] | None,
        topology: ShardTopology | dict[str, Any] | None,
    ) -> dict[str, Any]:
        payload = dict(trainer_state or {})
        payload["step"] = step
        payload["rank_id"] = self.rank_id
        if dataloader_cursor is not None:
            cursor = (
                dataloader_cursor
                if isinstance(dataloader_cursor, DataloaderCursor)
                else DataloaderCursor.from_dict(dataloader_cursor)
            )
            payload["dataloader_cursor"] = cursor.to_dict()
        if topology is not None:
            topo = topology if isinstance(topology, ShardTopology) else ShardTopology.from_dict(topology)
            payload["topology"] = topo.to_dict()
        return payload

    def _choose_slot(self, step: int | None, snapshot: SnapshotKey | None = None) -> str:
        """The intact slot holding ``snapshot`` (exactly), else ``step``, else any; the newest when several
        match, with the slot ``LATEST.json`` names breaking a tie between metas that predate ``save_seq``."""
        preferred = self.get_latest_slot_name()
        matches: list[tuple[tuple[int, int, str], bool, str]] = []
        for slot in self.slot_names:
            meta = _intact_slot_meta(self.slot_paths[slot])
            if meta is None:
                continue
            key = SnapshotKey.from_meta(meta)
            if (snapshot is None or key == snapshot) and (step is None or key.step == step):
                matches.append((key.recency(), slot == preferred, slot))
        if matches:
            return max(matches)[2]
        wanted = "any step" if step is None else f"step {step}"
        wanted = wanted if snapshot is None else f"snapshot {tuple(snapshot)}"
        raise RuntimeError(f"No intact checkpoint for {wanted} found in {self.rank_dir}.")

    def load_checkpoint(
        self, step: int | None = None, snapshot: SnapshotKey | None = None
    ) -> tuple[dict[str, Any], int, str]:
        """Load the newest intact slot (or the slot holding ``step`` / ``snapshot``), falling back if interrupted.

        Returns (state_dict, step, slot_name).
        """
        chosen_slot = self._choose_slot(step, snapshot)
        slot_dir = self.slot_paths[chosen_slot]
        meta = _read_json(os.path.join(slot_dir, META_FILE))
        loaded_step = meta.get("step", 0)

        state_dict = _load_state_dict(os.path.join(slot_dir, DATA_FILE))

        logger.info(f"Loaded checkpoint from {slot_dir} at step {loaded_step}.")
        return state_dict, loaded_step, chosen_slot

    def load_trainer_state(self, slot_name: str) -> dict[str, Any]:
        state_path = os.path.join(self.slot_paths[slot_name], TRAINER_STATE_FILE)
        return _read_json(state_path) if os.path.isfile(state_path) else {}

    def load_resume_state(
        self,
        step: int | None = None,
        expected_topology: ShardTopology | None = None,
        snapshot: SnapshotKey | None = None,
    ) -> LoadedCheckpoint:
        """Load state dict, trainer state, dataloader cursor and topology for ``--resume``.

        Pass the cluster-wide ``find_common_consistent_snapshot*`` result as ``snapshot`` (or, for callers that
        save at most once per step, the ``find_common_consistent_step*`` result as ``step``) so every rank
        resumes from the same save; ``expected_topology`` rejects a shard written under a different parallel
        layout. The restored slot becomes the one ``LATEST.json`` names, and a slot holding anything newer is
        dropped: the run continues from here, and what it left behind must not come back at a later resume.
        """
        state_dict, loaded_step, slot_name = self.load_checkpoint(step, snapshot)
        trainer_state = self.load_trainer_state(slot_name)
        cursor_data = trainer_state.get("dataloader_cursor")
        topology_data = trainer_state.get("topology")
        topology = ShardTopology.from_dict(topology_data) if topology_data is not None else None
        if expected_topology is not None and topology != expected_topology:
            raise RuntimeError(
                f"Checkpoint topology {topology} in {self.rank_dir} does not match current {expected_topology}."
            )
        self._adopt_restored_slot(slot_name, _read_json(os.path.join(self.slot_paths[slot_name], META_FILE)))
        return LoadedCheckpoint(
            state_dict=state_dict,
            step=loaded_step,
            slot_name=slot_name,
            trainer_state=trainer_state,
            dataloader_cursor=DataloaderCursor.from_dict(cursor_data) if cursor_data is not None else None,
            topology=topology,
        )


NVMEDualSlotCheckpointer = DualSlotNVMeCheckpointer
