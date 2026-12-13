# miles_plugins/optim/nvme_dual_slot_ckpt.py
"""Dual-slot NVMe checkpointer with atomic pointer flips and page cache eviction.

Supports one independent snapshot per sparse-shard rank on node-local NVMe, with the
dataloader cursor and parallel topology persisted next to each shard.
"""

import hashlib
import json
import logging
import os
import shutil
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from typing import Any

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


def intact_steps(rank_dir: str) -> dict[int, str]:
    """Map each fully verified step in ``rank_dir`` to the slot directory holding it."""
    steps: dict[int, str] = {}
    for slot_name in (*_SINGLE_RANK_SLOTS, *_PER_RANK_SLOTS):
        slot_dir = os.path.join(rank_dir, slot_name)
        if not os.path.isdir(slot_dir):
            continue
        meta = _intact_slot_meta(slot_dir)
        if meta is not None:
            steps[int(meta["step"])] = slot_dir
    return steps


def find_common_consistent_step(rank_dirs: Iterable[str]) -> int | None:
    """Largest step that every rank directory holds as an intact snapshot, else None.

    A rank interrupted while writing step N still has step N-1 in its other slot, so the
    cluster resumes from the newest step all shards agree on instead of each rank's latest.
    """
    common: set[int] | None = None
    for rank_dir in rank_dirs:
        steps = set(intact_steps(rank_dir))
        common = steps if common is None else common & steps
        if not common:
            return None
    return max(common) if common else None


def find_common_consistent_step_across_ranks(
    checkpointer: "DualSlotNVMeCheckpointer", group: dist.ProcessGroup | None = None
) -> int | None:
    """Distributed variant for node-local NVMe: ranks exchange their intact step sets."""
    local_steps = sorted(intact_steps(checkpointer.rank_dir))
    if not (dist.is_available() and dist.is_initialized()):
        return max(local_steps) if local_steps else None
    gathered: list[list[int] | None] = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered, local_steps, group=group)
    common = set.intersection(*(set(steps or []) for steps in gathered))
    return max(common) if common else None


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

        # Preflight check 3: Verify disk free space >= local_shards * 2 * shard_bytes + safety_margin
        required_bytes = self.local_shard_count * 2 * self.shard_bytes + self.safety_margin_bytes
        usage = shutil.disk_usage(self.rank_dir)
        if usage.free < required_bytes:
            raise RuntimeError(
                f"Insufficient NVMe space in {self.rank_dir}: free={usage.free} bytes, "
                f"required={required_bytes} bytes ({self.local_shard_count} * 2 * {self.shard_bytes} "
                f"+ {self.safety_margin_bytes})"
            )

        self.slot_names = _SINGLE_RANK_SLOTS if rank_id is None else _PER_RANK_SLOTS
        self.slot_paths = {name: os.path.join(self.rank_dir, name) for name in self.slot_names}
        for path in self.slot_paths.values():
            os.makedirs(path, exist_ok=True)

        self.latest_pointer_path = os.path.join(self.rank_dir, LATEST_FILE)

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
        checksum. The target slot's ``meta.json`` is removed first, so a crash at any later point leaves
        the slot unverifiable and resume falls back to the other slot.
        """
        current_active = self.get_latest_slot_name()
        first, second = self.slot_names
        target_slot = second if current_active == first else first
        target_dir = self.slot_paths[target_slot]

        meta_path = os.path.join(target_dir, META_FILE)
        if os.path.exists(meta_path):
            os.remove(meta_path)

        data_sha = self._write_state_dict(target_dir, state_dict)
        meta = {"step": step, "slot": target_slot, "rank_id": self.rank_id, "sha256": data_sha, "file": DATA_FILE}
        state_path = os.path.join(target_dir, TRAINER_STATE_FILE)
        if trainer_state is None and dataloader_cursor is None and topology is None:
            # Legacy callers write trainer_state.json themselves after this returns; leave it unchecked.
            if os.path.exists(state_path):
                os.remove(state_path)
        else:
            payload = self._trainer_state_payload(step, trainer_state, dataloader_cursor, topology)
            _write_json_durable(state_path, payload)
            meta["trainer_state_sha256"] = _file_sha256(state_path)
        _write_json_durable(meta_path, meta)
        _fsync_dir(target_dir)

        latest = {"latest_slot": target_slot, "step": step, "sha256": data_sha, "rank_id": self.rank_id}
        _write_json_durable(self.latest_pointer_path, latest)
        _fsync_dir(self.rank_dir)

        logger.info(f"Checkpoint successfully written to {target_dir} (step={step}).")
        return target_dir

    def _write_state_dict(self, target_dir: str, state_dict: dict[str, Any]) -> str:
        data_path = os.path.join(target_dir, DATA_FILE)
        tmp_data_path = data_path + ".tmp"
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

    def _choose_slot(self, step: int | None) -> str:
        preferred = self.get_latest_slot_name()
        candidates = list(self.slot_names)
        if preferred in candidates:
            candidates.remove(preferred)
            candidates.insert(0, preferred)
        for slot in candidates:
            meta = _intact_slot_meta(self.slot_paths[slot])
            if meta is not None and (step is None or int(meta["step"]) == step):
                return slot
        wanted = "any step" if step is None else f"step {step}"
        raise RuntimeError(f"No intact checkpoint for {wanted} found in {self.rank_dir}.")

    def load_checkpoint(self, step: int | None = None) -> tuple[dict[str, Any], int, str]:
        """Load the latest intact slot (or the slot holding ``step``), falling back if interrupted.

        Returns (state_dict, step, slot_name).
        """
        chosen_slot = self._choose_slot(step)
        slot_dir = self.slot_paths[chosen_slot]
        meta = _read_json(os.path.join(slot_dir, META_FILE))
        loaded_step = meta.get("step", 0)

        with open(os.path.join(slot_dir, DATA_FILE), "rb") as f:
            state_dict = torch.load(f, map_location="cpu")
            _drop_page_cache(f.fileno())

        logger.info(f"Loaded checkpoint from {slot_dir} at step {loaded_step}.")
        return state_dict, loaded_step, chosen_slot

    def load_trainer_state(self, slot_name: str) -> dict[str, Any]:
        state_path = os.path.join(self.slot_paths[slot_name], TRAINER_STATE_FILE)
        return _read_json(state_path) if os.path.isfile(state_path) else {}

    def load_resume_state(
        self, step: int | None = None, expected_topology: ShardTopology | None = None
    ) -> LoadedCheckpoint:
        """Load state dict, trainer state, dataloader cursor and topology for ``--resume``.

        Pass the cluster-wide ``find_common_consistent_step*`` result as ``step`` so every rank
        resumes from the same step; ``expected_topology`` rejects a shard written under a
        different parallel layout.
        """
        state_dict, loaded_step, slot_name = self.load_checkpoint(step)
        trainer_state = self.load_trainer_state(slot_name)
        cursor_data = trainer_state.get("dataloader_cursor")
        topology_data = trainer_state.get("topology")
        topology = ShardTopology.from_dict(topology_data) if topology_data is not None else None
        if expected_topology is not None and topology != expected_topology:
            raise RuntimeError(
                f"Checkpoint topology {topology} in {self.rank_dir} does not match current {expected_topology}."
            )
        return LoadedCheckpoint(
            state_dict=state_dict,
            step=loaded_step,
            slot_name=slot_name,
            trainer_state=trainer_state,
            dataloader_cursor=DataloaderCursor.from_dict(cursor_data) if cursor_data is not None else None,
            topology=topology,
        )


NVMEDualSlotCheckpointer = DualSlotNVMeCheckpointer
