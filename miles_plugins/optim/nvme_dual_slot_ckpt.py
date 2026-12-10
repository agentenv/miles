# miles_plugins/optim/nvme_dual_slot_ckpt.py
"""Dual-slot NVMe checkpointer with atomic pointer flips and page cache eviction."""

import hashlib
import json
import logging
import os
import shutil
import sys
from typing import Any

import torch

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


class DualSlotNVMeCheckpointer:
    """Manages preallocated dual-slot (slot_0, slot_1) checkpoints on local NVMe.

    Enforces local NVMe paths, checks disk space requirements, flushes page cache,
    and supports atomic LATEST.json pointer flips with rollback on interrupted writes.
    """

    def __init__(
        self,
        ckpt_dir: str,
        shard_bytes: int,
        safety_margin_bytes: int = 10 * 1024 * 1024 * 1024,
        validate_fs: bool = True,
    ):
        self.ckpt_dir = os.path.abspath(ckpt_dir)
        self.shard_bytes = shard_bytes
        self.safety_margin_bytes = safety_margin_bytes
        self.validate_fs = validate_fs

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

        os.makedirs(self.ckpt_dir, exist_ok=True)

        # Preflight check 3: Verify disk free space >= 2 * shard_bytes + safety_margin
        required_bytes = 2 * self.shard_bytes + self.safety_margin_bytes
        usage = shutil.disk_usage(self.ckpt_dir)
        if usage.free < required_bytes:
            raise RuntimeError(
                f"Insufficient NVMe space in {self.ckpt_dir}: free={usage.free} bytes, "
                f"required={required_bytes} bytes (2 * {self.shard_bytes} + {self.safety_margin_bytes})"
            )

        # Preallocate slot directories
        self.slot_paths = {
            "slot_0": os.path.join(self.ckpt_dir, "slot_0"),
            "slot_1": os.path.join(self.ckpt_dir, "slot_1"),
        }
        for path in self.slot_paths.values():
            os.makedirs(path, exist_ok=True)

        self.latest_pointer_path = os.path.join(self.ckpt_dir, "LATEST.json")

    def _compute_checksum(self, file_path: str) -> str:
        """Compute SHA-256 checksum of a file while dropping page cache."""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            fd = f.fileno()
            while chunk := f.read(4 * 1024 * 1024):
                hasher.update(chunk)
            _drop_page_cache(fd)
        return hasher.hexdigest()

    def _is_slot_intact(self, slot_name: str) -> bool:
        """Verify whether a slot directory contains a valid, uncorrupted checkpoint."""
        slot_dir = self.slot_paths.get(slot_name)
        if not slot_dir or not os.path.isdir(slot_dir):
            return False

        meta_path = os.path.join(slot_dir, "meta.json")
        data_path = os.path.join(slot_dir, "checkpoint.pt")
        if not os.path.isfile(meta_path) or not os.path.isfile(data_path):
            return False

        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            expected_sha = meta.get("sha256")
            if not expected_sha:
                return False
            actual_sha = self._compute_checksum(data_path)
            return actual_sha == expected_sha
        except Exception:
            return False

    def get_latest_slot_name(self) -> str | None:
        """Return the slot name referenced by LATEST.json if present."""
        if os.path.isfile(self.latest_pointer_path):
            try:
                with open(self.latest_pointer_path, encoding="utf-8") as f:
                    data = json.load(f)
                return data.get("latest_slot")
            except Exception:
                return None
        return None

    def save_checkpoint(self, step: int, state_dict: dict[str, Any]) -> str:
        """Write checkpoint to the inactive slot and atomically flip LATEST.json."""
        current_active = self.get_latest_slot_name()
        target_slot = "slot_1" if current_active == "slot_0" else "slot_0"
        target_dir = self.slot_paths[target_slot]

        data_path = os.path.join(target_dir, "checkpoint.pt")
        tmp_data_path = os.path.join(target_dir, "checkpoint.pt.tmp")
        meta_path = os.path.join(target_dir, "meta.json")

        # 1. Save state_dict to temporary file
        torch.save(state_dict, tmp_data_path)

        # 2. Flush and drop page cache
        with open(tmp_data_path, "rb") as f:
            fd = f.fileno()
            os.fsync(fd)
            _drop_page_cache(fd)

        # 3. Compute checksum
        sha256_hash = self._compute_checksum(tmp_data_path)
        os.replace(tmp_data_path, data_path)

        # 4. Write meta.json
        meta = {
            "step": step,
            "slot": target_slot,
            "sha256": sha256_hash,
            "file": "checkpoint.pt",
        }
        tmp_meta_path = os.path.join(target_dir, "meta.json.tmp")
        with open(tmp_meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
            _drop_page_cache(f.fileno())
        os.replace(tmp_meta_path, meta_path)

        # 5. Atomically update LATEST.json
        tmp_latest = self.latest_pointer_path + ".tmp"
        latest_data = {
            "latest_slot": target_slot,
            "step": step,
            "sha256": sha256_hash,
        }
        with open(tmp_latest, "w", encoding="utf-8") as f:
            json.dump(latest_data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
            _drop_page_cache(f.fileno())
        os.replace(tmp_latest, self.latest_pointer_path)

        logger.info(f"Checkpoint successfully written to {target_slot} (step={step}).")
        return target_dir

    def load_checkpoint(self) -> tuple[dict[str, Any], int, str]:
        """Load checkpoint from the latest intact slot, falling back if interrupted.

        Returns (state_dict, step, slot_name).
        """
        preferred_slot = self.get_latest_slot_name()
        candidate_slots = []
        if preferred_slot in ("slot_0", "slot_1"):
            candidate_slots.append(preferred_slot)
            other_slot = "slot_1" if preferred_slot == "slot_0" else "slot_0"
            candidate_slots.append(other_slot)
        else:
            candidate_slots = ["slot_0", "slot_1"]

        chosen_slot = None
        for slot in candidate_slots:
            if self._is_slot_intact(slot):
                chosen_slot = slot
                break

        if chosen_slot is None:
            raise RuntimeError(f"No intact checkpoint found in {self.ckpt_dir}.")

        slot_dir = self.slot_paths[chosen_slot]
        data_path = os.path.join(slot_dir, "checkpoint.pt")
        meta_path = os.path.join(slot_dir, "meta.json")

        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        step = meta.get("step", 0)

        with open(data_path, "rb") as f:
            fd = f.fileno()
            state_dict = torch.load(f, map_location="cpu")
            _drop_page_cache(fd)

        logger.info(f"Loaded checkpoint from {chosen_slot} at step {step}.")
        return state_dict, step, chosen_slot


NVMEDualSlotCheckpointer = DualSlotNVMeCheckpointer
