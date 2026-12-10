# miles_plugins/optim/host_sparse_adamw.py
"""Host FP32 SparseAdamW optimizer with AVX-512 inner loops and NUMA-aware partitioning."""

import ctypes
import glob
import logging
import os
import platform
import subprocess
import sys
import threading

import torch
from torch.optim import Optimizer

logger = logging.getLogger(__name__)

_COMPILED_LIB: ctypes.CDLL | None = None
_LIB_LOCK = threading.Lock()


def parse_cpulist(text: str) -> set[int]:
    """Parse a Linux cpulist string into a set of CPU integers.

    Supports comma-separated integers, hyphens (e.g., '0-63'), and dots (e.g., '0..104').
    """
    cpus: set[int] = set()
    cleaned = text.strip()
    if not cleaned:
        return cpus

    for part in cleaned.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            cpus.update(range(int(start_s), int(end_s) + 1))
        elif ".." in part:
            start_s, end_s = part.split("..", 1)
            cpus.update(range(int(start_s), int(end_s) + 1))
        else:
            cpus.add(int(part))
    return cpus


def get_numa_topology(
    sysfs_root: str = "/sys/devices/system/node",
    affinity_mask: set[int] | list[int] | None = None,
) -> dict[int, list[int]]:
    """Discover online CPU IDs per NUMA node, filtered by affinity mask.

    Returns a dict mapping node_id -> sorted list of allowed CPU IDs.
    """
    if affinity_mask is None:
        if hasattr(
            os, "sched_getaffinity"
        ):  # config-access-exempt: os.sched_getaffinity is Linux-only and absent on macOS Python builds
            try:
                allowed_cpus = set(os.sched_getaffinity(0))
            except Exception:
                allowed_cpus = set(range(os.cpu_count() or 1))
        else:
            allowed_cpus = set(range(os.cpu_count() or 1))
    else:
        allowed_cpus = set(affinity_mask)

    topology: dict[int, list[int]] = {}

    if os.path.isdir(sysfs_root):
        node_dirs = sorted(glob.glob(os.path.join(sysfs_root, "node[0-9]*")))
        for nd in node_dirs:
            base = os.path.basename(nd)
            node_id = int(base[4:])
            cpulist_path = os.path.join(nd, "cpulist")
            if os.path.isfile(cpulist_path):
                with open(cpulist_path, encoding="utf-8") as f:
                    node_cpus = parse_cpulist(f.read())
                node_allowed = sorted(node_cpus.intersection(allowed_cpus))
                if node_allowed:
                    topology[node_id] = node_allowed

    if not topology:
        topology[0] = sorted(allowed_cpus)

    return topology


def partition_slots_proportional(
    num_slots: int,
    numa_topology: dict[int, list[int]],
) -> list[tuple[int, int, int, list[int]]]:
    """Partition `num_slots` items proportionally across NUMA nodes based on CPU counts.

    Returns list of tuples: (node_id, start_idx, end_idx, list_of_cpus).
    """
    if num_slots <= 0:
        return []

    sorted_nodes = sorted(numa_topology.keys())
    total_cpus = sum(len(numa_topology[nid]) for nid in sorted_nodes)
    if total_cpus == 0:
        return [(0, 0, num_slots, [0])]

    partitions = []
    current_idx = 0
    remaining_slots = num_slots
    remaining_cpus = total_cpus

    for i, nid in enumerate(sorted_nodes):
        node_cpus = numa_topology[nid]
        if i == len(sorted_nodes) - 1:
            count = remaining_slots
        else:
            count = int(round(num_slots * (len(node_cpus) / total_cpus)))
            count = min(count, remaining_slots)

        end_idx = current_idx + count
        partitions.append((nid, current_idx, end_idx, node_cpus))
        current_idx = end_idx
        remaining_slots -= count
        remaining_cpus -= len(node_cpus)

    return partitions


def allocate_pageable_thp(size_bytes: int, numa_node: int = 0) -> int | None:
    """Attempt pageable 2MB THP allocation via madvise MADV_HUGEPAGE without mlock.

    Returns address pointer integer or None on failure/non-Linux.
    """
    if sys.platform != "linux":
        return None

    try:
        libc = ctypes.CDLL(None)
        mmap_func = libc.mmap
        mmap_func.restype = ctypes.c_void_p
        mmap_func.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_long,
        ]

        # MAP_PRIVATE = 0x02, MAP_ANONYMOUS = 0x20
        PROT_READ_WRITE = 0x1 | 0x2
        MAP_ANON_PRIV = 0x02 | 0x20
        addr = mmap_func(0, size_bytes, PROT_READ_WRITE, MAP_ANON_PRIV, -1, 0)
        if not addr or addr == ctypes.c_void_p(-1).value:
            return None

        # MADV_HUGEPAGE = 14 on Linux
        MADV_HUGEPAGE = 14
        libc.madvise(ctypes.c_void_p(addr), size_bytes, MADV_HUGEPAGE)

        # Attempt mbind MPOL_BIND if libnuma is present
        try:
            libnuma = ctypes.CDLL("libnuma.so.1")
            # nodemask_t is bitmask
            mask = 1 << numa_node
            mask_arr = (ctypes.c_ulong * 1)(mask)
            MPOL_BIND = 2
            libnuma.mbind(
                ctypes.c_void_p(addr),
                size_bytes,
                MPOL_BIND,
                mask_arr,
                64,
                0,
            )
        except Exception:
            pass

        return addr
    except Exception:
        return None


def get_sparse_adamw_lib() -> ctypes.CDLL:
    """Compile or load the C++ AVX-512 sparse AdamW extension."""
    global _COMPILED_LIB
    with _LIB_LOCK:
        if _COMPILED_LIB is not None:
            return _COMPILED_LIB

        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        cpp_src = os.path.join(repo_root, "csrc", "sparse_adamw_avx512.cpp")
        if not os.path.isfile(cpp_src):
            raise FileNotFoundError(f"Source file {cpp_src} does not exist.")

        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "miles_prm_kernels")
        os.makedirs(cache_dir, exist_ok=True)

        is_darwin = sys.platform == "darwin"
        ext = ".dylib" if is_darwin else ".so"
        lib_path = os.path.join(cache_dir, f"sparse_adamw_avx512{ext}")

        src_mtime = os.path.getmtime(cpp_src)
        need_compile = True
        if os.path.isfile(lib_path):
            dst_mtime = os.path.getmtime(lib_path)
            if dst_mtime >= src_mtime:
                need_compile = False

        if need_compile:
            cxx = os.environ.get("CXX", "c++")
            cmd = [cxx, "-O3", "-shared", "-std=c++17", "-fPIC"]
            if platform.machine() in ("x86_64", "AMD64"):
                cmd.extend(["-mavx512f", "-mavx512dq", "-mavx512bw"])
            cmd.extend([cpp_src, "-o", lib_path])

            try:
                subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            except subprocess.CalledProcessError:
                # Fallback without AVX-512 flags if host compiler doesn't support them
                cmd_fallback = [cxx, "-O3", "-shared", "-std=c++17", "-fPIC", cpp_src, "-o", lib_path]
                subprocess.check_call(cmd_fallback)

        lib = ctypes.CDLL(lib_path)

        # Set argtypes and restype
        lib.sparse_adamw_update.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int,
        ]
        lib.sparse_adamw_update.restype = ctypes.c_int

        lib.zero_moments_c.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.zero_moments_c.restype = ctypes.c_int

        lib.is_avx512_compiled.restype = ctypes.c_int

        _COMPILED_LIB = lib
        return lib


class HostSparseAdamW(Optimizer):
    """Host DDR5 FP32 SparseAdamW optimizer with AVX-512 and NUMA-aware partitioning.

    Enforces weight_decay == 0.0 to prevent unhit cold slots from drifting.
    Maintains FP32 master weights, FP32 exp_avg, FP32 exp_avg_sq, and uint32 step_s.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        sync_warmup_steps: int = 4,
        num_threads: int | None = None,
        sysfs_root: str = "/sys/devices/system/node",
        affinity_mask: set[int] | list[int] | None = None,
    ):
        if weight_decay != 0.0:
            raise ValueError(
                f"HostSparseAdamW strictly requires weight_decay == 0.0 to prevent cold-slot drift, got {weight_decay}"
            )
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1 parameter: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2 parameter: {betas[1]}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            sync_warmup_steps=sync_warmup_steps,
        )
        super().__init__(params, defaults)

        self.sync_warmup_steps = sync_warmup_steps
        self.num_threads = num_threads or (os.cpu_count() or 1)
        self.sysfs_root = sysfs_root
        self.affinity_mask = affinity_mask
        self.numa_topology = get_numa_topology(sysfs_root, affinity_mask)

        self.step_count = 0
        self._async_thread: threading.Thread | None = None
        self._c_lib = get_sparse_adamw_lib()

        # Allocate host master states for each parameter
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                num_slots = p.size(0)
                slot_dim = p.numel() // num_slots

                # FP32 master weights pinned on host
                state["master_weight"] = p.detach().clone().float().cpu().contiguous()
                state["exp_avg"] = torch.zeros((num_slots, slot_dim), dtype=torch.float32, device="cpu").contiguous()
                state["exp_avg_sq"] = torch.zeros(
                    (num_slots, slot_dim), dtype=torch.float32, device="cpu"
                ).contiguous()
                state["step_s"] = torch.zeros(num_slots, dtype=torch.int32, device="cpu").contiguous()

    def zero_moments(self, reset_steps: bool = True) -> None:
        """Zero exp_avg and exp_avg_sq moments, and optionally reset per-slot step_s."""
        self.synchronize()
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                num_slots = p.size(0)
                slot_dim = p.numel() // num_slots

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                step_s = state["step_s"]

                self._c_lib.zero_moments_c(
                    ctypes.cast(exp_avg.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                    ctypes.cast(exp_avg_sq.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                    ctypes.cast(step_s.data_ptr(), ctypes.POINTER(ctypes.c_uint32)) if reset_steps else None,
                    num_slots,
                    slot_dim,
                    1 if reset_steps else 0,
                    self.num_threads,
                )

    def synchronize(self) -> None:
        """Wait for any inflight background async step to finish."""
        if self._async_thread is not None and self._async_thread.is_alive():
            self._async_thread.join()
        self._async_thread = None

    def step(
        self,
        active_slot_ids: torch.Tensor | list[int] | None = None,
        active_grads: torch.Tensor | None = None,
        device_weight_buffer: torch.Tensor | None = None,
        closure=None,
    ):
        """Execute a step of SparseAdamW.

        If active_slot_ids and active_grads are provided, directly updates those active slots.
        Otherwise, scans parameters for active gradient rows.
        """
        loss = None
        if closure is not None:
            loss = closure()

        # Always synchronize before preparing the next update
        self.synchronize()

        updates_to_run = []

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]

            for p in group["params"]:
                state = self.state[p]
                master_w = state["master_weight"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                step_s = state["step_s"]
                slot_dim = p.numel() // p.size(0)

                if active_slot_ids is not None and active_grads is not None:
                    if isinstance(active_slot_ids, list):
                        slot_ids_t = torch.tensor(active_slot_ids, dtype=torch.int64, device="cpu").contiguous()
                    else:
                        slot_ids_t = active_slot_ids.detach().cpu().to(torch.int64).contiguous()

                    grads_t = active_grads.detach().cpu().to(torch.float32).contiguous()
                else:
                    if p.grad is None:
                        continue
                    grad_2d = p.grad.detach().view(p.size(0), -1)
                    active_mask = (grad_2d != 0).any(dim=-1)
                    slot_ids_t = active_mask.nonzero(as_tuple=False).squeeze(-1).cpu().to(torch.int64).contiguous()
                    grads_t = grad_2d[slot_ids_t].float().cpu().contiguous()

                num_active = slot_ids_t.numel()
                if num_active == 0:
                    continue

                bf16_buf = None
                if device_weight_buffer is not None:
                    bf16_buf = torch.empty((num_active, slot_dim), dtype=torch.uint16, device="cpu").contiguous()

                updates_to_run.append(
                    {
                        "p": p,
                        "master_w": master_w,
                        "exp_avg": exp_avg,
                        "exp_avg_sq": exp_avg_sq,
                        "step_s": step_s,
                        "slot_ids_t": slot_ids_t,
                        "grads_t": grads_t,
                        "bf16_buf": bf16_buf,
                        "device_weight_buffer": device_weight_buffer,
                        "slot_dim": slot_dim,
                        "num_active": num_active,
                        "lr": lr,
                        "beta1": beta1,
                        "beta2": beta2,
                        "eps": eps,
                    }
                )

        if not updates_to_run:
            self.step_count += 1
            return loss

        def do_update():
            for item in updates_to_run:
                p = item["p"]
                master_w = item["master_w"]
                exp_avg = item["exp_avg"]
                exp_avg_sq = item["exp_avg_sq"]
                step_s = item["step_s"]
                slot_ids_t = item["slot_ids_t"]
                grads_t = item["grads_t"]
                bf16_buf = item["bf16_buf"]
                num_active = item["num_active"]
                slot_dim = item["slot_dim"]

                bf16_ptr = (
                    ctypes.cast(bf16_buf.data_ptr(), ctypes.POINTER(ctypes.c_uint16)) if bf16_buf is not None else None
                )

                self._c_lib.sparse_adamw_update(
                    ctypes.cast(master_w.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                    ctypes.cast(exp_avg.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                    ctypes.cast(exp_avg_sq.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                    ctypes.cast(step_s.data_ptr(), ctypes.POINTER(ctypes.c_uint32)),
                    ctypes.cast(grads_t.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                    ctypes.cast(slot_ids_t.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
                    num_active,
                    slot_dim,
                    item["lr"],
                    item["beta1"],
                    item["beta2"],
                    item["eps"],
                    bf16_ptr,
                    self.num_threads,
                )

                # Writeback updated active rows to parameter or device weight buffer
                dev_buf = item["device_weight_buffer"]
                if dev_buf is not None:
                    # Writeback updated BF16 active rows to device buffer
                    updated_bf16 = bf16_buf.view(torch.bfloat16).to(dev_buf.device)
                    dev_buf[slot_ids_t.to(dev_buf.device)] = updated_bf16
                else:
                    # Sync parameter tensor with master weights for active slots
                    updated_vals = master_w[slot_ids_t].to(p.dtype).to(p.device)
                    p.data[slot_ids_t.to(p.device)] = updated_vals

        is_sync = self.step_count < self.sync_warmup_steps
        if is_sync:
            do_update()
        else:
            self._async_thread = threading.Thread(target=do_update)
            self._async_thread.start()

        self.step_count += 1
        return loss
