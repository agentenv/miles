# miles_plugins/optim/host_sparse_adamw.py
"""Host FP32 SparseAdamW optimizer with AVX-512 inner loops and NUMA-aware partitioning.

Adds exact cross-DP sparse gradient averaging and CUDA stream/event ordered asynchronous
write-back for multi-node (e.g. 24 nodes, EP=32 x DP=6) training.
"""

import contextlib
import ctypes
import fcntl
import glob
import hashlib
import logging
import os
import platform
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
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


_KERNEL_NAME = "sparse_adamw_avx512"
_AVX512_FLAGS = ("-mavx512f", "-mavx512dq", "-mavx512bw")
# The CPU features those compiler flags let the kernel use; all must be present to run an AVX-512 build.
_AVX512_CPU_FEATURES = ("avx512f", "avx512dq", "avx512bw")
# Default thread budget of one rank's kernel calls, however many CPUs its share of the node has.
MAX_DEFAULT_NUM_THREADS = 64
# Below this many active rows a step runs the kernel on the calling thread: spawning threads costs more than the
# update, and every rank of a node doing so at each step is a thread storm.
SINGLE_THREAD_ACTIVE_ROWS = 64
_HOST_FP32_STATE_KEYS = ("master_weight", "exp_avg", "exp_avg_sq")
_STEP_COUNT_KEY = "host_sparse_step_count"
# Bounds the bool temporary of the active-row scan (64 Mi elements = 64 MiB per chunk).
_ACTIVE_SCAN_CHUNK_ELEMENTS = 1 << 26

# Fraction of table rows (padded all_gather rows over num_slots) at or above which
# the DP gradient sync switches from index/row all_gather to a dense all_reduce.
DEFAULT_DENSE_FALLBACK_RATIO = 0.35


def _default_kernel_source() -> str:
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(repo_root, "csrc", f"{_KERNEL_NAME}.cpp")


def _default_kernel_cache_dir() -> str:
    return os.path.join(os.path.expanduser("~"), ".cache", "miles_prm_kernels")


def _linux_cpu_flags(cpuinfo_path: str = "/proc/cpuinfo") -> set[str]:
    """The feature flags of the first CPU listed in ``/proc/cpuinfo`` (empty when it cannot be read)."""
    try:
        with open(cpuinfo_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                name, _, value = line.partition(":")
                if name.strip() == "flags":
                    return set(value.split())
    except OSError:
        pass
    return set()


def _macos_cpu_has(feature: str) -> bool:
    try:
        result = subprocess.run(
            ["sysctl", "-n", f"hw.optional.{feature}"], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and result.stdout.strip() == "1"


def cpu_supports_avx512() -> bool:
    """Whether this host's CPU runs the instructions an AVX-512 build of the kernel uses.

    The compiler accepts ``-mavx512*`` on any x86-64 host; a library built that way dies with SIGILL on a CPU
    without the features. Linux reads ``/proc/cpuinfo``, macOS ``sysctl hw.optional.*``; anything else, and any
    non-x86 machine, gets the portable build.
    """
    if platform.machine() not in ("x86_64", "AMD64"):
        return False
    if sys.platform == "linux":
        return _linux_cpu_flags().issuperset(_AVX512_CPU_FEATURES)
    if sys.platform == "darwin":
        return all(_macos_cpu_has(feature) for feature in _AVX512_CPU_FEATURES)
    return False


def _compile_commands(cxx: str, cpp_src: str, out_path: str, avx512_supported: bool) -> list[list[str]]:
    """AVX-512 build first when this CPU supports it, then a portable build if the compiler rejects the flags."""
    base = [cxx, "-O3", "-shared", "-std=c++17", "-fPIC"]
    commands = []
    if avx512_supported:
        commands.append([*base, *_AVX512_FLAGS, cpp_src, "-o", out_path])
    commands.append([*base, cpp_src, "-o", out_path])
    return commands


def _kernel_cache_key(cpp_src: str, cxx: str, avx512_supported: bool) -> str:
    """``avx512_supported`` is part of the key: on a cache directory shared by unlike nodes, a host without
    AVX-512 must never load the library a host with it built."""
    hasher = hashlib.sha256()
    with open(cpp_src, "rb") as f:
        hasher.update(f.read())
    for part in (cxx, platform.machine(), sys.platform, *_AVX512_FLAGS, f"avx512_supported={int(avx512_supported)}"):
        hasher.update(b"\0" + part.encode())
    return hasher.hexdigest()[:16]


@contextlib.contextmanager
def _exclusive_file_lock(lock_path: str):
    """Advisory inter-process lock; closing the descriptor releases it."""
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError as exc:
            # Some network filesystems reject flock; the atomic publish below stays correct.
            logger.warning(f"flock unavailable on {lock_path} ({exc}); relying on atomic rename only.")
        yield
    finally:
        os.close(fd)


def _compile_atomically(cxx: str, cpp_src: str, lib_path: str, avx512_supported: bool) -> None:
    """Compile into a unique temp file next to ``lib_path`` and publish it with ``os.replace``."""
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(lib_path)}.", suffix=".tmp", dir=os.path.dirname(lib_path)
    )
    os.close(fd)
    try:
        last_error: subprocess.CalledProcessError | None = None
        for cmd in _compile_commands(cxx, cpp_src, tmp_path, avx512_supported):
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                break
            except subprocess.CalledProcessError as exc:
                last_error = exc
        else:
            stderr = last_error.stderr.decode(errors="replace") if last_error and last_error.stderr else ""
            raise RuntimeError(f"Failed to compile {cpp_src}: {stderr}") from last_error
        os.chmod(tmp_path, 0o755)
        os.replace(tmp_path, lib_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def build_sparse_adamw_library(cpp_src: str | None = None, cache_dir: str | None = None) -> str:
    """Return the path of a compiled kernel library, building it if needed.

    Safe when every rank of a 24-node x 8-GPU job JITs at once, including on a shared home:
    - the file name embeds a hash of source, compiler, target and whether this host's CPU supports
      AVX-512 (only then is the AVX-512 build compiled), so stale or foreign builds are never reused
      and no cross-host mtime comparison is needed;
    - each builder writes a private temp file in the cache directory and publishes it with
      ``os.replace``, so a reader only ever sees no library or a complete one;
    - an ``flock`` on a sibling lock file lets one node-local builder compile while the others
      wait and then reuse its output.
    """
    cpp_src = cpp_src or _default_kernel_source()
    if not os.path.isfile(cpp_src):
        raise FileNotFoundError(f"Source file {cpp_src} does not exist.")
    cache_dir = cache_dir or _default_kernel_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)

    cxx = os.environ.get("CXX", "c++")
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    avx512_supported = cpu_supports_avx512()
    lib_path = os.path.join(cache_dir, f"{_KERNEL_NAME}-{_kernel_cache_key(cpp_src, cxx, avx512_supported)}{ext}")
    if os.path.isfile(lib_path):
        return lib_path
    with _exclusive_file_lock(lib_path + ".lock"):
        if not os.path.isfile(lib_path):
            _compile_atomically(cxx, cpp_src, lib_path, avx512_supported)
    return lib_path


def _bind_kernel_signatures(lib: ctypes.CDLL) -> None:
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


def get_sparse_adamw_lib() -> ctypes.CDLL:
    """Compile (once per content hash) and load the C++ AVX-512 sparse AdamW extension."""
    global _COMPILED_LIB
    with _LIB_LOCK:
        if _COMPILED_LIB is None:
            lib = ctypes.CDLL(build_sparse_adamw_library())
            _bind_kernel_signatures(lib)
            _COMPILED_LIB = lib
        return _COMPILED_LIB


def default_num_threads(affinity_mask: set[int] | list[int] | None = None) -> int:
    """Kernel threads of one rank: the CPUs this process may run on (``affinity_mask``, else its scheduler
    affinity, else the machine's count), shared among the node's ``LOCAL_WORLD_SIZE`` ranks, at least 1 and at
    most ``MAX_DEFAULT_NUM_THREADS``. ``os.cpu_count()`` alone would give each of 8 ranks every CPU of the node."""
    if affinity_mask is not None:
        cpus = len(set(affinity_mask))
    elif hasattr(
        os, "sched_getaffinity"
    ):  # config-access-exempt: os.sched_getaffinity is Linux-only and absent on macOS Python builds
        cpus = len(os.sched_getaffinity(0))
    else:
        cpus = os.cpu_count() or 1
    try:
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    except ValueError:
        local_world_size = 1
    return max(1, min(cpus // max(1, local_world_size), MAX_DEFAULT_NUM_THREADS))


# ---------------------------------------------------------------------------
# Cross-DP sparse gradient averaging
# ---------------------------------------------------------------------------


def _dp_world_size(dp_group: dist.ProcessGroup | None) -> int:
    if dp_group is None or not dist.is_available() or not dist.is_initialized():
        return 1
    return dist.get_world_size(dp_group)


def _comm_device(dp_group: dist.ProcessGroup) -> torch.device:
    if "nccl" in str(dist.get_backend(dp_group)):
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _all_gather_stacked(tensor: torch.Tensor, dp_group: dist.ProcessGroup, world_size: int) -> list[torch.Tensor]:
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor.contiguous(), group=dp_group)
    return gathered


def _first_cuda_device(tensors: list[torch.Tensor | None]) -> torch.device | None:
    for tensor in tensors:
        if tensor is not None and tensor.is_cuda:
            return tensor.device
    return None


def _active_slot_ids(grad_2d: torch.Tensor) -> torch.Tensor:
    """Row indices with any non-zero entry, scanned in chunks to bound the temporary mask."""
    num_rows = grad_2d.size(0)
    rows_per_chunk = max(1, _ACTIVE_SCAN_CHUNK_ELEMENTS // max(1, grad_2d.size(1)))
    active = torch.empty(num_rows, dtype=torch.bool, device=grad_2d.device)
    for start in range(0, num_rows, rows_per_chunk):
        end = min(start + rows_per_chunk, num_rows)
        active[start:end] = (grad_2d[start:end] != 0).any(dim=-1)
    return active.nonzero(as_tuple=False).squeeze(-1).to(torch.int64)


def _grad_active_rows(grad: torch.Tensor, num_slots: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Active slot ids and their ``[n, slot_dim]`` gradient rows for a dense or COO gradient.

    A COO gradient (e.g. from ``F.embedding(..., sparse=True)``) is coalesced and read from its
    indices/values only: no table-wide scan or dense copy. Explicitly stored all-zero rows are
    dropped so both layouts select exactly the same slots.
    """
    if not grad.is_sparse:
        grad_2d = grad.reshape(num_slots, -1)
        ids = _active_slot_ids(grad_2d)
        return ids, grad_2d.index_select(0, ids)
    if grad.sparse_dim() != 1:
        raise ValueError(f"HostSparseAdamW expects COO gradients with sparse_dim == 1, got {grad.sparse_dim()}")
    coalesced = grad.coalesce()
    ids = coalesced.indices()[0].to(torch.int64)
    rows = coalesced.values().reshape(ids.numel(), -1)
    keep = (rows != 0).any(dim=-1)
    if not bool(keep.all()):
        ids, rows = ids[keep], rows[keep]
    return ids, rows


def _coo_rows_grad(ids: torch.Tensor, rows: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Coalesced 1-sparse-dim COO gradient holding ``rows`` at slot ``ids``."""
    values = rows.to(device=like.device, dtype=like.dtype).reshape(ids.numel(), *like.shape[1:])
    # ids are sorted unique in-range slot ids built here; skip the O(nnz) invariant re-check.
    return torch.sparse_coo_tensor(
        ids.to(like.device).unsqueeze(0), values, size=like.shape, check_invariants=False
    ).coalesce()


def _dense_grad_buffer(p: torch.Tensor) -> torch.Tensor:
    """Contiguous dense gradient for ``p`` (materializes COO / missing grads; dense fallback only)."""
    if p.grad is None:
        return torch.zeros_like(p, memory_format=torch.contiguous_format)
    if p.grad.is_sparse:
        return p.grad.to_dense()
    return p.grad if p.grad.is_contiguous() else p.grad.contiguous()


def _sparse_average_rows(
    ids: torch.Tensor,
    rows: torch.Tensor,
    counts: list[int],
    dp_group: dist.ProcessGroup,
    comm_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Average sparse rows over DP ranks by all_gathering padded (ids, rows).

    Every rank accumulates the gathered rows in rank order into an FP32 buffer over the
    sorted union of slot ids. Within one rank the ids are unique, so each accumulation is a
    plain (non-atomic) index write and all ranks produce bit-identical sums, equal to a
    single-process ``sum(g_r for r in ranks) / dp_world_size`` reference.
    """
    world_size = len(counts)
    max_count = max(counts)
    slot_dim = rows.size(1)
    local_count = ids.numel()

    ids_pad = torch.full((max_count,), -1, dtype=torch.int64, device=comm_device)
    ids_pad[:local_count] = ids.to(comm_device)
    rows_pad = torch.zeros((max_count, slot_dim), dtype=rows.dtype, device=comm_device)
    rows_pad[:local_count] = rows.to(comm_device)

    gathered_ids = _all_gather_stacked(ids_pad, dp_group, world_size)
    gathered_rows = _all_gather_stacked(rows_pad, dp_group, world_size)

    valid = [(gathered_ids[r][: counts[r]], gathered_rows[r][: counts[r]]) for r in range(world_size)]
    union_ids = torch.unique(torch.cat([rank_ids for rank_ids, _ in valid]))
    acc = torch.zeros((union_ids.numel(), slot_dim), dtype=torch.float32, device=comm_device)
    for rank_ids, rank_rows in valid:
        if rank_ids.numel():
            pos = torch.searchsorted(union_ids, rank_ids)
            acc[pos] += rank_rows.float()
    acc.div_(world_size)
    return union_ids, acc


def _dense_average_(grad: torch.Tensor, dp_group: dist.ProcessGroup, world_size: int, comm_device: torch.device):
    buf = grad if grad.device == comm_device else grad.to(comm_device)
    if "nccl" in str(dist.get_backend(dp_group)):
        dist.all_reduce(buf, op=dist.ReduceOp.AVG, group=dp_group)
    else:
        # Gloo has no AVG; ring all_reduce still hands every rank identical bits.
        dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=dp_group)
        buf.div_(world_size)
    if buf is not grad:
        grad.copy_(buf)


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------


@dataclass
class _ParamUpdate:
    """One parameter's host-side update for the current step."""

    param: torch.Tensor
    state: dict
    slot_ids: torch.Tensor  # int64, CPU (pinned when staged from CUDA)
    grads: torch.Tensor  # float32 [num_active, slot_dim], CPU
    bf16_out: torch.Tensor | None
    device_weight_buffer: torch.Tensor | None
    lr: float
    beta1: float
    beta2: float
    eps: float

    @property
    def target(self) -> torch.Tensor:
        return self.device_weight_buffer if self.device_weight_buffer is not None else self.param.data


@dataclass
class _InflightUpdate:
    updates: list[_ParamUpdate]
    d2h_done: "torch.cuda.Event | None" = None
    thread: threading.Thread | None = None
    error: BaseException | None = None
    keepalive: list[torch.Tensor] = field(default_factory=list)


class HostSparseAdamW(Optimizer):
    """Host DDR5 FP32 SparseAdamW optimizer with AVX-512 and NUMA-aware partitioning.

    Enforces weight_decay == 0.0 to prevent unhit cold slots from drifting.
    Maintains FP32 master weights, FP32 exp_avg, FP32 exp_avg_sq, and uint32 step_s.

    Data-parallel training: pass ``dp_group`` to :meth:`step` / :meth:`step_async` (or call
    :meth:`sync_sparse_gradients_across_dp`) so every DP replica applies the same averaged
    sparse gradient and stays bit-identical.

    Asynchronous updates (after ``sync_warmup_steps`` or via :meth:`step_async`): on CUDA the
    main stream records ``grad_ready_event``; a dedicated ``update_stream`` waits on it, copies
    the active gradient rows to host, a background thread runs the CPU update, and the
    write-back H2D copies are enqueued on ``update_stream`` followed by ``weights_ready_event``.
    Call :meth:`wait_for_weights` before the next forward reads the sparse table. On CPU the
    write-back is deferred to the thread that calls :meth:`wait_for_weights`/:meth:`synchronize`.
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
        dense_fallback_ratio: float = DEFAULT_DENSE_FALLBACK_RATIO,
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
        self.dense_fallback_ratio = dense_fallback_ratio
        self.num_threads = num_threads or default_num_threads(affinity_mask)
        self.sysfs_root = sysfs_root
        self.affinity_mask = affinity_mask
        self.numa_topology = get_numa_topology(sysfs_root, affinity_mask)

        self.step_count = 0
        self._c_lib = get_sparse_adamw_lib()
        self._inflight: _InflightUpdate | None = None

        # CUDA ordering primitives, created lazily on the first CUDA-resident update.
        self._cuda_device: torch.device | None = None
        self.update_stream: torch.cuda.Stream | None = None
        self.grad_ready_event: torch.cuda.Event | None = None
        self.weights_ready_event: torch.cuda.Event | None = None

        # Allocate host master states for each parameter
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                num_slots = p.size(0)
                slot_dim = p.numel() // num_slots

                state["master_weight"] = p.detach().clone().float().cpu().contiguous()
                state["exp_avg"] = torch.zeros((num_slots, slot_dim), dtype=torch.float32, device="cpu").contiguous()
                state["exp_avg_sq"] = torch.zeros(
                    (num_slots, slot_dim), dtype=torch.float32, device="cpu"
                ).contiguous()
                state["step_s"] = torch.zeros(num_slots, dtype=torch.int32, device="cpu").contiguous()

    # ------------------------------------------------------------------ moments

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

    def reset_moments(self, reset_steps: bool = True) -> None:
        """Alias of :meth:`zero_moments`; master weights are never touched."""
        self.zero_moments(reset_steps=reset_steps)

    # ------------------------------------------------------------------ sync points

    def _drain_host_side(self) -> None:
        """Join the background update and apply deferred CPU write-backs on this thread."""
        inflight, self._inflight = self._inflight, None
        if inflight is None:
            return
        if inflight.thread is not None:
            inflight.thread.join()
        if inflight.error is not None:
            raise RuntimeError("HostSparseAdamW background update failed") from inflight.error
        for update in inflight.updates:
            if not update.target.is_cuda:
                self._write_back(update)

    def wait_for_weights(self, stream: "torch.cuda.Stream | None" = None) -> None:
        """Make ``stream`` (default: current stream) wait until the sparse write-back landed.

        Call before the next forward reads the sparse table. The host blocks only until the
        CPU update has been enqueued; the H2D copies are awaited on the GPU via
        ``weights_ready_event``.
        """
        self._drain_host_side()
        if self.weights_ready_event is not None:
            wait_stream = stream if stream is not None else torch.cuda.current_stream(self._cuda_device)
            wait_stream.wait_event(self.weights_ready_event)

    def synchronize(self) -> None:
        """Block the host until every inflight update, including H2D write-back, finished."""
        self._drain_host_side()
        if self.weights_ready_event is not None:
            self.weights_ready_event.synchronize()

    # ------------------------------------------------------------------ DP sync

    def sync_sparse_gradients_across_dp(
        self,
        dp_group: dist.ProcessGroup | None,
        dense_fallback_ratio: float = DEFAULT_DENSE_FALLBACK_RATIO,
    ) -> list[str]:
        """Average every parameter's ``p.grad`` (dense or 1-sparse-dim COO) across ``dp_group``.

        Returns one mode per parameter (``"sparse"``, ``"dense"`` or ``"idle"``); an empty
        list means the call was a zero-cost pass-through (``dp_group`` is None or size 1).

        Per parameter, ranks all_gather their active-row counts and gradient layout. If the
        padded gather volume ``max_count * dp_world_size`` is below
        ``dense_fallback_ratio * num_slots``, only the active slot ids and rows travel
        (``"sparse"``); otherwise the gradient is all_reduced densely (``"dense"``). Both paths
        leave all ranks with bit-identical gradients. When any rank holds a COO gradient the
        result is written back as a coalesced COO tensor over the active rows, so tables
        trained with ``F.embedding(..., sparse=True)`` never materialize a dense gradient
        outside the dense fallback. A parameter without ``p.grad`` contributes zero rows and
        still joins every collective, so mismatched ``grad is None`` cannot deadlock.
        """
        dp_world_size = _dp_world_size(dp_group)
        if dp_world_size <= 1:
            return []
        comm_device = _comm_device(dp_group)
        params = [p for group in self.param_groups for p in group["params"]]
        with torch.no_grad():
            local_rows = [None if p.grad is None else _grad_active_rows(p.grad.detach(), p.size(0)) for p in params]
            local_info = torch.tensor(
                [
                    [0 if rows is None else rows[0].numel(), int(p.grad is not None and p.grad.is_sparse)]
                    for p, rows in zip(params, local_rows, strict=True)
                ],
                dtype=torch.int64,
                device=comm_device,
            ).reshape(len(params), 2)
            info = torch.stack(_all_gather_stacked(local_info, dp_group, dp_world_size)).cpu()
            return [
                self._sync_param_grad(
                    p,
                    local_rows[idx],
                    counts=info[:, idx, 0].tolist(),
                    as_coo=bool(info[:, idx, 1].any()),
                    dp_group=dp_group,
                    comm_device=comm_device,
                    dense_fallback_ratio=dense_fallback_ratio,
                )
                for idx, p in enumerate(params)
            ]

    def _sync_param_grad(
        self,
        p: torch.Tensor,
        local_rows: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        counts: list[int],
        as_coo: bool,
        dp_group: dist.ProcessGroup,
        comm_device: torch.device,
        dense_fallback_ratio: float,
    ) -> str:
        max_count = max(counts)
        if max_count == 0:
            return "idle"
        num_slots = p.size(0)
        world_size = len(counts)

        if max_count * world_size >= dense_fallback_ratio * num_slots:
            dense = _dense_grad_buffer(p)
            _dense_average_(dense, dp_group, world_size, comm_device)
            p.grad = _coo_rows_grad(*_grad_active_rows(dense, num_slots), like=p) if as_coo else dense
            return "dense"

        if local_rows is None:
            slot_dim = p.numel() // num_slots
            local_rows = (
                torch.empty(0, dtype=torch.int64, device=p.device),
                torch.empty((0, slot_dim), dtype=p.dtype, device=p.device),
            )
        union_ids, avg_rows = _sparse_average_rows(*local_rows, counts, dp_group, comm_device)
        if as_coo:
            p.grad = _coo_rows_grad(union_ids, avg_rows, like=p)
        else:
            grad = _dense_grad_buffer(p)
            # Rows outside the local active set are already zero; the union covers the local set.
            grad_2d = grad.view(num_slots, -1)
            grad_2d.index_copy_(
                0, union_ids.to(grad_2d.device), avg_rows.to(device=grad_2d.device, dtype=grad_2d.dtype)
            )
            p.grad = grad
        return "sparse"

    def _sync_explicit_rows(
        self, ids: torch.Tensor, grads: torch.Tensor, dp_group: dist.ProcessGroup | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dp_world_size = _dp_world_size(dp_group)
        if dp_world_size <= 1:
            return ids, grads
        comm_device = _comm_device(dp_group)
        local_count = torch.tensor([ids.numel()], dtype=torch.int64, device=comm_device)
        counts = [int(c.item()) for c in _all_gather_stacked(local_count, dp_group, dp_world_size)]
        if max(counts) == 0:
            return ids, grads
        grads_2d = grads.reshape(ids.numel(), -1)
        return _sparse_average_rows(ids, grads_2d, counts, dp_group, comm_device)

    # ------------------------------------------------------------------ step

    def step(
        self,
        active_slot_ids: torch.Tensor | list[int] | None = None,
        active_grads: torch.Tensor | None = None,
        device_weight_buffer: torch.Tensor | None = None,
        closure=None,
        dp_group: dist.ProcessGroup | None = None,
        dense_fallback_ratio: float | None = None,
    ):
        """Execute a step of SparseAdamW.

        If active_slot_ids and active_grads are provided, directly updates those active slots.
        Otherwise, scans parameters for active gradient rows. With ``dp_group`` the gradients
        are first averaged across data-parallel replicas. The first ``sync_warmup_steps`` steps
        complete before returning; later steps run asynchronously (see :meth:`wait_for_weights`).
        """
        loss = closure() if closure is not None else None
        self._step(
            active_slot_ids,
            active_grads,
            device_weight_buffer,
            dp_group=dp_group,
            dense_fallback_ratio=dense_fallback_ratio,
            run_async=self.step_count >= self.sync_warmup_steps,
        )
        return loss

    def step_async(
        self,
        active_slot_ids: torch.Tensor | list[int] | None = None,
        active_grads: torch.Tensor | None = None,
        device_weight_buffer: torch.Tensor | None = None,
        dp_group: dist.ProcessGroup | None = None,
        dense_fallback_ratio: float | None = None,
    ) -> None:
        """Like :meth:`step` but always asynchronous; call :meth:`wait_for_weights` before forward."""
        self._step(
            active_slot_ids,
            active_grads,
            device_weight_buffer,
            dp_group=dp_group,
            dense_fallback_ratio=dense_fallback_ratio,
            run_async=True,
        )

    def _step(
        self,
        active_slot_ids,
        active_grads,
        device_weight_buffer,
        *,
        dp_group: dist.ProcessGroup | None,
        dense_fallback_ratio: float | None,
        run_async: bool,
    ) -> None:
        # Previous update must have finished on the host and be ordered before this step's
        # stream work (its write-back and this step's grads touch the same rows).
        self.wait_for_weights()
        ratio = self.dense_fallback_ratio if dense_fallback_ratio is None else dense_fallback_ratio
        with torch.no_grad():
            if active_slot_ids is not None and active_grads is not None:
                rows = self._explicit_active_rows(active_slot_ids, active_grads, dp_group)
            else:
                self.sync_sparse_gradients_across_dp(dp_group, ratio)
                rows = self._scan_active_rows()
            updates, staged_on_cuda = self._stage_updates(rows, device_weight_buffer)
        self.step_count += 1
        if not updates:
            return

        inflight = _InflightUpdate(updates=updates)
        if staged_on_cuda:
            inflight.d2h_done = torch.cuda.Event()
            inflight.d2h_done.record(self.update_stream)
        self._inflight = inflight
        if run_async:
            inflight.thread = threading.Thread(target=self._run_inflight, args=(inflight,), daemon=True)
            inflight.thread.start()
        else:
            self._run_inflight(inflight)
            self.synchronize()

    def _explicit_active_rows(self, active_slot_ids, active_grads, dp_group) -> list[tuple]:
        if isinstance(active_slot_ids, list):
            ids = torch.tensor(active_slot_ids, dtype=torch.int64)
        else:
            ids = active_slot_ids.detach().to(torch.int64)
        ids, grads = self._sync_explicit_rows(ids, active_grads.detach(), dp_group)
        return [(p, group, ids, grads) for group in self.param_groups for p in group["params"]]

    def _scan_active_rows(self) -> list[tuple]:
        rows = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                ids, grads = _grad_active_rows(p.grad.detach(), p.size(0))
                rows.append((p, group, ids, grads))
        return rows

    def _stage_updates(
        self, rows: list[tuple], device_weight_buffer: torch.Tensor | None
    ) -> tuple[list[_ParamUpdate], bool]:
        """Snapshot active rows to host-owned buffers so callers may free/zero grads right away.

        CUDA rows are copied on ``update_stream`` after it waits for ``grad_ready_event``.
        """
        cuda_device = _first_cuda_device(
            [t for p, _, ids, grads in rows for t in (p, ids, grads)] + [device_weight_buffer]
        )
        if cuda_device is not None:
            self._record_grad_ready(cuda_device)

        updates = []
        for p, group, ids, grads in rows:
            if ids.numel() == 0:
                continue
            slot_dim = p.numel() // p.size(0)
            if ids.is_cuda or grads.is_cuda:
                ids_host, grads_host = self._copy_rows_d2h(ids, grads.reshape(ids.numel(), slot_dim))
            else:
                ids_host = ids.to(torch.int64, copy=True).contiguous()
                grads_host = grads.reshape(ids.numel(), slot_dim).to(torch.float32, copy=True).contiguous()
            beta1, beta2 = group["betas"]
            updates.append(
                _ParamUpdate(
                    param=p,
                    state=self.state[p],
                    slot_ids=ids_host,
                    grads=grads_host,
                    bf16_out=(
                        torch.empty((ids.numel(), slot_dim), dtype=torch.uint16)
                        if device_weight_buffer is not None
                        else None
                    ),
                    device_weight_buffer=device_weight_buffer,
                    lr=group["lr"],
                    beta1=beta1,
                    beta2=beta2,
                    eps=group["eps"],
                )
            )
        return updates, cuda_device is not None

    def _ensure_cuda_primitives(self, device: torch.device) -> None:
        if self.update_stream is None:
            self._cuda_device = device
            with torch.cuda.device(device):
                self.update_stream = torch.cuda.Stream()
                self.grad_ready_event = torch.cuda.Event()
                self.weights_ready_event = torch.cuda.Event()
        elif device != self._cuda_device:
            raise RuntimeError(
                f"HostSparseAdamW supports one CUDA device per rank, got {device} and {self._cuda_device}"
            )

    def _record_grad_ready(self, device: torch.device) -> None:
        self._ensure_cuda_primitives(device)
        self.grad_ready_event.record(torch.cuda.current_stream(device))
        self.update_stream.wait_event(self.grad_ready_event)

    def _copy_rows_d2h(self, ids: torch.Tensor, grads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ids_host = torch.empty(ids.shape, dtype=torch.int64, pin_memory=True)
        grads_host = torch.empty(grads.shape, dtype=torch.float32, pin_memory=True)
        with torch.cuda.stream(self.update_stream):
            for src in (ids, grads):
                if src.is_cuda:
                    src.record_stream(self.update_stream)
            ids_host.copy_(ids, non_blocking=True)
            grads_host.copy_(grads.float() if grads.is_cuda else grads, non_blocking=True)
        return ids_host, grads_host

    def _run_inflight(self, inflight: _InflightUpdate) -> None:
        """Host update plus CUDA write-back; runs on the background thread in async mode."""
        try:
            if inflight.d2h_done is not None:
                inflight.d2h_done.synchronize()
            for update in inflight.updates:
                self._apply_kernel(update)
            cuda_updates = [u for u in inflight.updates if u.target.is_cuda]
            if cuda_updates:
                self._ensure_cuda_primitives(cuda_updates[0].target.device)
                with torch.cuda.device(self._cuda_device), torch.cuda.stream(self.update_stream):
                    for update in cuda_updates:
                        inflight.keepalive.extend(self._write_back(update))
                    self.weights_ready_event.record(self.update_stream)
        except BaseException as exc:  # surfaced on the next sync point
            inflight.error = exc

    def _apply_kernel(self, update: _ParamUpdate) -> None:
        state = update.state
        bf16_ptr = (
            ctypes.cast(update.bf16_out.data_ptr(), ctypes.POINTER(ctypes.c_uint16))
            if update.bf16_out is not None
            else None
        )
        self._c_lib.sparse_adamw_update(
            ctypes.cast(state["master_weight"].data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(state["exp_avg"].data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(state["exp_avg_sq"].data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(state["step_s"].data_ptr(), ctypes.POINTER(ctypes.c_uint32)),
            ctypes.cast(update.grads.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(update.slot_ids.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
            update.slot_ids.numel(),
            update.grads.size(1),
            update.lr,
            update.beta1,
            update.beta2,
            update.eps,
            bf16_ptr,
            1 if update.slot_ids.numel() < SINGLE_THREAD_ACTIVE_ROWS else self.num_threads,
        )

    def _write_back(self, update: _ParamUpdate) -> list[torch.Tensor]:
        """Copy updated active rows into the device buffer (BF16) or the parameter.

        On CUDA this must run inside ``update_stream``; returns host tensors that must outlive
        the enqueued H2D copies.
        """
        target = update.target
        num_active = update.slot_ids.numel()
        if update.bf16_out is not None:
            values = update.bf16_out.view(torch.bfloat16)
        else:
            values = update.state["master_weight"].reshape(update.param.size(0), -1)[update.slot_ids]
        values = values.reshape(num_active, -1).to(target.dtype)
        target_2d = target.view(target.size(0), -1)
        if not target.is_cuda:
            target_2d[update.slot_ids] = values
            return []
        host_values = values.pin_memory()
        ids_dev = update.slot_ids.to(target.device, non_blocking=True)
        target_2d[ids_dev] = host_values.to(target.device, non_blocking=True)
        return [host_values, update.slot_ids]

    # ------------------------------------------------------------------ state dict

    def state_dict(self) -> dict:
        self.synchronize()
        state_dict = super().state_dict()
        state_dict[_STEP_COUNT_KEY] = self.step_count
        return state_dict

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore the param groups through the base class and the host states in place, on the host.

        The base class moves every state tensor to its parameter's device and casts it to the parameter's dtype:
        handed the host states it would put FP32 master weights and both moments of the whole table on the GPU at
        once (an out-of-memory error on resume) and turn the integer ``step_s`` into BF16. It therefore gets the
        param groups only. Each saved host tensor is checked against the buffer this optimizer already holds and
        copied into it, so the host memory keeps its placement.
        """
        self.synchronize()
        saved_state = state_dict["state"]
        params = [p for group in self.param_groups for p in group["params"]]
        host_states = [self.state[p] for p in params]
        checked = [
            None if saved_state.get(idx) is None else _checked_host_state(idx, saved_state[idx], host)
            for idx, host in enumerate(host_states)
        ]
        super().load_state_dict({"param_groups": state_dict["param_groups"], "state": {}})
        for p, host, saved in zip(params, host_states, checked, strict=True):
            self.state[p] = host  # the base class replaced ``self.state`` with an empty one
            for key, tensor in (saved or {}).items():
                host[key].copy_(tensor.reshape(host[key].shape))
        self.step_count = int(state_dict.get(_STEP_COUNT_KEY, self.step_count))


def _checked_host_state(idx: int, saved: dict, host: dict) -> dict[str, torch.Tensor]:
    """The saved host tensors of parameter ``idx``, after checking each is present and the size of the buffer it
    goes into. Nothing has been modified when this raises."""
    tensors = {}
    for key in (*_HOST_FP32_STATE_KEYS, "step_s"):
        if key not in saved:
            raise ValueError(f"HostSparseAdamW state of parameter {idx} has no {key!r}")
        tensor = saved[key].detach()
        if tensor.numel() != host[key].numel():
            raise ValueError(
                f"HostSparseAdamW state of parameter {idx}: saved {key} has shape {tuple(tensor.shape)}, this "
                f"optimizer's is {tuple(host[key].shape)}"
            )
        if key == "step_s" and (tensor.is_floating_point() or tensor.is_complex()):
            raise ValueError(f"HostSparseAdamW state of parameter {idx}: step_s must be an integer tensor")
        tensors[key] = tensor
    return tensors
