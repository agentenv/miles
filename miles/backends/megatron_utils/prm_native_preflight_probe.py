"""SSH probe of the pure-Miles PRM-V6 preflight: script, text parsers, node records.

One read-only bash script per host (``nvidia-smi``, ``nvidia-smi topo -m``, ``ibstat`` /
``ibv_devinfo -v``, ``df``, cgroup / ``/proc`` files and the host GPU stack commands of
:mod:`miles.backends.megatron_utils.prm_native_preflight_host_stack`), run over concurrent
SSH; :func:`parse_node_probe_output` turns its recorded text into a node record. Standard
library only (PyYAML lazily, for a YAML snapshot). The hardware floors are those of
``yeto/prm_v6/cluster_preflight.py``. CUDA / NVIDIA hosts only.

Host memory: every node record also carries ``host_optimizer_bill``, the HostSparseAdamW host state one node
holds for the production model on a cluster of the probed size, under the EDP ZeRO-1 slot ownership the trainer
uses (``sharding.estimate_host_optimizer_bytes`` with ``edp_world_size`` = the cluster's EDP; a torch-less head
node computes the same integer with the standard-library mirror below). On a production-size cluster a node
whose memory cannot hold that bill plus :data:`HOST_MEMORY_HEADROOM_GIB` is a probe failure, so the static
floor (:data:`MIN_HOST_MEMORY_GIB`) and the real requirement cannot drift apart unnoticed.
"""

from __future__ import annotations

import ipaddress
import json
import re
import shlex
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from miles.backends.megatron_utils.prm_native_plan import LaunchConfigError, derive_parallel_topology
from miles.backends.megatron_utils.prm_native_preflight_host_stack import (
    DEFAULT_CONTAINER_RUNTIME,
    host_stack_sections,
    parse_host_stack,
)

# Hardware floors: identical to yeto/prm_v6/cluster_preflight.py
DEFAULT_PRODUCTION_NODES = 24  # 24 x 8 B200 = 192 GPUs
EXPECTED_GPUS_PER_NODE = 8
EXPECTED_IB_HCAS_PER_NODE = 8
MIN_IB_RATE_GBPS = 400.0
DEFAULT_NVME_DIR = "/tmp/data"
DEFAULT_SHARED_DIR = "/workspace"
MIN_TMP_DATA_FREE_GIB = 1800.0
MIN_WORKSPACE_FREE_GIB = 1000.0
MIN_SHM_SIZE_GIB = 32.0
MIN_GPU_MEMORY_GIB = 175.0
MIN_HOST_MEMORY_GIB = 1536.0
MIN_MEMLOCK_BYTES = 64 * (1024**3)
DEFAULT_GPU_MODEL = "B200"

# The production PRM-V6 model whose host optimizer state the memory floor has to hold (Kimi-K3.1: one wave of
# 64 banks, 194 x 194 slots, hidden 7168, 16 mounted layers).
PRM_BANKS_PER_WAVE = 64
PRM_SLOTS_PER_BANK = 194 * 194
PRM_HIDDEN_SIZE = 7168
PRM_NUM_MOUNT_LAYERS = 16
# Host memory a node needs beyond the optimizer state: 8 trainer processes, pinned staging buffers, page cache.
HOST_MEMORY_HEADROOM_GIB = 256.0

SSH_OPTIONS = (
    "-T",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=20",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=3",
)
DEFAULT_SSH_TIMEOUT_S = 120.0
DEFAULT_MAX_PARALLEL = 32
SECTION_TIMEOUT_S = 30
GPU_QUERY = "index,name,memory.total"
TOPO_RANK = {"PIX": 0, "PXB": 1, "PHB": 2, "NODE": 3, "SYS": 4}
RAW_SUFFIX = ".probe.txt"
# Same markers as yeto's probe, so a recorded probe replays through either preflight.
SECTION = "@@yeto-section"
RC = "@@yeto-rc"


@dataclass(frozen=True)
class PreflightThresholds:
    """Every hardware floor of the preflight (the CLI flags map 1:1 here)."""

    gpus_per_node: int = EXPECTED_GPUS_PER_NODE
    ib_hcas_per_node: int = EXPECTED_IB_HCAS_PER_NODE
    min_ib_rate_gbps: float = MIN_IB_RATE_GBPS
    nvme_dir: str = DEFAULT_NVME_DIR
    min_nvme_free_gib: float = MIN_TMP_DATA_FREE_GIB
    shared_dir: str = DEFAULT_SHARED_DIR
    min_shared_free_gib: float = MIN_WORKSPACE_FREE_GIB
    min_shm_gib: float = MIN_SHM_SIZE_GIB
    min_gpu_memory_gib: float = MIN_GPU_MEMORY_GIB
    min_host_memory_gib: float = MIN_HOST_MEMORY_GIB
    min_memlock_bytes: int = MIN_MEMLOCK_BYTES

    def __post_init__(self) -> None:
        if self.gpus_per_node < 1 or self.ib_hcas_per_node < 1:
            raise ValueError("gpus_per_node and ib_hcas_per_node must be >= 1")


DEFAULT_THRESHOLDS = PreflightThresholds()


# ----------------------------------------------------------------------------- host optimizer memory bill


def _estimate_host_optimizer_bytes_stdlib(
    *, banks_per_node: int, slots_per_bank: int, hidden_size: int, num_mount_layers: int, edp_world_size: int,
    stripe_width: int,
) -> int:  # fmt: skip
    """``sharding.estimate_host_optimizer_bytes`` without torch (a test pins the two to the same integers):
    the replica that owns the most slot rows keeps three FP32 tensors and an int32 step count per row, for
    two tables per bank, ``banks_per_node`` banks and ``num_mount_layers`` layers."""
    bytes_per_row = 3 * hidden_size * 4 + 4

    def owned_rows(edp_rank: int) -> int:
        owned = 0
        for stripe_rank in range(stripe_width):
            local_slots = len(range(stripe_rank, slots_per_bank, stripe_width))
            owned += local_slots * (edp_rank + 1) // edp_world_size - local_slots * edp_rank // edp_world_size
        return owned

    worst_rows = max(owned_rows(edp_rank) for edp_rank in range(edp_world_size))
    return worst_rows * bytes_per_row * 2 * banks_per_node * num_mount_layers


def estimate_host_optimizer_bytes(**layout: int) -> int:
    """Host optimizer bytes of one EDP replica on one node, from the trainer's own estimator when torch is
    importable (the owner of the rule), else from the standard-library mirror."""
    try:
        from miles_plugins.models.kimi_k3.prm_v6.sharding import (  # noqa: PLC0415 - needs torch; optional here
            estimate_host_optimizer_bytes as owner_estimate,
        )
    except ImportError:
        return _estimate_host_optimizer_bytes_stdlib(**layout)
    return owner_estimate(**layout)


def host_optimizer_bill(
    num_nodes: int,
    gpus_per_node: int = EXPECTED_GPUS_PER_NODE,
    *,
    zero1: bool = True,
    banks_per_wave: int = PRM_BANKS_PER_WAVE,
    slots_per_bank: int = PRM_SLOTS_PER_BANK,
    hidden_size: int = PRM_HIDDEN_SIZE,
    num_mount_layers: int = PRM_NUM_MOUNT_LAYERS,
) -> dict[str, Any] | None:
    """What HostSparseAdamW keeps in one node's RAM on a ``num_nodes`` x ``gpus_per_node`` cluster.

    The topology is the launcher's (``derive_parallel_topology``). The banks of a wave are spread over the
    nodes of one expert-parallel group, and under EDP ZeRO-1 every expert-DP replica keeps the state of its own
    slot rows only: 24 x 8 (EP 32, EDP 6) bills 0.28 TB per node, against 1.66 TB with ``zero1=False`` (every
    replica holding all rows), which no 1536 GiB node holds. A node that hosts several replicas (a single node)
    pays for each. None when the shape has no PRM-V6 topology.
    """
    try:
        topo = derive_parallel_topology(num_nodes, gpus_per_node)
    except LaunchConfigError:
        return None
    nodes_per_ep_group = max(1, topo.ep // gpus_per_node)
    replicas_per_node = max(1, gpus_per_node // topo.ep) if zero1 else 1
    edp_world_size = topo.edp if zero1 else 1
    bill_bytes = replicas_per_node * estimate_host_optimizer_bytes(
        banks_per_node=-(-banks_per_wave // nodes_per_ep_group),
        slots_per_bank=slots_per_bank,
        hidden_size=hidden_size,
        num_mount_layers=num_mount_layers,
        edp_world_size=edp_world_size,
        stripe_width=min(gpus_per_node, topo.ep),
    )
    bill_gib = bill_bytes / float(1024**3)
    return {
        "num_nodes": num_nodes,
        "ep": topo.ep,
        "edp": topo.edp,
        "edp_world_size": edp_world_size,
        "zero1": zero1,
        "host_optimizer_bytes": bill_bytes,
        "host_optimizer_gib": bill_gib,
        "required_host_memory_gib": bill_gib + HOST_MEMORY_HEADROOM_GIB,
    }


def annotate_host_memory_bill(
    nodes: list[dict[str, Any]], thresholds: PreflightThresholds = DEFAULT_THRESHOLDS
) -> list[dict[str, Any]]:
    """Add ``host_optimizer_bill`` to every node record of one cluster and return the records.

    On a cluster of at least :data:`DEFAULT_PRODUCTION_NODES` nodes (where the production model runs) a node
    whose host memory is below the bill plus headroom gets a ``probe_failures`` entry; on a smaller cluster,
    which trains a cut-down model, the bill is information only (``enforced`` False).
    """
    bill = host_optimizer_bill(len(nodes), thresholds.gpus_per_node)
    if bill is None:
        return nodes
    enforced = len(nodes) >= DEFAULT_PRODUCTION_NODES
    for node in nodes:
        node["host_optimizer_bill"] = {**bill, "enforced": enforced}
        host_memory = node.get("cgroup_memory_max_gib")
        if enforced and host_memory and float(host_memory) < bill["required_host_memory_gib"]:
            node.setdefault("probe_failures", []).append(
                f"Node {node.get('name')}: host memory {float(host_memory):.1f} GiB cannot hold the "
                f"HostSparseAdamW state of EDP={bill['edp']} ZeRO-1 ({bill['host_optimizer_gib']:.1f} GiB) plus "
                f"{HOST_MEMORY_HEADROOM_GIB:.0f} GiB headroom"
            )
    return nodes


@dataclass(frozen=True)
class IBHCAStatus:
    """InfiniBand HCA state and rate."""

    name: str
    state: str  # e.g. "ACTIVE", "DOWN"
    rate_gbps: float  # e.g. 400.0, 100.0
    port: int = 1
    is_ethernet: bool = False
    physical_state: str = ""  # e.g. "LinkUp", "Polling", "Disabled"

    def meets(self, min_rate_gbps: float) -> bool:
        return self.state.upper() == "ACTIVE" and self.rate_gbps >= min_rate_gbps and not self.is_ethernet

    @property
    def is_active_400g_ndr(self) -> bool:
        return self.meets(MIN_IB_RATE_GBPS)


@dataclass(frozen=True)
class GPUTopoAffinity:
    """GPU to HCA topology affinity from ``nvidia-smi topo -m``."""

    gpu_index: int
    hca_name: str
    topo_relation: str  # e.g. "PIX", "PHB", "SYS", "NODE"

    @property
    def is_pix(self) -> bool:
        return self.topo_relation.upper() == "PIX"


@dataclass(frozen=True)
class GPUInfo:
    """One GPU of ``nvidia-smi --query-gpu``."""

    index: int
    name: str
    memory_gib: float


def _hca_status(r: Mapping[str, Any] | IBHCAStatus) -> IBHCAStatus:
    if isinstance(r, IBHCAStatus):
        return r
    return IBHCAStatus(
        name=str(r.get("name")),
        state=str(r.get("state", "UNKNOWN")).upper(),
        rate_gbps=float(r.get("rate_gbps") or 0.0),
        port=int(r.get("port", 1)),
        is_ethernet=bool(r.get("is_ethernet", False)),
        physical_state=str(r.get("physical_state", "") or ""),
    )


# ----------------------------------------------------------------------------- text parsers


@dataclass(frozen=True)
class Section:
    rc: int | None
    text: str


def parse_sections(text: str) -> dict[str, Section]:
    """Output of the probe script by section name."""
    out: dict[str, Section] = {}
    name, lines = None, []
    for line in (text or "").splitlines():
        if line.startswith(SECTION + " "):
            if name is not None:
                out[name] = Section(None, "\n".join(lines))
            name, lines = line[len(SECTION) + 1 :].strip(), []
        elif line.startswith(RC + " ") and name is not None:
            try:
                rc = int(line[len(RC) + 1 :].strip())
            except ValueError:
                rc = None
            out[name] = Section(rc, "\n".join(lines))
            name, lines = None, []
        elif name is not None:
            lines.append(line)
    if name is not None:
        out[name] = Section(None, "\n".join(lines))
    return out


def section_ok(sec: Section | None) -> bool:
    return sec is not None and sec.rc == 0


def probe_script(sections: Sequence[tuple[str, str]]) -> str:
    """Bash that runs every ``(name, command)`` and marks its output and exit code."""
    body = []
    for name, command in sections:
        body.append(f"echo '{SECTION} {name}'\n( {command}\n) 2>&1 < /dev/null\necho \"{RC} $?\"\n")
    return "".join(body)


@dataclass
class IbPort:
    ca: str
    port: int
    state: str  # Active / Down / Init / Armed / Polling
    physical: str = ""
    rate_gbps: float | None = None
    link_layer: str = ""  # InfiniBand / Ethernet
    firmware: str = ""
    active_mtu: int | None = None


def parse_ibstat(text: str) -> list[IbPort]:
    ports: list[IbPort] = []
    ca, fw, cur = None, "", None
    for raw in text.splitlines():
        line = raw.strip()
        m = re.match(r"CA '([^']+)'", line)
        if m:
            ca, fw, cur = m.group(1), "", None
            continue
        m = re.match(r"Port (\d+):$", line)
        if m and ca:
            cur = IbPort(ca=ca, port=int(m.group(1)), state="", firmware=fw)
            ports.append(cur)
            continue
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "firmware version":
            fw = value
        if cur is None:
            continue
        if key == "state":
            cur.state = value
        elif key == "physical state":
            cur.physical = value
        elif key == "rate":
            try:
                cur.rate_gbps = float(value.split()[0])
            except (ValueError, IndexError):
                pass
        elif key == "link layer":
            cur.link_layer = value
    return ports


_SPEED = re.compile(r"([\d.]+)\s*Gbps")
_WIDTH = re.compile(r"(\d+)X")


def parse_ibv_devinfo(text: str) -> list[IbPort]:
    ports: list[IbPort] = []
    ca, fw, cur = None, "", None
    width = speed = None

    def close() -> None:
        if cur is not None and width and speed and cur.rate_gbps is None:
            cur.rate_gbps = width * speed

    for raw in text.splitlines():
        line = raw.strip()
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "hca_id":
            close()
            ca, fw, cur, width, speed = value, "", None, None, None
        elif key == "fw_ver":
            fw = value
        elif key == "port" and ca:
            close()
            width = speed = None
            cur = IbPort(ca=ca, port=int(value.split()[0]), state="", firmware=fw)
            ports.append(cur)
        elif cur is None:
            continue
        elif key == "state":
            word = value.split()[0] if value else ""
            cur.state = {
                "PORT_ACTIVE": "Active",
                "PORT_DOWN": "Down",
                "PORT_INIT": "Initializing",
                "PORT_ARMED": "Armed",
            }.get(word, word)
        elif key == "link_layer":
            cur.link_layer = value
        elif key == "active_mtu":
            try:
                cur.active_mtu = int(value.split()[0])
            except (ValueError, IndexError):
                pass
        elif key == "active_width":
            m = _WIDTH.search(value)
            width = int(m.group(1)) if m else None
        elif key == "active_speed":
            m = _SPEED.search(value)
            speed = float(m.group(1)) if m else None
    close()
    return ports


def natural_order(ports: Iterable[IbPort]) -> list[IbPort]:
    return sorted(ports, key=lambda p: _natural_key(p.ca) + [p.port])


def ports_of(sections: Mapping[str, Section]) -> list[IbPort]:
    """The IB / RoCE ports of a probe: ``ibstat`` (MTU from ``ibv_devinfo``); else ``ibv_devinfo``."""
    ibstat = parse_ibstat(sections["ibstat"].text) if section_ok(sections.get("ibstat")) else []
    devinfo = parse_ibv_devinfo(sections["ibv_devinfo"].text) if section_ok(sections.get("ibv_devinfo")) else []
    if not ibstat:
        return devinfo
    mtu = {(p.ca, p.port): p.active_mtu for p in devinfo}
    for p in ibstat:
        p.active_mtu = p.active_mtu or mtu.get((p.ca, p.port))
    return ibstat


def _natural_key(name: str) -> list[Any]:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def _safe_file(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._@-]", "_", name)


def parse_topo_matrix(text: str) -> dict[int, dict[str, str]]:
    """``{gpu_index: {hca_name: relation}}`` of ``nvidia-smi topo -m`` (NIC legend resolved)."""
    header: list[str] | None = None
    link: dict[tuple[str, str], str] = {}
    names: dict[str, str] = {}
    for line in text.splitlines():
        legend = re.match(r"\s*(NIC\d+)\s*:\s*(\S+)\s*$", line)
        if legend:
            names[legend.group(1)] = legend.group(2)
            continue
        if header is None:
            tokens = line.split()
            if tokens and tokens[0] == "GPU0":
                header = [t for t in tokens if re.fullmatch(r"(GPU|NIC)\d+", t)]
            continue
        tokens = line.split()
        if not tokens or not re.fullmatch(r"(GPU|NIC)\d+", tokens[0]) or tokens[0] in {r for r, _ in link}:
            continue
        for col, value in zip(header, tokens[1 : 1 + len(header)], strict=False):
            link[(tokens[0], col)] = value
    header = header or []
    gpus = [h for h in header if h.startswith("GPU")]
    nics = [h for h in header if h.startswith("NIC")]
    return {int(g[3:]): {names.get(n, n): link.get((g, n), "?").upper() for n in nics} for g in gpus}


def derive_topo_affinity(
    matrix: Mapping[int, Mapping[str, str]],
    hcas: Sequence[IBHCAStatus],
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> list[dict[str, Any]]:
    """One affinity record per GPU: its PIX InfiniBand HCA.

    Several PIX candidates: the healthy one (several healthy ones are all kept, which
    the 1:1 check fails); no healthy one: the first PIX one (its failure then names the
    GPU); no PIX one: the nearest InfiniBand HCA with its relation (a non-PIX failure).
    """
    ib = {h.name: h for h in hcas if not h.is_ethernet}

    def relations(gpu: int) -> dict[str, str]:
        # topo names the CA (mlx5_0); a multi-port CA's records are mlx5_0:1, mlx5_0:2
        return {h: matrix[gpu][h.split(":", 1)[0]] for h in ib if h.split(":", 1)[0] in matrix[gpu]}

    pix_owned = {h for g in matrix for h, r in relations(g).items() if r == "PIX"}
    records: list[dict[str, Any]] = []
    for gpu in sorted(matrix):
        rel = relations(gpu)
        pix = sorted((h for h, r in rel.items() if r == "PIX"), key=_natural_key)
        healthy = [h for h in pix if ib[h].meets(thresholds.min_ib_rate_gbps)]
        if healthy:
            chosen = [(h, "PIX") for h in healthy]
        elif pix:
            chosen = [(pix[0], "PIX")]
        elif rel:
            near = min(rel, key=lambda h: (TOPO_RANK.get(rel[h], 9), h in pix_owned, _natural_key(h)))
            chosen = [(near, rel[near])]
        else:
            chosen = []
        records += [{"gpu_index": gpu, "hca_name": h, "topo_relation": r} for h, r in chosen]
    return records


def _hca_records(ports: Sequence[IbPort]) -> list[dict[str, Any]]:
    multi = {p.ca for p in ports if sum(q.ca == p.ca for q in ports) > 1}
    out = []
    for p in natural_order(ports):
        out.append(
            {
                # a multi-port CA is addressed port by port (NCCL_IB_HCA=mlx5_0:1)
                "name": f"{p.ca}:{p.port}" if p.ca in multi else p.ca,
                "state": (p.state or "UNKNOWN").upper(),
                "rate_gbps": float(p.rate_gbps or 0.0),
                "port": p.port,
                "is_ethernet": p.link_layer.lower() == "ethernet",
                "physical_state": p.physical,
            }
        )
    return out


_DF = re.compile(r"^(.*?)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)%\s+(.+)$")


def _df_line(text: str) -> tuple[int, int, str] | None:
    """``(size_bytes, avail_bytes, mount)`` of ``df -B1 -P``."""
    for line in reversed(text.splitlines()):
        m = _DF.match(line.strip())
        if m:
            return int(m.group(2)), int(m.group(4)), m.group(6)
    return None


def parse_node_ip(text: str) -> str:
    """First non-loopback, non-link-local IPv4 of ``hostname -I`` (or ``ip -4 -o addr``) output."""
    for token in re.split(r"[\s/]+", text or ""):
        try:
            addr = ipaddress.ip_address(token)
        except ValueError:
            continue
        if addr.version == 4 and not (addr.is_loopback or addr.is_link_local or addr.is_unspecified):
            return str(addr)
    return ""


def _tail(text: str, n: int = 160) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else "..." + t[-n:]


def parse_gpu_query(text: str) -> list[GPUInfo]:
    out = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        try:
            mem_mib = float(parts[-1])
        except ValueError:
            continue
        out.append(GPUInfo(index=int(parts[0]), name=",".join(parts[1:-1]), memory_gib=mem_mib / 1024.0))
    return out


# ----------------------------------------------------------------------------- probe script


def probe_sections(
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
    container_runtime: str = DEFAULT_CONTAINER_RUNTIME,
) -> list[tuple[str, str]]:
    """The read-only ``(section, command)`` pairs of one node's probe."""
    nvme, shared = shlex.quote(thresholds.nvme_dir), shlex.quote(thresholds.shared_dir)
    return [
        ("gpu", f"$T nvidia-smi --query-gpu={GPU_QUERY} --format=csv,noheader,nounits"),
        ("topo", "$T nvidia-smi topo -m"),
        ("ibstat", "$T ibstat"),
        ("ibv_devinfo", "$T ibv_devinfo -v"),
        ("df_nvme", f"$T df -B1 -P {nvme}"),
        ("df_shared", f"$T df -B1 -P {shared}"),
        ("df_shm", "$T df -B1 -P /dev/shm"),
        ("cgroup_mem", "cat /sys/fs/cgroup/memory.max"),
        ("meminfo", "grep -E '^MemTotal:' /proc/meminfo"),
        ("memlock", "ulimit -l"),
        ("cpus", "grep -E '^Cpus_allowed_list:' /proc/self/status"),
        ("node_ip", "hostname -I 2>/dev/null || ip -4 -o addr show scope global"),
        *host_stack_sections(container_runtime),
    ]


def build_probe_script(
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
    container_runtime: str = DEFAULT_CONTAINER_RUNTIME,
) -> str:
    """The single read-only bash script one SSH session runs on a node."""
    prelude = f"if command -v timeout >/dev/null 2>&1; then T='timeout -k 5 {SECTION_TIMEOUT_S}'; else T=''; fi\n"
    return prelude + probe_script(probe_sections(thresholds, container_runtime))


def _text(secs: Mapping[str, Section], name: str) -> str:
    sec = secs.get(name)
    return sec.text if sec is not None else ""


def parse_node_probe_output(
    host: str,
    stdout: str,
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
    container_runtime: str = DEFAULT_CONTAINER_RUNTIME,
) -> dict[str, Any]:
    """The node record (the snapshot schema) of one node's recorded probe output.

    Pure: no SSH. A section that could not be read becomes a ``probe_failures`` entry
    naming the host and the tool, so the breaker reports it like any other failure.
    """
    secs = parse_sections(stdout)
    probe_failures: list[str] = []
    node: dict[str, Any] = {"name": host}
    if not secs:
        return {"name": host, "probe_failures": [f"Node {host}: probe produced no output ({_tail(stdout)})"]}

    def bad(name: str, what: str) -> None:
        sec = secs.get(name)
        why = "missing" if sec is None else f"rc {sec.rc}: {_tail(sec.text)}"
        probe_failures.append(f"Node {host}: {what} unreadable ({why})")

    gpus: list[GPUInfo] = []
    if section_ok(secs.get("gpu")):
        gpus = parse_gpu_query(secs["gpu"].text)
    else:
        bad("gpu", "nvidia-smi GPU query")
    node["gpus"] = [asdict(g) for g in gpus]

    ports = ports_of(secs)
    if not ports:
        probe_failures.append(f"Node {host}: no IB port read (ibstat / ibv_devinfo -v)")
    hca_recs = _hca_records(ports)
    node["hcas"] = hca_recs

    if section_ok(secs.get("topo")):
        matrix = parse_topo_matrix(secs["topo"].text)
        if not matrix:
            probe_failures.append(f"Node {host}: nvidia-smi topo -m has no GPU rows")
        node["topo_affinity"] = derive_topo_affinity(matrix, [_hca_status(r) for r in hca_recs], thresholds=thresholds)
    else:
        bad("topo", "nvidia-smi topo -m")
        node["topo_affinity"] = []

    for sec_name, key, path in (
        ("df_nvme", "tmp_data_free_gib", thresholds.nvme_dir),
        ("df_shared", "workspace_free_gib", thresholds.shared_dir),
        ("df_shm", "shm_gib", "/dev/shm"),
    ):
        parsed = _df_line(secs[sec_name].text) if section_ok(secs.get(sec_name)) else None
        if parsed is None:
            bad(sec_name, f"df -B1 {path}")
            node[key] = 0.0
            continue
        size, avail, _mount = parsed
        node[key] = (size if key == "shm_gib" else avail) / float(1024**3)

    # Host memory: min(cgroup v2 memory.max, MemTotal)
    mem_total = None
    if section_ok(secs.get("meminfo")):
        m = re.search(r"MemTotal:\s*(\d+)\s*kB", secs["meminfo"].text)
        mem_total = int(m.group(1)) * 1024 if m else None
    cg = None
    if section_ok(secs.get("cgroup_mem")):
        val = secs["cgroup_mem"].text.strip().splitlines()[-1].strip() if secs["cgroup_mem"].text.strip() else ""
        cg = int(val) if val.isdigit() else None  # "max": no cgroup limit
    if cg is not None and (mem_total is None or cg <= mem_total):
        node["cgroup_memory_max_gib"], node["host_memory_source"] = cg / float(1024**3), "cgroup memory.max"
    elif mem_total is not None:
        node["cgroup_memory_max_gib"], node["host_memory_source"] = (
            mem_total / float(1024**3),
            "/proc/meminfo MemTotal",
        )
    else:
        node["cgroup_memory_max_gib"], node["host_memory_source"] = 0.0, "unreadable"
        probe_failures.append(f"Node {host}: host memory unreadable (cgroup memory.max and /proc/meminfo)")

    # ulimit -l: KiB (or unlimited) -> bytes
    if section_ok(secs.get("memlock")):
        val = secs["memlock"].text.strip().splitlines()[-1].strip().lower() if secs["memlock"].text.strip() else ""
        node["memlock"] = "unlimited" if val == "unlimited" else (str(int(val) * 1024) if val.isdigit() else val)
    else:
        bad("memlock", "ulimit -l")
        node["memlock"] = None

    if section_ok(secs.get("cpus")):
        m = re.search(r"Cpus_allowed_list:\s*(\S+)", secs["cpus"].text)
        node["cpu_affinity_mask"] = m.group(1) if m else ""
    else:
        node["cpu_affinity_mask"] = ""

    # The node's own routable IPv4 (MASTER_ADDR candidate); optional, never a breaker.
    node["node_ip"] = parse_node_ip(secs["node_ip"].text) if section_ok(secs.get("node_ip")) else ""

    # Physical identity (dedup) and the host GPU runtime stack
    node["boot_id"] = (
        _text(secs, "boot_id").strip().splitlines()[-1].strip()
        if (section_ok(secs.get("boot_id")) and _text(secs, "boot_id").strip())
        else ""
    )
    node["gpu_uuids"] = (
        sorted({ln.strip() for ln in _text(secs, "gpu_uuid").splitlines() if ln.strip().startswith("GPU-")})
        if section_ok(secs.get("gpu_uuid"))
        else []
    )
    node["host_stack"] = parse_host_stack(secs, container_runtime)

    node["probe_failures"] = probe_failures
    return node


# ----------------------------------------------------------------------------- SSH


Runner = Callable[[str, str, float], tuple[int, str, str]]


def ssh_runner(ssh_options: Sequence[str] = ()) -> Runner:
    """``(host, script, timeout) -> (rc, stdout, stderr)`` over ``ssh -T host bash -s``."""

    def run(host: str, script: str, timeout: float) -> tuple[int, str, str]:
        argv = ["ssh", *SSH_OPTIONS, *ssh_options, host, "bash", "-s"]
        done = subprocess.run(argv, input=script, capture_output=True, text=True, timeout=timeout, check=False)
        return done.returncode, done.stdout or "", done.stderr or ""

    return run


def validate_hosts(hosts: Sequence[str]) -> list[str]:
    out = []
    for h in hosts:
        h = h.strip()
        if not h:
            continue
        if h.startswith("-") or any(c.isspace() for c in h):
            raise ValueError(f"invalid SSH host {h!r}")
        out.append(h)
    dupes = sorted({h for h in out if out.count(h) > 1})
    if dupes:
        raise ValueError(f"duplicate hosts in the host list: {dupes}")
    return out


def read_hostfile(path: str | Path) -> list[str]:
    """Hosts of a hostfile: one per line, the first token (``host slots=8`` works), ``#`` comments."""
    hosts = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            hosts.append(line.split()[0])
    return hosts


def probe_cluster_over_ssh(
    hosts: Sequence[str],
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
    container_runtime: str = DEFAULT_CONTAINER_RUNTIME,
    runner: Runner | None = None,
    ssh_options: Sequence[str] = (),
    max_parallel: int = DEFAULT_MAX_PARALLEL,
    timeout_s: float = DEFAULT_SSH_TIMEOUT_S,
    raw_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Probe every host concurrently (one read-only SSH session each); node records in host order.

    A host that does not answer (SSH error, timeout) gets a record whose only content
    is the failure, so the breaker names it instead of the run crashing.
    """
    hosts = validate_hosts(hosts)
    run = runner or ssh_runner(ssh_options)
    script = build_probe_script(thresholds, container_runtime)

    def one(host: str) -> dict[str, Any]:
        try:
            rc, out, err = run(host, script, timeout_s)
        except subprocess.TimeoutExpired:
            return {"name": host, "probe_failures": [f"Node {host}: SSH probe timed out after {timeout_s:.0f} s"]}
        except Exception as exc:  # noqa: BLE001 - an unreachable node is a finding, not a crash
            return {"name": host, "probe_failures": [f"Node {host}: SSH probe failed: {type(exc).__name__}: {exc}"]}
        if raw_dir is not None:
            d = Path(raw_dir)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{_safe_file(host)}{RAW_SUFFIX}").write_text(out, encoding="utf-8")
        if rc != 0 and not parse_sections(out):
            return {"name": host, "probe_failures": [f"Node {host}: SSH probe failed (rc {rc}): {_tail(err or out)}"]}
        return parse_node_probe_output(host, out, thresholds=thresholds, container_runtime=container_runtime)

    if not hosts:
        return []
    with ThreadPoolExecutor(max_workers=max(1, min(max_parallel, len(hosts)))) as pool:
        return annotate_host_memory_bill(list(pool.map(one, hosts)), thresholds)


def replay_probe_dir(
    replay_dir: str | Path,
    *,
    hosts: Sequence[str] | None = None,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
    container_runtime: str = DEFAULT_CONTAINER_RUNTIME,
) -> list[dict[str, Any]]:
    """Node records of recorded probe outputs (``--raw-dir`` of an earlier run)."""
    d = Path(replay_dir)
    files = {p.name[: -len(RAW_SUFFIX)]: p for p in d.glob(f"*{RAW_SUFFIX}")}
    names = list(hosts) if hosts else sorted(files, key=_natural_key)
    out = []
    for h in names:
        p = files.get(_safe_file(h))
        if p is None:
            out.append({"name": h, "probe_failures": [f"Node {h}: no recorded probe in {d}"]})
        else:
            out.append(
                parse_node_probe_output(
                    h, p.read_text(encoding="utf-8"), thresholds=thresholds, container_runtime=container_runtime
                )
            )
    return annotate_host_memory_bill(out, thresholds)


def load_snapshot(path: str | Path) -> list[dict[str, Any]]:
    """Node records of a JSON or YAML snapshot: ``{"nodes": [...]}``, ``{"nodes": {name: record}}``
    or a bare list. PyYAML is needed only for a ``.yaml`` / ``.yml`` file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # noqa: PLC0415 - optional: only a YAML snapshot needs it
        except ImportError as exc:
            raise ValueError(f"{p}: a YAML snapshot needs PyYAML; install it or pass a JSON snapshot") from exc
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text) if text.strip() else {}
    raw = data.get("nodes", []) if isinstance(data, Mapping) else data
    if isinstance(raw, Mapping):
        return [{"name": k, **(v or {})} for k, v in raw.items()]
    if isinstance(raw, list):
        return [dict(n) for n in raw if isinstance(n, Mapping)]
    raise ValueError(f"{p}: snapshot has no 'nodes' list or mapping")
