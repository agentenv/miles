"""Pure-Miles cluster preflight for N x 8 NVIDIA B200 PRM-V6 runs (no yeto import).

Standard library + ``ssh`` only (PyYAML is imported lazily, and only for a ``.yaml``
snapshot). One read-only probe per host runs over concurrent SSH; the same checks run
offline on a JSON / YAML snapshot of node records (``--snapshot``) or on recorded probe
outputs (``--replay-dir``).

Hardware and fabric checks (floors, failure texts, JSON fields and the ``NCCL_IB_HCA``
allowlist rule are those of ``yeto/prm_v6/cluster_preflight.py``):

* GPU count / model / HBM, ``nvidia-smi topo -m`` 1:1 PIX pairing of GPU 0..N-1 with an HCA;
* per node, only the HCAs that are InfiniBand, ``ACTIVE`` at >= 400 Gb/s *and* PIX-paired
  with a local GPU enter that node's ``NCCL_IB_HCA``; a degraded / DOWN paired HCA fails
  the node naming the HCA and its GPU, an Ethernet or unpaired port only stays out;
* host memory (cgroup v2 ``memory.max``, else ``MemTotal``), local NVMe / shared / ``/dev/shm``
  space, ``ulimit -l``, CPU list, and the node's own IPv4 (``node_ip``).

Host GPU runtime stack checks (each one fails the node and the cluster verdict):

* ``driver``: NVIDIA driver >= 580.82.07 (Blackwell Xid 119 fix), compared as a version tuple;
* ``fabricmanager``: ``nvidia-fabricmanager`` running and its version equal to the driver's;
* ``nvlsm``: NVLSM running, installed, and its version consistent with the driver (see
  :func:`verify_host_stack` for packages that are not numbered like the driver);
* ``gdr``: GPUDirect RDMA through ``nvidia_peermem`` or DMA-BUF;
* ``container``: nvidia-container-toolkit and an ``nvidia`` runtime (``docker`` / ``k8s`` / ``none``);
* ``ib_devices``: ``/dev/infiniband/uverbs*`` present to map into the container;
* ``memlock``: ``ulimit -l`` is ``unlimited``.

Cluster level: node count, mixed GPU models, one physical host listed twice (same
``boot_id`` or a shared GPU UUID), and cross-node consistency of driver, kernel, GPU count
and active IB port count (``--diff-summary`` prints it).

The ``--output`` report is ``{"passed", "cluster_failures", "cluster_warnings",
"consistency", "nodes": {name: report}}``; each node report carries ``passed``,
``node_ip``, ``nccl_ib_hca``, ``nccl_env`` and ``failures``.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from miles.backends.megatron_utils.prm_native_preflight_host_stack import (
    CONTAINER_RUNTIMES,
    DEFAULT_CONTAINER_RUNTIME,
    HOST_STACK_CHECKS,
    MIN_DMABUF_KERNEL,
    MIN_DRIVER_VERSION,
    UNLIMITED,
    HostStackPolicy,
    _driver_versions,
    _memlock_unlimited,
    _version_text,
    dmabuf_status,
    verify_host_stack,
)
from miles.backends.megatron_utils.prm_native_preflight_probe import (
    DEFAULT_GPU_MODEL,
    DEFAULT_MAX_PARALLEL,
    DEFAULT_NVME_DIR,
    DEFAULT_PRODUCTION_NODES,
    DEFAULT_SHARED_DIR,
    DEFAULT_SSH_TIMEOUT_S,
    DEFAULT_THRESHOLDS,
    EXPECTED_GPUS_PER_NODE,
    EXPECTED_IB_HCAS_PER_NODE,
    MIN_GPU_MEMORY_GIB,
    MIN_HOST_MEMORY_GIB,
    MIN_IB_RATE_GBPS,
    MIN_SHM_SIZE_GIB,
    MIN_TMP_DATA_FREE_GIB,
    MIN_WORKSPACE_FREE_GIB,
    GPUInfo,
    GPUTopoAffinity,
    IBHCAStatus,
    PreflightThresholds,
    _hca_status,
    _natural_key,
    _safe_file,
    load_snapshot,
    probe_cluster_over_ssh,
    read_hostfile,
    replay_probe_dir,
    ssh_runner,
    validate_hosts,
)

ENV_SCHEMA = "miles.prm_v6.preflight_env/v1"
REPORT_SCHEMA = "miles.prm_v6.preflight_report/v1"


class PreflightBreakerError(RuntimeError):
    """Cluster preflight hard-lock breaker tripped."""


@dataclass(frozen=True)
class NodePreflightReport:
    """Consolidated preflight report for one node."""

    node_name: str
    passed: bool
    hcas: list[IBHCAStatus] = field(default_factory=list)
    active_400g_hcas: list[str] = field(default_factory=list)
    topo_affinity: list[GPUTopoAffinity] = field(default_factory=list)
    nccl_env: dict[str, str] = field(default_factory=dict)
    memlock_unlimited: bool = False
    shm_gib: float = 0.0
    cgroup_memory_max_gib: float | None = None
    tmp_data_free_gib: float = 0.0
    workspace_free_gib: float = 0.0
    cpu_affinity_mask: str = ""
    failures: list[str] = field(default_factory=list)
    gpus: list[GPUInfo] = field(default_factory=list)
    gpu_hca_pairs: dict[int, str] = field(default_factory=dict)
    excluded_hcas: list[str] = field(default_factory=list)
    host_memory_source: str = ""
    node_ip: str = ""
    # beyond the yeto report
    nccl_ib_hca: str = ""
    warnings: list[str] = field(default_factory=list)
    host_stack: dict[str, Any] = field(default_factory=dict)
    host_stack_failures: list[str] = field(default_factory=list)
    boot_id: str = ""
    gpu_uuids: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------- checks


def _gpu_tag(gpus: Sequence[int] | None) -> str:
    if not gpus:
        return ""
    return " [GPU " + ",".join(str(g) for g in sorted(gpus)) + "]"


def classify_ib_hcas(
    node_name: str,
    hca_records: Sequence[Mapping[str, Any] | IBHCAStatus],
    *,
    target_hcas: Mapping[str, Sequence[int]] | None = None,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> tuple[list[str], list[str], list[IBHCAStatus], list[str]]:
    """``(allowlist, failures, statuses, excluded)`` of a node's HCAs.

    ``target_hcas`` maps the HCAs PIX-paired with a GPU to their GPU indices; ``None``
    (no topology known) makes every InfiniBand HCA a target. A target that is not
    ``ACTIVE`` at ``min_ib_rate_gbps`` is a failure naming the HCA and its GPU; an
    Ethernet port, or a non-target port (healthy or not), only stays off the allowlist.
    """
    statuses = [_hca_status(r) for r in hca_records]
    allow: list[str] = []
    failures: list[str] = []
    excluded: list[str] = []
    rate = thresholds.min_ib_rate_gbps
    for hca in statuses:
        if hca.is_ethernet:
            excluded.append(f"{hca.name}: Ethernet link layer")
            continue
        is_target = target_hcas is None or hca.name in target_hcas
        gpus = list(target_hcas.get(hca.name, ())) if target_hcas is not None else []
        if hca.state.upper() != "ACTIVE":
            phys = f" (physical: {hca.physical_state})" if hca.physical_state else ""
            msg = f"Node {node_name}: HCA {hca.name} is in non-ACTIVE state: {hca.state.upper()}{phys}{_gpu_tag(gpus)}"
        elif hca.rate_gbps < rate:
            msg = (
                f"Node {node_name}: HCA {hca.name} is degraded at {hca.rate_gbps:.0f} Gb/s "
                f"(requires >= {rate:.0f} Gb/s NDR){_gpu_tag(gpus)}"
            )
        else:
            msg = ""
        if not is_target:
            excluded.append(f"{hca.name}: no PIX GPU" + (f" ({msg.split(': ', 1)[1]})" if msg else ""))
        elif msg:
            failures.append(msg)
        elif hca.name not in allow:
            allow.append(hca.name)

    if len(allow) < thresholds.ib_hcas_per_node:
        failures.append(
            f"Node {node_name}: found only {len(allow)} active {rate:.0f}G NDR HCAs "
            f"(requires {thresholds.ib_hcas_per_node})"
        )
    return sorted(allow, key=_natural_key), failures, statuses, excluded


def verify_gpu_hca_pix_affinity(
    node_name: str,
    affinity_records: Sequence[Mapping[str, Any] | GPUTopoAffinity],
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> tuple[list[GPUTopoAffinity], list[str]]:
    """Verify 1:1 PIX topology affinity between GPU 0..N-1 and HCAs."""
    affinities: list[GPUTopoAffinity] = []
    failures: list[str] = []

    for a in affinity_records:
        if isinstance(a, GPUTopoAffinity):
            aff = a
        else:
            aff = GPUTopoAffinity(
                gpu_index=int(a["gpu_index"]),
                hca_name=str(a["hca_name"]),
                topo_relation=str(a.get("topo_relation", "")).upper(),
            )
        affinities.append(aff)
        if not aff.is_pix:
            failures.append(
                f"Node {node_name}: GPU {aff.gpu_index} has non-PIX affinity to HCA {aff.hca_name} "
                f"(found {aff.topo_relation}, expected PIX)"
            )

    by_gpu: dict[int, list[str]] = {}
    by_hca: dict[str, list[int]] = {}
    for aff in affinities:
        if aff.is_pix:
            by_gpu.setdefault(aff.gpu_index, []).append(aff.hca_name)
            by_hca.setdefault(aff.hca_name, []).append(aff.gpu_index)
    for gpu, hcas in sorted(by_gpu.items()):
        if len(hcas) > 1:
            failures.append(
                f"Node {node_name}: GPU {gpu} is PIX-paired with {len(hcas)} HCAs {sorted(hcas)} (not 1:1)"
            )
    for hca, gpus in sorted(by_hca.items()):
        if len(gpus) > 1:
            failures.append(f"Node {node_name}: HCA {hca} is PIX-shared by GPUs {sorted(gpus)} (not 1:1)")

    missing_gpus = set(range(thresholds.gpus_per_node)) - set(by_gpu)
    if missing_gpus:
        failures.append(f"Node {node_name}: GPUs {sorted(missing_gpus)} lack 1:1 PIX HCA affinity mapping")

    return affinities, failures


def generate_nccl_ib_hca_env(active_400g_hcas: Sequence[str]) -> dict[str, str]:
    """The exact-match allowlist and the enforced NCCL environment variables."""
    hca_allowlist = "=" + ",".join(sorted(active_400g_hcas, key=_natural_key))
    return {
        "NCCL_IB_HCA": hca_allowlist,
        "NCCL_IB_GID_INDEX": "0",
        "NCCL_NET_GDR_LEVEL": "PIX",
        "NCCL_CROSS_NIC": "0",
    }


def _memlock_ok(memlock: Any, min_bytes: int) -> bool:
    if memlock is None:
        return False
    val = str(memlock).strip().lower()
    if val in UNLIMITED:
        return True
    try:
        return int(val) >= min_bytes
    except ValueError:
        return False


def _first_float(data: Mapping[str, Any], *keys: str) -> float:
    for key in keys:
        if data.get(key) is not None:
            return float(data[key])
    return 0.0


def verify_node_environment(
    node_name: str,
    data: Mapping[str, Any],
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> list[str]:
    """Verify ulimit -l, /dev/shm, host memory, storage partitions, and CPU affinity."""
    failures: list[str] = []
    t = thresholds

    memlock = data.get("memlock")
    if not _memlock_ok(memlock, t.min_memlock_bytes):
        failures.append(
            f"Node {node_name}: memlock (ulimit -l) is {memlock!r} bytes; requires 'unlimited' or "
            f">= {t.min_memlock_bytes / 1024**3:.0f} GiB ({t.min_memlock_bytes} bytes)"
        )

    shm_gib = float(data.get("shm_gib") or 0.0)
    if shm_gib < t.min_shm_gib:
        failures.append(f"Node {node_name}: /dev/shm capacity {shm_gib:.1f} GiB < {t.min_shm_gib:.1f} GiB")

    nvme_free = _first_float(data, "tmp_data_free_gib", "nvme_free_gib")
    if nvme_free < t.min_nvme_free_gib:
        failures.append(
            f"Node {node_name}: {t.nvme_dir} free space {nvme_free:.1f} GiB < "
            f"{t.min_nvme_free_gib:.1f} GiB (local NVMe for dual rolling optimizer slots)"
        )

    shared_free = _first_float(data, "workspace_free_gib", "shared_free_gib")
    if shared_free < t.min_shared_free_gib:
        failures.append(
            f"Node {node_name}: {t.shared_dir} free space {shared_free:.1f} GiB < "
            f"{t.min_shared_free_gib:.1f} GiB (shared storage safety reserve)"
        )

    host_mem = data.get("cgroup_memory_max_gib")
    if host_mem is not None and float(host_mem) < t.min_host_memory_gib:
        src = data.get("host_memory_source") or "cgroup memory.max"
        failures.append(
            f"Node {node_name}: host memory {float(host_mem):.1f} GiB ({src}) < {t.min_host_memory_gib:.1f} GiB"
        )

    cpu_mask = str(data.get("cpu_affinity_mask", "") or "").strip()
    if not cpu_mask:
        failures.append(f"Node {node_name}: missing or unconfigured CPU affinity mask")

    return failures


def _gpu_infos(records: Sequence[Mapping[str, Any] | GPUInfo]) -> list[GPUInfo]:
    out = []
    for r in records:
        if isinstance(r, GPUInfo):
            out.append(r)
        else:
            mem = r.get("memory_gib")
            if mem is None and r.get("memory_total_mib") is not None:
                mem = float(r["memory_total_mib"]) / 1024.0
            out.append(GPUInfo(index=int(r["index"]), name=str(r.get("name", "")), memory_gib=float(mem or 0.0)))
    return out


def verify_gpus(
    node_name: str,
    gpus: Sequence[GPUInfo],
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> list[str]:
    """GPU count (a lost GPU names its index) and per-GPU memory floor."""
    failures: list[str] = []
    seen = {g.index for g in gpus}
    if len(gpus) != thresholds.gpus_per_node:
        missing = sorted(set(range(thresholds.gpus_per_node)) - seen)
        extra = f"; missing GPU indices {missing}" if missing else ""
        failures.append(f"Node {node_name}: found {len(gpus)} GPUs (requires {thresholds.gpus_per_node}){extra}")
    for g in sorted(gpus, key=lambda g: g.index):
        if g.memory_gib < thresholds.min_gpu_memory_gib:
            failures.append(
                f"Node {node_name}: GPU {g.index} ({g.name}) memory {g.memory_gib:.1f} GiB < "
                f"{thresholds.min_gpu_memory_gib:.1f} GiB"
            )
    return failures


# ----------------------------------------------------------------------------- node / cluster


def run_node_preflight(
    node_data: Mapping[str, Any],
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
    policy: HostStackPolicy | None = None,
) -> NodePreflightReport:
    """Run the hardware, fabric, environment and host GPU stack preflight on one node."""
    policy = policy or HostStackPolicy()
    node_name = str(node_data.get("name") or node_data.get("node_name") or "unknown_node")
    all_failures: list[str] = [str(f) for f in node_data.get("probe_failures", []) or []]

    gpus = _gpu_infos(node_data.get("gpus", []) or [])
    if "gpus" in node_data:
        all_failures.extend(verify_gpus(node_name, gpus, thresholds=thresholds))

    topo_records = node_data.get("topo_affinity", []) or []
    topo_statuses, topo_fails = verify_gpu_hca_pix_affinity(node_name, topo_records, thresholds=thresholds)
    target: dict[str, list[int]] | None = None
    if topo_statuses:
        target = {}
        for aff in topo_statuses:
            if aff.is_pix:
                target.setdefault(aff.hca_name, []).append(aff.gpu_index)

    hca_records = node_data.get("hcas", []) or []
    active_hcas, hca_fails, hca_statuses, excluded = classify_ib_hcas(
        node_name, hca_records, target_hcas=target, thresholds=thresholds
    )
    all_failures.extend(hca_fails)
    all_failures.extend(topo_fails)
    all_failures.extend(verify_node_environment(node_name, node_data, thresholds=thresholds))

    # A node whose SSH probe returned nothing has only its probe failure to report.
    unreachable = bool(node_data.get("probe_failures")) and "gpus" not in node_data
    raw_stack = node_data.get("host_stack")
    stack_failures: list[str] = []
    stack_warnings: list[str] = []
    checks: dict[str, str] = {}
    if not unreachable:
        stack_failures, stack_warnings, checks = verify_host_stack(
            node_name,
            raw_stack if isinstance(raw_stack, Mapping) else None,
            memlock=node_data.get("memlock"),
            policy=policy,
            allowlisted_hcas=active_hcas,
        )
    all_failures.extend(stack_failures)

    nccl_env = generate_nccl_ib_hca_env(active_hcas) if active_hcas else {}
    pairs = {aff.gpu_index: aff.hca_name for aff in topo_statuses if aff.is_pix and aff.hca_name in active_hcas}
    host_mem = node_data.get("cgroup_memory_max_gib")
    stack_doc = dict(raw_stack) if isinstance(raw_stack, Mapping) else {}
    stack_doc["checks"] = checks
    stack_doc["container_runtime"] = policy.container_runtime
    if stack_doc.get("kernel_release") is not None:
        ok, why = dmabuf_status(stack_doc, policy)
        stack_doc["dmabuf_available"], stack_doc["dmabuf_detail"] = ok, why

    return NodePreflightReport(
        node_name=node_name,
        passed=len(all_failures) == 0,
        hcas=hca_statuses,
        active_400g_hcas=active_hcas,
        topo_affinity=topo_statuses,
        nccl_env=nccl_env,
        memlock_unlimited=_memlock_unlimited(node_data.get("memlock")),
        shm_gib=float(node_data.get("shm_gib") or 0.0),
        cgroup_memory_max_gib=float(host_mem) if host_mem is not None else None,
        tmp_data_free_gib=_first_float(node_data, "tmp_data_free_gib", "nvme_free_gib"),
        workspace_free_gib=_first_float(node_data, "workspace_free_gib", "shared_free_gib"),
        cpu_affinity_mask=str(node_data.get("cpu_affinity_mask", "") or ""),
        failures=all_failures,
        gpus=gpus,
        gpu_hca_pairs=dict(sorted(pairs.items())),
        excluded_hcas=excluded,
        host_memory_source=str(node_data.get("host_memory_source", "") or ""),
        node_ip=str(node_data.get("node_ip", "") or ""),
        nccl_ib_hca=nccl_env.get("NCCL_IB_HCA", ""),
        warnings=stack_warnings,
        host_stack=stack_doc,
        host_stack_failures=stack_failures,
        boot_id=str(node_data.get("boot_id", "") or "").strip(),
        gpu_uuids=sorted({str(u).strip() for u in node_data.get("gpu_uuids") or [] if str(u).strip()}),
    )


def verify_distinct_physical_hosts(reports: Mapping[str, NodePreflightReport]) -> list[str]:
    """Two host-list entries that reach one physical box: same ``boot_id`` or a shared GPU UUID."""
    failures: list[str] = []
    items = list(reports.items())
    for i, (name_a, a) in enumerate(items):
        for name_b, b in items[i + 1 :]:
            shared = sorted(set(a.gpu_uuids) & set(b.gpu_uuids))
            if shared:
                failures.append(
                    f"nodes {name_a} and {name_b} point to the same physical host: shared GPU UUID(s) {shared}"
                )
            elif a.boot_id and a.boot_id == b.boot_id:
                failures.append(
                    f"nodes {name_a} and {name_b} point to the same physical host: identical boot_id {a.boot_id}"
                )
    return failures


# field -> (value of a node report, "fail" | "warn" when the nodes disagree)
CONSISTENCY_FIELDS: dict[str, tuple[Callable[[NodePreflightReport], Any], str]] = {
    "driver_version": (lambda r: ",".join(_driver_versions(r.host_stack)), "fail"),
    "gpu_count": (lambda r: len(r.gpus) if r.gpus else None, "fail"),
    "active_ib_hcas": (lambda r: len(r.active_400g_hcas) if r.hcas else None, "fail"),
    "kernel_release": (lambda r: r.host_stack.get("kernel_release"), "warn"),
    "fabricmanager_version": (lambda r: _version_text(r.host_stack.get("fabricmanager_version")), "warn"),
    "nvlsm_version": (lambda r: _version_text(r.host_stack.get("nvlsm_version")), "warn"),
    "nvidia_ctk_version": (lambda r: _version_text(r.host_stack.get("nvidia_ctk_version")), "warn"),
}


def cross_node_consistency(
    reports: Mapping[str, NodePreflightReport], *, strict: bool = False
) -> tuple[dict[str, Any], list[str], list[str]]:
    """``(summary, failures, warnings)``: per field, which nodes report which value.

    Nodes that could not report a field are left out of it. A disagreement on the driver
    version, GPU count or active IB port count fails; on the kernel or a package version
    it warns (``strict`` makes every disagreement a failure).
    """
    summary: dict[str, Any] = {}
    failures: list[str] = []
    warnings: list[str] = []
    for name, (getter, level) in CONSISTENCY_FIELDS.items():
        values: dict[str, list[str]] = {}
        for node, rep in reports.items():
            v = getter(rep)
            if v is None or v == "":
                continue
            values.setdefault(str(v), []).append(node)
        consistent = len(values) <= 1
        summary[name] = {"consistent": consistent, "values": values}
        if not consistent:
            shown = "; ".join(f"{v}: {_node_list(nodes)}" for v, nodes in sorted(values.items()))
            msg = f"Cluster nodes disagree on {name}: {shown}"
            (failures if strict or level == "fail" else warnings).append(msg)
    return summary, failures, warnings


def _node_list(nodes: Sequence[str], limit: int = 6) -> str:
    head = ", ".join(nodes[:limit])
    return f"{len(nodes)} node(s) [{head}{', ...' if len(nodes) > limit else ''}]"


@dataclass
class ClusterEvaluation:
    reports: dict[str, NodePreflightReport]
    failures: list[str]
    warnings: list[str]
    consistency: dict[str, Any]

    @property
    def passed(self) -> bool:
        return not self.failures and bool(self.reports) and all(r.passed for r in self.reports.values())


def evaluate_cluster_full(
    cluster_nodes: Sequence[Mapping[str, Any]],
    *,
    expected_nodes: int | None = None,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
    policy: HostStackPolicy | None = None,
    strict_consistency: bool = False,
) -> ClusterEvaluation:
    """Every node's report (host-list order), the breaker failures, warnings and consistency."""
    policy = policy or HostStackPolicy()
    reports: dict[str, NodePreflightReport] = {}
    failures: list[str] = []
    warnings: list[str] = []
    if expected_nodes is not None and expected_nodes < 1:
        failures.append(f"expected_nodes must be >= 1, got {expected_nodes}")
    if not cluster_nodes:
        failures.append("Cluster has 0 nodes; PRM-V6 preflight needs at least 1 node")

    for node_data in cluster_nodes:
        report = run_node_preflight(node_data, thresholds=thresholds, policy=policy)
        if report.node_name in reports:
            failures.append(f"Node {report.node_name}: listed more than once in the host list")
            continue
        reports[report.node_name] = report
        failures.extend(report.failures)
        warnings.extend(report.warnings)

    if expected_nodes is not None and len(cluster_nodes) != expected_nodes:
        failures.append(
            f"Cluster has {len(cluster_nodes)} nodes; PRM-V6 requires exactly {expected_nodes} nodes "
            f"({expected_nodes}x{thresholds.gpus_per_node} B200)"
        )

    models = {n: gpu_model_of(r.gpus) for n, r in reports.items() if r.gpus}
    if len(set(models.values())) > 1:
        failures.append(f"Cluster mixes GPU models: {dict(sorted(models.items()))}")

    failures.extend(verify_distinct_physical_hosts(reports))
    consistency, c_fail, c_warn = cross_node_consistency(reports, strict=strict_consistency)
    failures.extend(c_fail)
    warnings.extend(c_warn)
    if policy.skip:
        warnings.append(f"Host GPU stack checks skipped by request: {sorted(policy.skip)}")
    return ClusterEvaluation(reports=reports, failures=failures, warnings=warnings, consistency=consistency)


def evaluate_cluster(
    cluster_nodes: Sequence[Mapping[str, Any]],
    *,
    expected_nodes: int | None = None,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
    policy: HostStackPolicy | None = None,
) -> tuple[dict[str, NodePreflightReport], list[str]]:
    """``(reports, breaker failures)``."""
    ev = evaluate_cluster_full(cluster_nodes, expected_nodes=expected_nodes, thresholds=thresholds, policy=policy)
    return ev.reports, ev.failures


def run_cluster_preflight(
    cluster_nodes: Sequence[Mapping[str, Any]],
    *,
    expected_nodes: int | None = None,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
    policy: HostStackPolicy | None = None,
) -> dict[str, NodePreflightReport]:
    """Reports of every node; raises :class:`PreflightBreakerError` if any check fails."""
    reports, breaker_failures = evaluate_cluster(
        cluster_nodes, expected_nodes=expected_nodes, thresholds=thresholds, policy=policy
    )
    if breaker_failures:
        header = f"Cluster preflight failed with {len(breaker_failures)} breaker error(s):"
        bullet_list = "\n".join(f"  - {f}" for f in breaker_failures)
        raise PreflightBreakerError(f"{header}\n{bullet_list}")
    return reports


# ----------------------------------------------------------------------------- env output


def gpu_model_of(gpus: Sequence[GPUInfo]) -> str:
    """``B200`` of ``NVIDIA B200`` (the first model token of the first GPU), else the name."""
    for g in gpus:
        m = re.search(r"\b([A-Z]{1,3}\d{2,4}[A-Za-z]*)\b", g.name)
        return m.group(1) if m else g.name.strip()
    return ""


def cluster_label(num_nodes: int, gpus_per_node: int, gpu_model: str = DEFAULT_GPU_MODEL) -> str:
    """``24x8_B200_192GPU``."""
    if num_nodes < 1 or gpus_per_node < 1:
        raise ValueError(f"cluster label needs positive sizes, got {num_nodes}x{gpus_per_node}")
    return f"{num_nodes}x{gpus_per_node}_{gpu_model}_{num_nodes * gpus_per_node}GPU"


def build_preflight_env(
    reports: Mapping[str, NodePreflightReport],
    *,
    thresholds: PreflightThresholds = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """The ``preflight_env.json`` document: per-node NCCL env in node-rank order."""
    gpus_per_node = thresholds.gpus_per_node
    models = [gpu_model_of(r.gpus) for r in reports.values() if r.gpus]
    model = models[0] if models else DEFAULT_GPU_MODEL
    n = len(reports)
    nodes: dict[str, Any] = {}
    for rank, (name, rep) in enumerate(reports.items()):
        nodes[name] = {
            "node_rank": rank,
            "env": dict(rep.nccl_env),
            "nccl_ib_hca": rep.nccl_env.get("NCCL_IB_HCA", ""),
            "gpu_hca_pairs": {str(g): h for g, h in rep.gpu_hca_pairs.items()},
            "excluded_hcas": list(rep.excluded_hcas),
            "node_ip": rep.node_ip,
        }
    return {
        "schema": ENV_SCHEMA,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cluster": {
            "num_nodes": n,
            "gpus_per_node": gpus_per_node,
            "world_size": n * gpus_per_node,
            "gpu_model": model,
            "cluster_label": cluster_label(n, gpus_per_node, model) if n else "",
            "master_addr": next((r.node_ip or name for name, r in reports.items()), ""),
        },
        "nccl_common": {"NCCL_IB_GID_INDEX": "0", "NCCL_NET_GDR_LEVEL": "PIX", "NCCL_CROSS_NIC": "0"},
        "thresholds": asdict(thresholds),
        "nodes": nodes,
    }


def _write_json(doc: Mapping[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out)
    return out


def write_preflight_env(env_doc: Mapping[str, Any], path: str | Path) -> Path:
    return _write_json(env_doc, path)


def write_node_env_files(env_doc: Mapping[str, Any], env_dir: str | Path) -> list[Path]:
    """``<env_dir>/<node>.env``: ``export`` lines a launcher sources on that node."""
    d = Path(env_dir)
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for name, node in env_doc.get("nodes", {}).items():
        lines = [f"# miles PRM-V6 preflight env for {name} (node_rank {node['node_rank']})"]
        lines += [f"export {k}={shlex.quote(str(v))}" for k, v in sorted(node["env"].items())]
        p = d / f"{_safe_file(name)}.env"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out.append(p)
    return out


def build_report_document(evaluation: ClusterEvaluation) -> dict[str, Any]:
    """The ``--output`` JSON: top-level verdict, every breaker failure, per-node reports."""
    return {
        "schema": REPORT_SCHEMA,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "passed": evaluation.passed,
        "cluster_failures": [str(f) for f in evaluation.failures],
        "cluster_warnings": [str(w) for w in evaluation.warnings],
        "consistency": evaluation.consistency,
        "nodes": {k: asdict(v) for k, v in evaluation.reports.items()},
    }


def format_diff_summary(evaluation: ClusterEvaluation) -> str:
    """Human-readable cross-node table: one line per field, the outliers named."""
    lines = [f"Cross-node consistency over {len(evaluation.reports)} node(s):"]
    for name, item in evaluation.consistency.items():
        values = item["values"]
        if not values:
            lines.append(f"  {name:<22} (not reported)")
        elif item["consistent"]:
            ((value, nodes),) = values.items()
            lines.append(f"  {name:<22} {value}  [{len(nodes)} node(s)]")
        else:
            lines.append(f"  {name:<22} MISMATCH")
            for value, nodes in sorted(values.items(), key=lambda kv: -len(kv[1])):
                lines.append(f"      {value}: {_node_list(nodes)}")
    failed = [n for n, r in evaluation.reports.items() if not r.passed]
    lines.append(f"  nodes failed: {len(failed)}" + (f" ({', '.join(failed)})" if failed else ""))
    return "\n".join(lines)


# ----------------------------------------------------------------------------- CLI


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m miles.backends.megatron_utils.prm_native_preflight",
        allow_abbrev=False,
        description=(
            "Pure-Miles cluster hardware, InfiniBand fabric and host GPU stack preflight for N x 8 B200 "
            f"PRM-V6 nodes (production: {DEFAULT_PRODUCTION_NODES} nodes). Online: --ssh-hosts / --hostfile; "
            "offline: --snapshot / --replay-dir."
        ),
    )
    src = parser.add_argument_group("node source (one of)")
    src.add_argument(
        "--ssh-hosts",
        type=str,
        action="append",
        default=None,
        metavar="H1,H2,...",
        help="Online: comma-separated SSH hosts (repeatable); order = node rank.",
    )
    src.add_argument(
        "--hostfile",
        type=str,
        default=None,
        help="Online: hostfile, one SSH host per line (first token; '#' comments).",
    )
    src.add_argument(
        "--snapshot",
        "--inventory",
        dest="snapshot",
        type=str,
        default=None,
        help="Offline: JSON / YAML snapshot of node records.",
    )
    src.add_argument(
        "--replay-dir", type=str, default=None, help="Offline: re-check the probe outputs a --raw-dir run recorded."
    )

    lim = parser.add_argument_group("hardware thresholds")
    lim.add_argument(
        "--expected-nodes",
        type=int,
        default=None,
        help="Require exactly this many nodes (default: the host list's own count).",
    )
    lim.add_argument("--gpus-per-node", type=int, default=EXPECTED_GPUS_PER_NODE)
    lim.add_argument("--ib-hcas-per-node", type=int, default=EXPECTED_IB_HCAS_PER_NODE)
    lim.add_argument("--min-ib-rate-gbps", type=float, default=MIN_IB_RATE_GBPS)
    lim.add_argument("--nvme-dir", type=str, default=DEFAULT_NVME_DIR, help="Local NVMe dir (default: %(default)s).")
    lim.add_argument("--min-nvme-free-gib", type=float, default=MIN_TMP_DATA_FREE_GIB)
    lim.add_argument(
        "--shared-dir", type=str, default=DEFAULT_SHARED_DIR, help="Shared storage dir (default: %(default)s)."
    )
    lim.add_argument("--min-shared-free-gib", type=float, default=MIN_WORKSPACE_FREE_GIB)
    lim.add_argument("--min-shm-gib", type=float, default=MIN_SHM_SIZE_GIB)
    lim.add_argument("--min-gpu-memory-gib", type=float, default=MIN_GPU_MEMORY_GIB)
    lim.add_argument("--min-host-memory-gib", type=float, default=MIN_HOST_MEMORY_GIB)

    stack = parser.add_argument_group("host GPU stack")
    stack.add_argument(
        "--min-driver-version",
        type=str,
        default=MIN_DRIVER_VERSION,
        help="NVIDIA driver floor (default: %(default)s, the Blackwell Xid 119 fix).",
    )
    stack.add_argument(
        "--container-runtime",
        choices=CONTAINER_RUNTIMES,
        default=DEFAULT_CONTAINER_RUNTIME,
        help="Runtime whose nvidia support is checked (default: %(default)s; none = bare metal).",
    )
    stack.add_argument(
        "--min-dmabuf-kernel",
        type=str,
        default=MIN_DMABUF_KERNEL,
        help="Kernel floor for DMA-BUF GPUDirect RDMA (default: %(default)s).",
    )
    stack.add_argument(
        "--expected-nvlsm-version",
        type=str,
        default=None,
        help="Pin the NVLSM package version (for packages not numbered like the driver).",
    )
    stack.add_argument(
        "--skip-host-stack-check",
        action="append",
        default=None,
        choices=HOST_STACK_CHECKS,
        help="Do not enforce one host stack check (repeatable; rehearsal hosts only, " "reported as skipped).",
    )

    con = parser.add_argument_group("cross-node consistency")
    con.add_argument(
        "--diff-summary",
        action="store_true",
        help="Print the cross-node table (driver, kernel, GPU count, active IB ports, ...).",
    )
    con.add_argument(
        "--strict-consistency",
        action="store_true",
        help="Fail on any cross-node disagreement (default: kernel / package versions only warn).",
    )

    ssh = parser.add_argument_group("ssh")
    ssh.add_argument(
        "--ssh-option",
        type=str,
        action="append",
        default=None,
        help="Extra ssh argv words, shell-split (repeatable), e.g. '-o ProxyJump=bastion'.",
    )
    ssh.add_argument("--ssh-timeout", type=float, default=DEFAULT_SSH_TIMEOUT_S)
    ssh.add_argument("--max-parallel", type=int, default=DEFAULT_MAX_PARALLEL)
    ssh.add_argument("--raw-dir", type=str, default=None, help="Save each host's raw probe output here.")

    out = parser.add_argument_group("output")
    out.add_argument(
        "--output", type=str, default=None, help="Preflight JSON report path, written on PASS and FAIL ('-' = stdout)."
    )
    out.add_argument(
        "--env-out", type=str, default=None, help="preflight_env.json path (PASS only; default: next to --output)."
    )
    out.add_argument(
        "--env-dir", type=str, default=None, help="Write <node>.env export files (PASS only) into this dir."
    )
    out.add_argument("--check-node", type=str, default=None, help="Check only this node of the source.")
    return parser


def _thresholds_of(args: argparse.Namespace) -> PreflightThresholds:
    return PreflightThresholds(
        gpus_per_node=args.gpus_per_node,
        ib_hcas_per_node=args.ib_hcas_per_node,
        min_ib_rate_gbps=args.min_ib_rate_gbps,
        nvme_dir=args.nvme_dir,
        min_nvme_free_gib=args.min_nvme_free_gib,
        shared_dir=args.shared_dir,
        min_shared_free_gib=args.min_shared_free_gib,
        min_shm_gib=args.min_shm_gib,
        min_gpu_memory_gib=args.min_gpu_memory_gib,
        min_host_memory_gib=args.min_host_memory_gib,
    )


def _policy_of(args: argparse.Namespace) -> HostStackPolicy:
    return HostStackPolicy(
        min_driver_version=args.min_driver_version,
        container_runtime=args.container_runtime,
        min_dmabuf_kernel=args.min_dmabuf_kernel,
        expected_nvlsm_version=args.expected_nvlsm_version,
        skip=frozenset(args.skip_host_stack_check or ()),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: 0 = passed, 1 = preflight failed or no input, 2 = usage error."""
    args = build_cli_parser().parse_args(argv)
    log = sys.stderr if args.output == "-" else sys.stdout
    try:
        thresholds = _thresholds_of(args)
        policy = _policy_of(args)
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2

    online = bool(args.ssh_hosts or args.hostfile)
    if sum(bool(x) for x in (args.snapshot, online, args.replay_dir)) > 1:
        print("Error: pass one node source: --snapshot, --ssh-hosts/--hostfile, or --replay-dir.", file=sys.stderr)
        return 2

    hosts: list[str] = []
    try:
        for chunk in args.ssh_hosts or []:
            hosts += chunk.split(",")
        if args.hostfile:
            if not Path(args.hostfile).exists():
                print(f"Error: Hostfile not found: {args.hostfile}", file=sys.stderr)
                return 1
            hosts += read_hostfile(args.hostfile)
        hosts = validate_hosts(hosts)
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2

    nodes: list[dict[str, Any]] = []
    if args.snapshot:
        if not Path(args.snapshot).exists():
            print(f"Error: Snapshot file not found: {args.snapshot}", file=sys.stderr)
            return 1
        try:
            nodes = load_snapshot(args.snapshot)
        except ValueError as err:  # json.JSONDecodeError is a ValueError
            print(f"Error: {err}", file=sys.stderr)
            return 2
    elif args.replay_dir:
        nodes = replay_probe_dir(args.replay_dir, thresholds=thresholds, container_runtime=policy.container_runtime)
    elif online:
        if not hosts:
            print("Error: --ssh-hosts / --hostfile gave no host.", file=sys.stderr)
            return 1
        ssh_opts = [w for opt in (args.ssh_option or []) for w in shlex.split(opt)]
        print(
            f"[miles prm-v6 preflight] probing {len(hosts)} node(s) over SSH " f"(max {args.max_parallel} parallel)",
            file=log,
        )
        nodes = probe_cluster_over_ssh(
            hosts,
            thresholds=thresholds,
            container_runtime=policy.container_runtime,
            runner=ssh_runner(ssh_opts),
            max_parallel=args.max_parallel,
            timeout_s=args.ssh_timeout,
            raw_dir=args.raw_dir,
        )

    if not nodes:
        print("Error: No cluster nodes provided for preflight verification.", file=sys.stderr)
        return 1

    expected = args.expected_nodes
    if args.check_node:
        nodes = [n for n in nodes if n.get("name") == args.check_node or n.get("node_name") == args.check_node]
        if not nodes:
            print(f"Error: Node '{args.check_node}' not found in the node source.", file=sys.stderr)
            return 1
        expected = None

    evaluation = evaluate_cluster_full(
        nodes,
        expected_nodes=expected,
        thresholds=thresholds,
        policy=policy,
        strict_consistency=args.strict_consistency,
    )

    if args.output == "-":
        print(json.dumps(build_report_document(evaluation), indent=2, sort_keys=True))
    elif args.output:
        _write_json(build_report_document(evaluation), args.output)
        print(f"Preflight report written to: {args.output}", file=log)
    if args.diff_summary:
        print(format_diff_summary(evaluation), file=log)
    for warning in evaluation.warnings:
        print(f"Warning: {warning}", file=sys.stderr)

    if not evaluation.passed:
        failures = evaluation.failures
        print(f"Breaker Error: Cluster preflight failed with {len(failures)} breaker error(s):", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1

    print(f"Cluster preflight PASSED for {len(evaluation.reports)} node(s).", file=log)
    env_doc = build_preflight_env(evaluation.reports, thresholds=thresholds)
    env_out = args.env_out
    if not env_out and args.output and args.output != "-":
        env_out = str(Path(args.output).with_name("preflight_env.json"))
    if env_out:
        write_preflight_env(env_doc, env_out)
        print(f"Preflight env written to: {env_out} ({env_doc['cluster']['cluster_label']})", file=log)
    if args.env_dir:
        files = write_node_env_files(env_doc, args.env_dir)
        print(f"Per-node env files written: {len(files)} under {args.env_dir}", file=log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
