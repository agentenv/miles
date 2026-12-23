# tests/fast/prm_v6/test_prm_native_preflight.py
"""Pure-Miles PRM-V6 cluster preflight: SSH probe parsing, IB allowlist, host GPU stack.

The SSH layer is a fake runner that answers the real probe script with recorded tool
output; everything after the transport (section parsing, HCA filtering, PIX pairing,
host stack checks, breaker, report / env output) is the production path.
"""

from __future__ import annotations

import ast
import json
import re
import sys
import threading
import time
from pathlib import Path

import pytest

from miles.backends.megatron_utils import prm_launch_guards as launch_guards
from miles.backends.megatron_utils import prm_native_plan as plan_mod
from miles.backends.megatron_utils import prm_native_preflight as pf
from miles.backends.megatron_utils import prm_native_preflight_host_stack as stack
from miles.backends.megatron_utils import prm_native_preflight_probe as pp

GIB = 1024**3
B200_MIB = 183359
DRIVER = "580.82.07"
KERNEL = "6.8.0-60-generic"
STD_ALLOWLIST = "=" + ",".join(f"mlx5_{i}" for i in range(8))


# ----------------------------------------------------------------------------- fake node


def topo_text(pairs: dict[int, str], nics: list[str], non_pix: dict[int, str] | None = None) -> str:
    """``nvidia-smi topo -m`` with a NIC legend: GPU g is PIX to ``pairs[g]`` (unless overridden)."""
    gpus = sorted(pairs)
    cols = [f"GPU{g}" for g in gpus] + [f"NIC{j}" for j in range(len(nics))]
    rows = ["\t" + "\t".join(cols) + "\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID"]
    for g in gpus:
        cells = [" X " if h == g else "NV18" for h in gpus]
        for nic in nics:
            if pairs[g] == nic:
                cells.append((non_pix or {}).get(g, "PIX"))
            else:
                cells.append("NODE" if (g < 4) == (int(re.sub(r"\D", "", nic) or 0) % 8 < 4) else "SYS")
        rows.append(f"GPU{g}\t" + "\t".join(cells) + "\t0-55,112-167\t0\t\tN/A")
    for j, nic in enumerate(nics):
        cells = ["PIX" if pairs[g] == nic else "SYS" for g in gpus]
        cells += [" X " if k == j else "SYS" for k in range(len(nics))]
        rows.append(f"NIC{j}\t" + "\t".join(cells))
    rows += [
        "",
        "Legend:",
        "",
        "  X    = Self",
        "  PIX  = Connection traversing at most a single PCIe bridge",
        "",
        "NIC Legend:",
        "",
    ]
    rows += [f"  NIC{j}: {nic}" for j, nic in enumerate(nics)]
    return "\n".join(rows)


def ibstat_text(ports: list[dict]) -> str:
    out = []
    for p in ports:
        out += [
            f"CA '{p['ca']}'",
            "\tCA type: MT4129",
            "\tNumber of ports: 1",
            "\tFirmware version: 28.43.1014",
            "\tPort 1:",
            f"\t\tState: {p.get('state', 'Active')}",
            f"\t\tPhysical state: {p.get('phys', 'LinkUp')}",
            f"\t\tRate: {p.get('rate', 400)}",
            "\t\tBase lid: 12",
            f"\t\tLink layer: {p.get('layer', 'InfiniBand')}",
        ]
    return "\n".join(out)


def df_text(path: str, avail_gib: float, size_gib: float | None = None) -> str:
    size = int((size_gib or avail_gib * 2) * GIB)
    avail = int(avail_gib * GIB)
    return (
        "Filesystem     1-blocks          Used     Available Capacity Mounted on\n"
        f"/dev/md0 {size} {size - avail} {avail} 50% {path}"
    )


class FakeNode:
    """One B200 node's tool output; each knob breaks exactly one thing."""

    def __init__(
        self,
        name: str,
        *,
        hca_names: list[str] | None = None,
        degraded: dict[str, int] | None = None,
        down: tuple[str, ...] = (),
        lost_gpus: tuple[int, ...] = (),
        memlock: str = "unlimited",
        driver: str = DRIVER,
        kernel: str = KERNEL,
        open_kmod: bool = True,
        fm_unit: str = "active",
        fm_proc: bool = True,
        fm_version: str | None = None,
        nvlsm_unit: str = "inactive",
        nvlsm_proc: bool = True,
        nvlsm_version: str | None = "2025.06.11",
        nvlsm_rpm_name: str | None = None,
        fabric: tuple[str, str] = ("Completed", "Success"),
        peermem: bool = True,
        dmabuf_symbol: bool = True,
        ctk: str | None = "1.17.8",
        docker_nvidia: bool = True,
        k8s_nvidia: bool = True,
        uverbs: int = 10,
        boot_id: str | None = None,
        uuid_prefix: str | None = None,
        ssh_rc: int = 0,
    ):
        self.name = name
        self.hcas = hca_names or [f"mlx5_{i}" for i in range(8)]
        self.degraded, self.down, self.lost_gpus, self.memlock = degraded or {}, down, lost_gpus, memlock
        self.driver, self.kernel, self.open_kmod = driver, kernel, open_kmod
        self.fm_unit, self.fm_proc = fm_unit, fm_proc
        self.fm_version = driver if fm_version is None else fm_version
        self.nvlsm_unit, self.nvlsm_proc, self.nvlsm_version = nvlsm_unit, nvlsm_proc, nvlsm_version
        self.nvlsm_rpm_name, self.fabric = nvlsm_rpm_name, fabric
        self.peermem, self.dmabuf_symbol, self.ctk = peermem, dmabuf_symbol, ctk
        self.docker_nvidia, self.k8s_nvidia, self.uverbs = docker_nvidia, k8s_nvidia, uverbs
        self.boot_id = boot_id or f"b007-{name}"
        self.uuid_prefix = uuid_prefix or name
        self.ssh_rc = ssh_rc

    def sections(self) -> dict[str, tuple[int, str]]:
        ports = []
        for h in self.hcas:
            p = {"ca": h, "rate": self.degraded.get(h, 400)}
            if h in self.down:
                p.update(state="Down", phys="Polling")
            ports.append(p)
        # a BlueField storage NIC (Ethernet) and an unused IB port with no GPU nearby
        ports += [
            {"ca": "mlx5_bond_0", "rate": 200, "layer": "Ethernet"},
            {"ca": "mlx5_spare", "state": "Down", "phys": "Disabled", "rate": 10},
        ]
        nics = [p["ca"] for p in ports]
        pairs = {g: h for g, h in enumerate(self.hcas) if g not in self.lost_gpus}
        gpus = [i for i in range(8) if i not in self.lost_gpus]
        flavour = "Open Kernel Module" if self.open_kmod else "Kernel Module"
        fm_state = [f"unit={self.fm_unit}"] + (["proc=nv-fabricmanage"] if self.fm_proc else [])
        nvlsm_state = [f"unit={self.nvlsm_unit}"] + (["proc=nvlsm"] if self.nvlsm_proc else [])
        fm_version = ["bin="]
        if self.fm_version:
            fm_version = [
                f"bin=Fabric Manager version is : {self.fm_version} ",
                f"deb=ii |nvidia-fabricmanager|{self.fm_version}-1",
            ]
        nvlsm_version = ["bin="]
        if self.nvlsm_version and self.nvlsm_rpm_name:
            nvlsm_version.append(f"rpm={self.nvlsm_rpm_name}|{self.nvlsm_version}")
        elif self.nvlsm_version:
            nvlsm_version.append(f"deb=ii |nvlsm|{self.nvlsm_version}-1")
        fabric = "\n--\n".join(
            f"        Fabric\n            State                             : {self.fabric[0]}\n"
            f"            Status                            : {self.fabric[1]}\n            CliqueId : 0"
            for _ in gpus
        )
        runtimes = {"runc": {"path": "runc"}}
        if self.docker_nvidia:
            runtimes["nvidia"] = {"path": "nvidia-container-runtime"}
        return {
            "gpu": (0, "\n".join(f"{i}, NVIDIA B200, {B200_MIB}" for i in gpus)),
            "topo": (0, topo_text(pairs, nics)),
            "ibstat": (0, ibstat_text(ports)),
            "ibv_devinfo": (0, ""),
            "df_nvme": (0, df_text("/tmp/data", 3000.0)),
            "df_shared": (0, df_text("/workspace", 8000.0)),
            "df_shm": (0, df_text("/dev/shm", 1.0, size_gib=64.0)),
            "cgroup_mem": (0, "max"),
            "meminfo": (0, f"MemTotal:       {2 * 1024**3 + 512 * 1024**2} kB"),
            "memlock": (0, self.memlock),
            "cpus": (0, "Cpus_allowed_list:\t0-223"),
            "node_ip": (0, f"127.0.1.1 10.20.0.{int(self.name.rsplit('-', 1)[-1])} 172.17.0.1 fe80::1"),
            "boot_id": (0, self.boot_id),
            "gpu_uuid": (0, "\n".join(f"GPU-{self.uuid_prefix}-{i}" for i in gpus)),
            "driver": (0, "\n".join(self.driver for _ in gpus)),
            "nvidia_kmod": (
                0,
                f"NVRM version: NVIDIA UNIX {flavour} for x86_64  {self.driver}  Release Build\n"
                "GCC version:  gcc version 13.3.0",
            ),
            "kernel": (0, self.kernel),
            "fm_state": (0, "\n".join(fm_state)),
            "fm_version": (0, "\n".join(fm_version)),
            "nvlsm_state": (0, "\n".join(nvlsm_state)),
            "nvlsm_version": (0, "\n".join(nvlsm_version)),
            "fabric": (0, fabric),
            "kmods": (
                0,
                "\n".join(
                    ["nvidia", "nvidia_uvm", "ib_uverbs", "mlx5_ib"] + (["nvidia_peermem"] if self.peermem else [])
                ),
            ),
            "rdma_dmabuf": (
                0,
                "dmabuf_symbol=/usr/lib/x86_64-linux-gnu/libibverbs.so.1" if self.dmabuf_symbol else "",
            ),
            "uverbs": (
                0,
                "\n".join(
                    ["rdma_cm"] + [f"uverbs{i}" for i in range(self.uverbs)] + [f"umad{i}" for i in range(self.uverbs)]
                ),
            ),
            "nvidia_ctk": (
                (0, f"NVIDIA Container Toolkit CLI version {self.ctk}\ncommit: abc")
                if self.ctk
                else (127, "bash: nvidia-ctk: command not found")
            ),
            "docker_runtimes": (0, json.dumps(runtimes)),
            "k8s_runtimes": (0, "/etc/containerd/config.toml" if self.k8s_nvidia else ""),
        }

    def answer(self, script: str) -> str:
        secs = self.sections()
        out = []
        for name in re.findall(rf"^echo '{pp.SECTION} ([A-Za-z0-9_]+)'", script, flags=re.MULTILINE):
            rc, text = secs.get(name, (127, f"bash: {name}: command not found"))
            out.append(f"{pp.SECTION} {name}\n{text}\n{pp.RC} {rc}")
        return "\n".join(out) + "\n"


class FakeSsh:
    """The probe runner over a dict of fake nodes; records concurrency and calls."""

    def __init__(self, nodes: dict[str, FakeNode], delay_s: float = 0.0):
        self.nodes, self.delay_s = nodes, delay_s
        self.calls: list[str] = []
        self.scripts: list[str] = []
        self._lock = threading.Lock()
        self.active = self.peak = 0

    def __call__(self, host: str, script: str, timeout: float) -> tuple[int, str, str]:
        with self._lock:
            self.calls.append(host)
            self.scripts.append(script)
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.delay_s:
                time.sleep(self.delay_s)
            node = self.nodes.get(host)
            if node is None or node.ssh_rc:
                return 255, "", f"ssh: connect to host {host} port 22: Connection refused"
            return 0, node.answer(script), ""
        finally:
            with self._lock:
                self.active -= 1


def cluster(n: int, **overrides_by_index) -> dict[str, FakeNode]:
    return {
        f"b200-{i + 1:02d}": FakeNode(f"b200-{i + 1:02d}", **overrides_by_index.get(f"n{i}", {})) for i in range(n)
    }


def probe(nodes: dict[str, FakeNode], **kw):
    ssh = FakeSsh(nodes, delay_s=kw.pop("delay_s", 0.0))
    return ssh, pf.probe_cluster_over_ssh(list(nodes), runner=ssh, **kw)


def evaluate(nodes: dict[str, FakeNode], *, policy: pf.HostStackPolicy | None = None, **kw) -> pf.ClusterEvaluation:
    policy = policy or pf.HostStackPolicy()
    _, records = probe(nodes, container_runtime=policy.container_runtime)
    return pf.evaluate_cluster_full(records, policy=policy, **kw)


def one_node(**fault) -> tuple[pf.ClusterEvaluation, pf.NodePreflightReport]:
    ev = evaluate(cluster(2, n1=fault))
    return ev, ev.reports["b200-02"]


def stack_failures(rep: pf.NodePreflightReport) -> list[str]:
    assert all("host GPU stack" in f for f in rep.host_stack_failures)
    return rep.host_stack_failures


# ----------------------------------------------------------------------------- module hygiene


# The standard-library-only siblings a preflight module may import: each other, the launcher's plan module (for
# the topology) and the launch guards the plan module itself imports.
STDLIB_ONLY_SIBLINGS = (
    "miles.backends.megatron_utils.prm_native_preflight",
    "miles.backends.megatron_utils.prm_native_plan",
    "miles.backends.megatron_utils.prm_launch_guards",
)
# The one optional torch import: the probe asks the trainer's own estimator for the host optimizer bill when
# torch is there and falls back to its standard-library mirror when it is not.
OPTIONAL_TORCH_IMPORT = "miles_plugins.models.kimi_k3.prm_v6.sharding"


def test_modules_import_only_the_standard_library_and_never_yeto():
    for module in (pf, pp, stack, plan_mod, launch_guards):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                roots.add((node.module or "").split(".")[0])
                if node.module and node.module.startswith("miles_plugins"):
                    assert module is pp and node.module == OPTIONAL_TORCH_IMPORT
                    assert node not in tree.body  # lazy, inside the function that tolerates its absence
                elif node.module and node.module.startswith("miles"):
                    assert node.module.startswith(STDLIB_ONLY_SIBLINGS)
        assert "yeto" not in roots
        # yaml: lazy, YAML snapshot only; miles / miles_plugins: the modules checked above
        allowed = {"__future__", "yaml", "miles", "miles_plugins"}
        assert roots - allowed <= set(sys.stdlib_module_names), module.__name__


# ----------------------------------------------------------------------------- host optimizer memory bill

TB = 10**12
PRODUCTION_LAYOUT = dict(banks_per_node=16, slots_per_bank=194 * 194, hidden_size=7168, num_mount_layers=16)


def test_host_memory_floor_matches_the_six_edp_zero1_host_optimizer_bill():
    """The memory a node needs is billed under the ownership the trainer really uses. 24 x 8 with EDP ZeRO-1
    keeps 0.28 TB of optimizer state per node; billed as if every replica held every row it is 1.66 TB, which
    the 1536 GiB floor would have let through and the node could not have held."""
    bill = pp.host_optimizer_bill(24)
    assert (bill["ep"], bill["edp"], bill["edp_world_size"], bill["zero1"]) == (32, 6, 6, True)
    assert bill["host_optimizer_bytes"] == 276_409_098_240 and round(bill["host_optimizer_bytes"] / TB, 2) == 0.28
    assert bill["required_host_memory_gib"] == bill["host_optimizer_gib"] + pp.HOST_MEMORY_HEADROOM_GIB
    assert bill["required_host_memory_gib"] < pp.MIN_HOST_MEMORY_GIB == 1536.0  # the floor covers the real need

    unsharded = pp.host_optimizer_bill(24, zero1=False)
    assert unsharded["host_optimizer_bytes"] == 1_657_573_744_640 and unsharded["edp_world_size"] == 1
    assert unsharded["host_optimizer_gib"] > pp.MIN_HOST_MEMORY_GIB  # the inversion ZeRO-1 removes
    assert unsharded["host_optimizer_bytes"] / bill["host_optimizer_bytes"] == pytest.approx(6.0, rel=1e-3)

    # 8 x 8: EP 32, EDP 2, half of every table per node
    assert pp.host_optimizer_bill(8)["host_optimizer_bytes"] == 828_874_956_800
    assert pp.host_optimizer_bill(8)["edp_world_size"] == 2
    # 4 x 8: one replica, nothing to share
    assert pp.host_optimizer_bill(4)["host_optimizer_bytes"] == unsharded["host_optimizer_bytes"]
    # one node holds every bank and both of its EDP replicas
    assert pp.host_optimizer_bill(1)["edp"] == 2
    assert pp.host_optimizer_bill(1)["host_optimizer_bytes"] == pytest.approx(4 * 1_657_573_744_640, rel=1e-3)
    assert pp.host_optimizer_bill(1, 7) is None  # no PRM-V6 topology for this shape


def test_host_optimizer_bill_is_the_trainers_own_estimate():
    """The standard-library mirror a torch-less head node uses gives the integers of
    ``sharding.estimate_host_optimizer_bytes``, the rule HostSparseAdamW allocates by."""
    sharding = pytest.importorskip("miles_plugins.models.kimi_k3.prm_v6.sharding")
    layouts = [
        dict(PRODUCTION_LAYOUT, edp_world_size=edp_world_size, stripe_width=8) for edp_world_size in (1, 2, 6)
    ] + [
        # ownership ranges that do not divide the shard evenly
        dict(banks_per_node=3, slots_per_bank=37, hidden_size=20, num_mount_layers=2, edp_world_size=6, stripe_width=4),
        dict(banks_per_node=5, slots_per_bank=101, hidden_size=8, num_mount_layers=3, edp_world_size=4, stripe_width=1),
        dict(banks_per_node=1, slots_per_bank=7, hidden_size=4, num_mount_layers=1, edp_world_size=5, stripe_width=8),
    ]
    for layout in layouts:
        owner = sharding.estimate_host_optimizer_bytes(**layout)
        assert pp._estimate_host_optimizer_bytes_stdlib(**layout) == owner, layout
        assert pp.estimate_host_optimizer_bytes(**layout) == owner, layout
    six_edp = dict(PRODUCTION_LAYOUT, edp_world_size=6, stripe_width=8)
    assert pp.host_optimizer_bill(24)["host_optimizer_bytes"] == sharding.estimate_host_optimizer_bytes(**six_edp)


def test_probe_records_carry_the_bill_and_a_production_node_that_cannot_hold_it_fails():
    _, records = probe(cluster(24))
    for record in records:
        assert record["host_optimizer_bill"]["enforced"] is True and record["host_optimizer_bill"]["edp"] == 6
        assert record["host_optimizer_bill"]["host_optimizer_bytes"] == 276_409_098_240
        assert not any("HostSparseAdamW" in failure for failure in record["probe_failures"])
    assert evaluate(cluster(24), expected_nodes=24).passed

    nodes = [{"name": f"b200-{i:02d}", "cgroup_memory_max_gib": 2560.0, "probe_failures": []} for i in range(1, 25)]
    nodes[4]["cgroup_memory_max_gib"] = 400.0  # below 257 GiB of optimizer state + 256 GiB headroom
    nodes[9].pop("probe_failures")  # an unreachable node's record may lack the list
    pp.annotate_host_memory_bill(nodes)
    assert nodes[4]["probe_failures"] == [
        "Node b200-05: host memory 400.0 GiB cannot hold the HostSparseAdamW state of EDP=6 ZeRO-1 (257.4 GiB) plus "
        "256 GiB headroom"
    ]
    assert all(not node.get("probe_failures") for index, node in enumerate(nodes) if index != 4)

    # a scaled-down cluster trains a cut-down model: the production bill is recorded, not enforced
    small = [{"name": f"n{i}", "cgroup_memory_max_gib": 64.0, "probe_failures": []} for i in range(2)]
    pp.annotate_host_memory_bill(small)
    assert all(node["host_optimizer_bill"]["enforced"] is False and node["probe_failures"] == [] for node in small)


# ----------------------------------------------------------------------------- online probe


def test_24_node_ssh_probe_parses_and_emits_24_per_node_hca_allowlists():
    # node 6 cabled its fabric on differently named HCAs: its allowlist must follow it
    odd = [f"mlx5_{i}" for i in (0, 1, 2, 3, 6, 7, 8, 9)]
    nodes = cluster(24, n5={"hca_names": odd})
    ssh, records = probe(nodes, delay_s=0.02, max_parallel=32)

    assert sorted(ssh.calls) == sorted(nodes) and len(ssh.calls) == 24  # one session per node
    assert ssh.peak > 1  # concurrent, not serial
    script = ssh.scripts[0]
    for tool in (
        "nvidia-smi --query-gpu=index,name,memory.total",
        "nvidia-smi topo -m",
        "ibstat",
        "ibv_devinfo -v",
        "df -B1 -P /tmp/data",
        "df -B1 -P /workspace",
        "/sys/fs/cgroup/memory.max",
        "/proc/meminfo",
        "ulimit -l",
        "--query-gpu=driver_version",
        "systemctl is-active nvidia-fabricmanager",
        "systemctl is-active nvlsm",
        "/proc/modules",
        "ibv_reg_dmabuf_mr",
        "nvidia-ctk --version",
        "docker info",
        "/dev/infiniband/",
        "/proc/sys/kernel/random/boot_id",
        "--query-gpu=uuid",
    ):
        assert tool in script
    for forbidden in ("rm ", "kill", "reboot", "> /", "tee ", "modprobe", "systemctl start", "systemctl restart"):
        assert forbidden not in script  # read-only probe

    rec = records[0]
    assert rec["name"] == "b200-01" and len(rec["gpus"]) == 8 and len(rec["gpu_uuids"]) == 8
    assert rec["gpus"][0]["memory_gib"] == pytest.approx(B200_MIB / 1024)
    assert rec["memlock"] == "unlimited" and rec["host_memory_source"] == "/proc/meminfo MemTotal"
    assert rec["tmp_data_free_gib"] == pytest.approx(3000.0) and rec["shm_gib"] == pytest.approx(64.0)
    hs = rec["host_stack"]
    assert hs["driver_versions"] == [DRIVER] and hs["kernel_release"] == KERNEL and hs["nvidia_open_kmod"] is True
    assert hs["fabricmanager_running"] is True and hs["fabricmanager_version"] == DRIVER
    assert hs["nvlsm_running"] is True and hs["nvlsm_version"] == "2025.06.11"
    assert hs["fabric_states"] == [["Completed", "Success"]] * 8
    assert hs["nvidia_peermem_loaded"] is True and hs["rdma_core_dmabuf"] is True
    assert hs["nvidia_ctk_version"] == "1.17.8" and hs["container_nvidia_runtime"] is True
    assert hs["uverbs_devices"][:2] == ["uverbs0", "uverbs1"] and len(hs["uverbs_devices"]) == 10

    ev = pf.evaluate_cluster_full(records, expected_nodes=24)
    assert ev.passed and ev.failures == []
    assert list(ev.reports) == list(nodes)  # host order == node rank
    doc = pf.build_report_document(ev)
    assert doc["passed"] is True and doc["cluster_failures"] == [] and len(doc["nodes"]) == 24
    for i, (name, node) in enumerate(doc["nodes"].items()):
        assert node["passed"] is True and node["failures"] == []
        assert node["node_ip"] == f"10.20.0.{i + 1}"
        assert node["nccl_ib_hca"] == node["nccl_env"]["NCCL_IB_HCA"]
        assert node["nccl_env"]["NCCL_IB_GID_INDEX"] == "0" and node["nccl_env"]["NCCL_NET_GDR_LEVEL"] == "PIX"
        assert node["nccl_env"]["NCCL_CROSS_NIC"] == "0"
        # the Ethernet storage NIC and the unused DOWN port never reach the allowlist
        assert "mlx5_bond_0" not in node["nccl_ib_hca"] and "mlx5_spare" not in node["nccl_ib_hca"]
        assert set(node["host_stack"]["checks"].values()) == {"pass"}
        assert name == f"b200-{i + 1:02d}"
    assert doc["nodes"]["b200-06"]["nccl_ib_hca"] == "=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_6,mlx5_7,mlx5_8,mlx5_9"
    assert all(doc["nodes"][n]["nccl_ib_hca"] == STD_ALLOWLIST for n in nodes if n != "b200-06")
    assert all(item["consistent"] for item in doc["consistency"].values())
    # NVLSM is numbered on its own scheme here: a warning per node, never a failure
    assert sum("NVLSM version 2025.06.11 is not numbered like the NVIDIA driver" in w for w in ev.warnings) == 24

    env = pf.build_preflight_env(ev.reports)
    assert env["cluster"]["cluster_label"] == "24x8_B200_192GPU" and env["cluster"]["world_size"] == 192
    assert env["cluster"]["master_addr"] == "10.20.0.1"  # node 0's own IPv4, not its SSH alias
    assert env["nodes"]["b200-06"]["gpu_hca_pairs"]["4"] == "mlx5_6" and env["nodes"]["b200-24"]["node_rank"] == 23


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_scaled_down_node_counts_pass(n):
    ev = evaluate(cluster(n), expected_nodes=n)
    assert ev.passed and len(ev.reports) == n


def test_unreachable_node_and_wrong_node_count_trip_the_breaker():
    nodes = cluster(4, n2={"ssh_rc": 255})
    ev = evaluate(nodes, expected_nodes=24)
    assert not ev.passed
    assert any(f.startswith("Node b200-03: SSH probe failed (rc 255)") for f in ev.failures)
    assert "Cluster has 4 nodes; PRM-V6 requires exactly 24 nodes (24x8 B200)" in ev.failures
    # the unreachable node reports its SSH failure, not a cascade of host stack lines
    assert ev.reports["b200-03"].host_stack_failures == []


# ----------------------------------------------------------------------------- IB allowlist


@pytest.mark.parametrize(
    "fault, needle, hca",
    [
        (
            {"degraded": {"mlx5_3": 100}},
            "Node b200-17: HCA mlx5_3 is degraded at 100 Gb/s (requires >= 400 Gb/s NDR) [GPU 3]",
            "mlx5_3",
        ),
        (
            {"down": ("mlx5_5",)},
            "Node b200-17: HCA mlx5_5 is in non-ACTIVE state: DOWN (physical: Polling) [GPU 5]",
            "mlx5_5",
        ),
    ],
)
def test_degraded_or_down_hca_is_excluded_from_the_allowlist_and_fails_the_node(fault, needle, hca):
    ev = evaluate(cluster(24, n16=fault), expected_nodes=24)
    assert not ev.passed
    rep = ev.reports["b200-17"]
    assert needle in rep.failures and needle in ev.failures
    assert "Node b200-17: found only 7 active 400G NDR HCAs (requires 8)" in rep.failures
    assert hca not in rep.nccl_ib_hca.lstrip("=").split(",") and len(rep.active_400g_hcas) == 7
    assert rep.passed is False and pf.build_report_document(ev)["passed"] is False
    assert [n for n, r in ev.reports.items() if not r.passed] == ["b200-17"]  # only that node
    # the outlier also shows in the cross-node summary
    assert ev.consistency["active_ib_hcas"]["values"] == {
        "8": [n for n in ev.reports if n != "b200-17"],
        "7": ["b200-17"],
    }


def test_lost_gpu_names_its_index():
    _, rep = one_node(lost_gpus=(6,))
    assert "Node b200-02: found 7 GPUs (requires 8); missing GPU indices [6]" in rep.failures
    assert "Node b200-02: GPUs [6] lack 1:1 PIX HCA affinity mapping" in rep.failures


# ----------------------------------------------------------------------------- host GPU stack


@pytest.mark.parametrize(
    "text, expected",
    [
        ("580.82.07", (580, 82, 7)),
        ("580.65.06", (580, 65, 6)),
        ("570.86", (570, 86)),
        ("580.82.07-1ubuntu1", (580, 82, 7)),
        ("Fabric Manager version is : 580.82.07", (580, 82, 7)),
        ("", None),
        ("unknown", None),
    ],
)
def test_parse_version(text, expected):
    assert stack.parse_version(text) == expected


@pytest.mark.parametrize(
    "version, ok",
    [
        ("580.82.07", True),
        ("580.82.7", True),
        ("580.82.09", True),
        ("580.95.05", True),
        ("580.105.08", True),
        ("581.0", True),
        ("590.44.01", True),
        ("580.82.06", False),
        ("580.65.06", False),
        ("580.82", False),
        ("580.9.99", False),
        ("570.172.08", False),
        ("575.57.08", False),
        ("garbage", False),
    ],
)
def test_driver_floor_is_a_tuple_comparison_not_a_string_one(version, ok):
    assert stack.version_at_least(version, pf.MIN_DRIVER_VERSION) is ok


def test_driver_below_the_xid119_fix_is_blocked_and_the_floor_passes():
    ev, rep = one_node(driver="580.65.06")
    assert not ev.passed and rep.passed is False and rep.host_stack["checks"]["driver"] == "fail"
    assert stack_failures(rep) == [
        "Node b200-02: host GPU stack: NVIDIA driver 580.65.06 < 580.82.07 "
        "(Blackwell Xid 119 is fixed from 580.82.07)"
    ]
    assert stack_failures(rep)[0] in ev.failures
    assert any(f.startswith("Cluster nodes disagree on driver_version") for f in ev.failures)

    for good in ("580.82.07", "580.95.05", "590.44.01"):
        ev = evaluate(cluster(2, n0={"driver": good}, n1={"driver": good}))
        assert ev.passed, ev.failures


def test_fabricmanager_not_running_is_blocked():
    ev, rep = one_node(fm_unit="inactive", fm_proc=False)
    assert not ev.passed and pf.build_report_document(ev)["passed"] is False
    assert stack_failures(rep) == [
        "Node b200-02: host GPU stack: nvidia-fabricmanager is not running (state: inactive)"
    ]
    assert rep.host_stack["checks"]["fabricmanager"] == "fail" and rep.host_stack["checks"]["nvlsm"] == "pass"
    assert ev.reports["b200-01"].passed is True


def test_fabricmanager_version_must_equal_the_driver():
    ev, rep = one_node(fm_version="580.65.06")
    assert not ev.passed
    assert stack_failures(rep) == [
        "Node b200-02: host GPU stack: nvidia-fabricmanager version 580.65.06 does not match NVIDIA driver 580.82.07"
    ]

    ev, rep = one_node(fm_version="")  # package not installed, daemon somehow alive
    assert any("nvidia-fabricmanager version unreadable" in f for f in stack_failures(rep))


def test_nvlink_fabric_not_completed_is_blocked():
    ev, rep = one_node(fabric=("In Progress", "N/A"))
    assert not ev.passed and rep.host_stack["checks"]["fabricmanager"] == "fail"
    assert "NVLink fabric not ready" in stack_failures(rep)[0] and "GPU 0: In Progress/N/A" in stack_failures(rep)[0]


def test_nvlsm_not_running_is_blocked():
    ev, rep = one_node(nvlsm_proc=False)
    assert not ev.passed and pf.build_report_document(ev)["passed"] is False
    assert stack_failures(rep) == ["Node b200-02: host GPU stack: NVLSM (nvlsm) is not running (state: inactive)"]
    assert rep.host_stack["checks"]["nvlsm"] == "fail"

    ev, rep = one_node(nvlsm_version=None)
    assert stack_failures(rep) == [
        "Node b200-02: host GPU stack: NVLSM (nvlsm) version unreadable (is the package installed?)"
    ]


def test_nvlsm_running_through_its_own_unit_counts():
    ev, rep = one_node(nvlsm_unit="active", nvlsm_proc=False)
    assert ev.passed and rep.host_stack["nvlsm_state"] == "active"


def test_nvlsm_numbered_like_the_driver_must_match_it():
    ev, rep = one_node(nvlsm_version="580.65.06", nvlsm_rpm_name="nvidia-nvlsm")
    assert not ev.passed
    assert stack_failures(rep) == [
        "Node b200-02: host GPU stack: NVLSM version 580.65.06 does not match NVIDIA driver 580.82.07"
    ]

    both = {"nvlsm_version": DRIVER, "nvlsm_rpm_name": "nvidia-nvlsm"}
    ev = evaluate(cluster(2, n0=both, n1=both))
    assert ev.passed and not any("NVLSM" in w for w in ev.warnings)


def test_expected_nvlsm_version_pins_a_package_on_its_own_numbering():
    nodes = cluster(2, n1={"nvlsm_version": "2025.03.1"})
    ev = evaluate(nodes, policy=pf.HostStackPolicy(expected_nvlsm_version="2025.06.11"))
    assert not ev.passed
    assert ev.reports["b200-02"].host_stack_failures == [
        "Node b200-02: host GPU stack: NVLSM version 2025.03.1 does not match the expected 2025.06.11"
    ]
    assert ev.reports["b200-01"].passed and not any("not numbered like" in w for w in ev.warnings)
    # without the pin the outlier is still called out across nodes
    ev = evaluate(nodes)
    assert any(w.startswith("Cluster nodes disagree on nvlsm_version") for w in ev.warnings)


def test_missing_peermem_passes_when_dmabuf_is_usable():
    ev, rep = one_node(peermem=False)
    assert ev.passed, ev.failures
    assert rep.host_stack["nvidia_peermem_loaded"] is False and rep.host_stack["dmabuf_available"] is True
    assert rep.host_stack["checks"]["gdr"] == "pass"


@pytest.mark.parametrize(
    "fault, why",
    [
        ({"dmabuf_symbol": False}, "rdma-core without ibv_reg_dmabuf_mr"),
        ({"kernel": "5.15.0-119-generic"}, "kernel 5.15.0-119-generic < 6.1"),
        ({"open_kmod": False}, "NVIDIA open kernel modules not detected"),
    ],
)
def test_neither_peermem_nor_dmabuf_is_blocked(fault, why):
    ev, rep = one_node(peermem=False, **fault)
    assert not ev.passed and rep.host_stack["checks"]["gdr"] == "fail"
    assert stack_failures(rep) == [
        "Node b200-02: host GPU stack: GPUDirect RDMA unavailable: nvidia_peermem is not loaded and "
        f"DMA-BUF is unusable ({why})"
    ]
    # peermem alone is enough
    ev, rep = one_node(peermem=True, **fault)
    assert rep.host_stack["checks"]["gdr"] == "pass" and rep.host_stack_failures == []


def test_container_runtime_without_nvidia_support_is_blocked():
    ev, rep = one_node(docker_nvidia=False)
    assert not ev.passed
    assert stack_failures(rep) == [
        "Node b200-02: host GPU stack: no 'nvidia' container runtime configured for docker "
        "(docker info / /etc/docker/daemon.json)"
    ]

    ev, rep = one_node(ctk=None)
    assert not ev.passed and rep.host_stack["checks"]["container"] == "fail"
    assert "nvidia-container-toolkit not found (nvidia-ctk --version)" in stack_failures(rep)[0]


def test_container_runtime_k8s_and_none():
    broken = cluster(2, n1={"docker_nvidia": False, "k8s_nvidia": False, "ctk": None})
    k8s = evaluate(broken, policy=pf.HostStackPolicy(container_runtime="k8s"))
    assert not k8s.passed
    assert any("no 'nvidia' container runtime configured for k8s" in f for f in k8s.failures)
    ssh, _ = probe(broken, container_runtime="k8s")
    assert "/etc/containerd/config.toml" in ssh.scripts[0] and "docker info" not in ssh.scripts[0]

    # docker without the nvidia runtime does not matter to a k8s node, nor to bare metal
    assert evaluate(cluster(2, n1={"docker_nvidia": False}), policy=pf.HostStackPolicy(container_runtime="k8s")).passed
    bare = evaluate(broken, policy=pf.HostStackPolicy(container_runtime="none"))
    assert bare.passed, bare.failures
    ssh, _ = probe(broken, container_runtime="none")
    assert "docker info" not in ssh.scripts[0] and "nvidia-ctk" not in ssh.scripts[0]


def test_missing_ib_devices_are_blocked():
    ev, rep = one_node(uverbs=0)
    assert not ev.passed and rep.host_stack["checks"]["ib_devices"] == "fail"
    assert stack_failures(rep) == [
        "Node b200-02: host GPU stack: no /dev/infiniband/uverbs* device (nothing to map into the container)"
    ]
    # still required on bare metal (NCCL opens the same devices)
    assert not evaluate(cluster(1, n0={"uverbs": 0}), policy=pf.HostStackPolicy(container_runtime="none")).passed

    ev, rep = one_node(uverbs=5)
    assert stack_failures(rep) == [
        "Node b200-02: host GPU stack: only 5 /dev/infiniband/uverbs* device(s) for 8 allowlisted HCA(s)"
    ]


@pytest.mark.parametrize(
    "memlock", ["64", "8192", str(128 * 1024**2)]
)  # ulimit -l prints KiB; 128 GiB is still a limit
def test_limited_memlock_is_blocked(memlock):
    ev, rep = one_node(memlock=memlock)
    assert not ev.passed and rep.memlock_unlimited is False and rep.host_stack["checks"]["memlock"] == "fail"
    assert stack_failures(rep) == [
        f"Node b200-02: host GPU stack: memlock (ulimit -l) is '{int(memlock) * 1024}'; requires 'unlimited'"
    ]
    assert ev.reports["b200-01"].memlock_unlimited is True


def test_every_host_stack_fault_is_listed_per_node_in_the_summary():
    nodes = cluster(
        24,
        n3={"driver": "580.65.06", "fm_version": "580.65.06"},
        n9={"fm_unit": "failed", "fm_proc": False},
        n20={"nvlsm_proc": False, "peermem": False, "dmabuf_symbol": False},
    )
    ev = evaluate(nodes, expected_nodes=24)
    doc = pf.build_report_document(ev)
    assert doc["passed"] is False
    assert sorted(n for n, r in doc["nodes"].items() if not r["passed"]) == ["b200-04", "b200-10", "b200-21"]
    assert len(doc["nodes"]["b200-21"]["host_stack_failures"]) == 2
    assert doc["nodes"]["b200-10"]["host_stack_failures"] == [
        "Node b200-10: host GPU stack: nvidia-fabricmanager is not running (state: failed)"
    ]
    for name in ("b200-04", "b200-10", "b200-21"):
        assert set(doc["nodes"][name]["host_stack_failures"]) <= set(doc["cluster_failures"])
    with pytest.raises(pf.PreflightBreakerError, match="nvidia-fabricmanager is not running"):
        pf.run_cluster_preflight(probe(nodes)[1], expected_nodes=24)


def test_skipped_host_stack_check_is_reported_not_silent():
    policy = pf.HostStackPolicy(skip=frozenset({"fabricmanager", "nvlsm"}))
    ev = evaluate(cluster(1, n0={"fm_unit": "inactive", "fm_proc": False, "nvlsm_proc": False}), policy=policy)
    assert ev.passed
    assert ev.reports["b200-01"].host_stack["checks"]["fabricmanager"] == "skipped"
    assert "Host GPU stack checks skipped by request: ['fabricmanager', 'nvlsm']" in ev.warnings
    with pytest.raises(ValueError, match="unknown host stack check"):
        pf.HostStackPolicy(skip=frozenset({"drivr"}))


def test_snapshot_record_without_host_stack_cannot_pass():
    _, records = probe(cluster(1))
    rec = dict(records[0])
    rec.pop("host_stack")
    rep = pf.run_node_preflight(rec)
    assert rep.passed is False
    assert rep.host_stack_failures == ["Node b200-01: host GPU stack: not probed (the node record has no host_stack)"]


# ----------------------------------------------------------------------------- cluster level


def test_two_host_entries_reaching_one_physical_box_are_blocked():
    ev = evaluate(cluster(3, n2={"boot_id": "b007-b200-01"}))
    assert not ev.passed
    assert "nodes b200-01 and b200-03 point to the same physical host: identical boot_id b007-b200-01" in ev.failures

    ev = evaluate(cluster(3, n1={"uuid_prefix": "b200-03"}))
    assert any(
        f.startswith("nodes b200-02 and b200-03 point to the same physical host: shared GPU UUID(s)")
        for f in ev.failures
    )


def test_cross_node_consistency_warns_on_kernel_and_fails_when_strict():
    nodes = cluster(24, n7={"kernel": "6.8.0-45-generic"})
    ev = evaluate(nodes, expected_nodes=24)
    assert ev.passed  # a kernel outlier alone only warns
    assert ev.consistency["kernel_release"]["consistent"] is False
    assert ev.consistency["kernel_release"]["values"]["6.8.0-45-generic"] == ["b200-08"]
    assert any(w.startswith("Cluster nodes disagree on kernel_release") and "b200-08" in w for w in ev.warnings)
    summary = pf.format_diff_summary(ev)
    assert "kernel_release         MISMATCH" in summary and "6.8.0-45-generic: 1 node(s) [b200-08]" in summary
    assert f"driver_version         {DRIVER}  [24 node(s)]" in summary

    strict = evaluate(nodes, expected_nodes=24, strict_consistency=True)
    assert not strict.passed and any(f.startswith("Cluster nodes disagree on kernel_release") for f in strict.failures)


def test_cross_node_driver_mismatch_fails_even_when_every_node_meets_the_floor():
    ev = evaluate(cluster(4, n2={"driver": "580.95.05"}))
    assert not ev.passed and all(r.passed for r in ev.reports.values())
    assert any(
        f.startswith("Cluster nodes disagree on driver_version") and "580.95.05: 1 node(s) [b200-03]" in f
        for f in ev.failures
    )


# ----------------------------------------------------------------------------- CLI


def test_cli_hostfile_writes_report_env_and_replays_offline(tmp_path, monkeypatch, capsys):
    nodes = cluster(24)
    monkeypatch.setattr(pf, "ssh_runner", lambda opts=(): FakeSsh(nodes))
    hostfile = tmp_path / "hosts"
    hostfile.write_text("# 24 x 8 B200\n" + "\n".join(f"{n} slots=8" for n in nodes) + "\n")
    out, env_dir = tmp_path / "out" / "report.json", tmp_path / "envs"

    rc = pf.main(
        [
            "--hostfile",
            str(hostfile),
            "--expected-nodes",
            "24",
            "--output",
            str(out),
            "--diff-summary",
            "--env-dir",
            str(env_dir),
            "--raw-dir",
            str(tmp_path / "raw"),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert "Cross-node consistency over 24 node(s):" in captured.out
    doc = json.loads(out.read_text())
    assert doc["schema"] == pf.REPORT_SCHEMA and doc["passed"] is True and doc["cluster_failures"] == []
    assert doc["nodes"]["b200-17"]["node_ip"] == "10.20.0.17"
    assert doc["nodes"]["b200-17"]["nccl_ib_hca"] == STD_ALLOWLIST
    env = json.loads((out.parent / "preflight_env.json").read_text())
    assert env["schema"] == pf.ENV_SCHEMA and len(env["nodes"]) == 24 and len(list(env_dir.glob("*.env"))) == 24
    exported = (env_dir / "b200-17.env").read_text()
    assert f"export NCCL_IB_HCA={STD_ALLOWLIST}" in exported and "node_rank 16" in exported

    # the recorded probes replay offline to the same verdict
    assert (
        pf.main(
            [
                "--replay-dir",
                str(tmp_path / "raw"),
                "--expected-nodes",
                "24",
                "--env-out",
                str(tmp_path / "replay_env.json"),
            ]
        )
        == 0
    )
    replay = json.loads((tmp_path / "replay_env.json").read_text())
    assert {k: v["nccl_ib_hca"] for k, v in replay["nodes"].items()} == {
        k: v["nccl_ib_hca"] for k, v in env["nodes"].items()
    }


def test_cli_failure_writes_the_report_but_no_env(tmp_path, monkeypatch, capsys):
    nodes = cluster(4, n1={"fm_unit": "inactive", "fm_proc": False}, n3={"degraded": {"mlx5_2": 100}})
    monkeypatch.setattr(pf, "ssh_runner", lambda opts=(): FakeSsh(nodes))
    out = tmp_path / "report.json"
    rc = pf.main(["--ssh-hosts", ",".join(nodes), "--output", str(out), "--env-dir", str(tmp_path / "envs")])
    err = capsys.readouterr().err
    assert rc == 1
    assert "Node b200-02: host GPU stack: nvidia-fabricmanager is not running (state: inactive)" in err
    assert "Node b200-04: HCA mlx5_2 is degraded at 100 Gb/s (requires >= 400 Gb/s NDR) [GPU 2]" in err
    doc = json.loads(out.read_text())
    assert doc["passed"] is False and doc["nodes"]["b200-02"]["passed"] is False
    assert not (tmp_path / "preflight_env.json").exists() and not (tmp_path / "envs").exists()


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
def test_cli_snapshot_json_and_yaml(tmp_path, capsys, suffix):
    _, good = probe(cluster(2))
    _, bad = probe(cluster(2, n1={"driver": "580.65.06", "fm_version": "580.65.06"}))

    def dump(records, name):
        path = tmp_path / f"{name}{suffix}"
        if suffix == ".yaml":
            yaml = pytest.importorskip("yaml")
            path.write_text(yaml.safe_dump({"nodes": records}))
        else:
            path.write_text(json.dumps({"nodes": {r["name"]: r for r in records}}))
        return str(path)

    assert pf.main(["--snapshot", dump(good, "good"), "--output", "-"]) == 0
    doc = json.loads(capsys.readouterr().out)  # '-' keeps stdout pure JSON
    assert doc["passed"] is True and doc["nodes"]["b200-02"]["nccl_ib_hca"] == STD_ALLOWLIST

    assert pf.main(["--snapshot", dump(bad, "bad"), "--output", "-"]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)["passed"] is False
    assert "NVIDIA driver 580.65.06 < 580.82.07" in captured.err
    # a rehearsal floor is an explicit flag, not a silent default
    assert (
        pf.main(["--snapshot", dump(bad, "bad2"), "--min-driver-version", "580.65.06", "--check-node", "b200-02"]) == 0
    )


def test_cli_usage_errors(tmp_path, capsys):
    assert pf.main(["--ssh-hosts", "a,b", "--snapshot", "x.json"]) == 2
    assert pf.main(["--ssh-hosts", "a,a"]) == 2
    assert pf.main(["--snapshot", str(tmp_path / "missing.json")]) == 1
    assert pf.main(["--ssh-hosts", "a", "--min-driver-version", "latest"]) == 2
    with pytest.raises(SystemExit):
        pf.main(["--ssh-hosts", "a", "--container-runtime", "podman"])
    capsys.readouterr()


# ----------------------------------------------------------------------------- parity with yeto


# Golden results of yeto/prm_v6/cluster_preflight.py (origin/main) for the same probe text:
# tests/test_prm_v6_preflight_24node.py asserts these exact allowlists and failure lines.
YETO_GOLDEN = {
    "odd_allowlist": "=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_6,mlx5_7,mlx5_8,mlx5_9",
    "degraded": "Node b200-17: HCA mlx5_3 is degraded at 100 Gb/s (requires >= 400 Gb/s NDR) [GPU 3]",
    "down": "Node b200-17: HCA mlx5_5 is in non-ACTIVE state: DOWN (physical: Polling) [GPU 5]",
    "excluded": [
        "mlx5_bond_0: Ethernet link layer",
        "mlx5_spare: no PIX GPU (HCA mlx5_spare is in non-ACTIVE state: DOWN (physical: Disabled))",
    ],
}


def _parity_cluster() -> dict[str, FakeNode]:
    odd = [f"mlx5_{i}" for i in (0, 1, 2, 3, 6, 7, 8, 9)]
    return cluster(
        24, n5={"hca_names": odd}, n16={"degraded": {"mlx5_3": 100}, "down": ("mlx5_5",)}, n20={"lost_gpus": (2,)}
    )


def test_thresholds_and_nccl_env_match_the_yeto_preflight_constants():
    t = pf.DEFAULT_THRESHOLDS
    assert (t.gpus_per_node, t.ib_hcas_per_node, t.min_ib_rate_gbps) == (8, 8, 400.0)
    assert (t.nvme_dir, t.min_nvme_free_gib, t.shared_dir, t.min_shared_free_gib) == (
        "/tmp/data",
        1800.0,
        "/workspace",
        1000.0,
    )
    assert (t.min_shm_gib, t.min_gpu_memory_gib, t.min_host_memory_gib) == (32.0, 175.0, 1536.0)
    assert t.min_memlock_bytes == 64 * GIB
    assert pf.generate_nccl_ib_hca_env(["mlx5_10", "mlx5_2", "mlx5_0"]) == {
        "NCCL_IB_HCA": "=mlx5_0,mlx5_2,mlx5_10",
        "NCCL_IB_GID_INDEX": "0",
        "NCCL_NET_GDR_LEVEL": "PIX",
        "NCCL_CROSS_NIC": "0",
    }


def test_topology_and_allowlist_derivation_match_the_yeto_golden_results():
    ev = evaluate(_parity_cluster())
    assert ev.reports["b200-06"].nccl_ib_hca == YETO_GOLDEN["odd_allowlist"]
    assert ev.reports["b200-06"].gpu_hca_pairs[4] == "mlx5_6"
    bad = ev.reports["b200-17"]
    assert YETO_GOLDEN["degraded"] in bad.failures and YETO_GOLDEN["down"] in bad.failures
    assert bad.nccl_ib_hca == "=mlx5_0,mlx5_1,mlx5_2,mlx5_4,mlx5_6,mlx5_7"
    assert bad.gpu_hca_pairs == {0: "mlx5_0", 1: "mlx5_1", 2: "mlx5_2", 4: "mlx5_4", 6: "mlx5_6", 7: "mlx5_7"}
    assert ev.reports["b200-01"].excluded_hcas == YETO_GOLDEN["excluded"]
    assert ev.reports["b200-01"].nccl_ib_hca == STD_ALLOWLIST


def test_live_parity_with_yeto_cluster_preflight_when_yeto_is_importable():
    """Same recorded probe text through both preflights: identical topology and allowlists."""
    cp = pytest.importorskip("yeto.prm_v6.cluster_preflight")
    nodes = _parity_cluster()
    fields = (
        "active_400g_hcas",
        "nccl_env",
        "gpu_hca_pairs",
        "excluded_hcas",
        "node_ip",
        "topo_affinity",
        "hcas",
        "gpus",
        "tmp_data_free_gib",
        "workspace_free_gib",
        "shm_gib",
        "cgroup_memory_max_gib",
        "cpu_affinity_mask",
        "memlock_unlimited",
    )
    for name, node in nodes.items():
        text = node.answer(pp.build_probe_script())
        ours = pf.run_node_preflight(pp.parse_node_probe_output(name, text))
        theirs = cp.run_node_preflight(cp.parse_node_probe_output(name, text))
        a, b = json.loads(json.dumps(pf.asdict(ours))), json.loads(json.dumps(cp.asdict(theirs)))
        assert {k: a[k] for k in fields} == {k: b[k] for k in fields}, name
        ours_hw = [f for f in ours.failures if "host GPU stack" not in f]
        theirs_hw = [f for f in theirs.failures if "host GPU stack" not in f and "host stack" not in f]
        assert ours_hw == theirs_hw, name
