"""Wave-plan, host and preflight inputs of the PRM-V6 native launcher (standard library + optional PyYAML).

The plan schema, topology derivation, preflight-report rules, launcher keys and step derivation are the same
as yeto's ``yeto/prm_v6/launcher.py`` / ``wave_orchestrator.py``, so one plan renders identically in both.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from miles.backends.megatron_utils.prm_launch_guards import (
    DEFAULT_LR_PRE_ATTN,
    DEFAULT_OPD_KL_MODE,
    OPD_KL_MODES,
    STAGE1_ATTESTATION_STAGE,
    STAGE2_ATTESTATION_STAGE,
    StageAttestationError,
    load_verified_stage_attestation,
    stage1_selected_kl_mode,
)

logger = logging.getLogger(__name__)

TRAINER_MODULE = "miles.backends.megatron_utils.prm_cpt_trainer"

DEFAULT_SSH_OPTIONS: list[str] = [
    "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=accept-new",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=6",
]  # fmt: skip


class LaunchConfigError(ValueError):
    """The plan, the derived topology or a trainer flag is invalid or unsafe."""


class LaunchError(RuntimeError):
    """A launch could not start, or a node failed."""


# ----------------------------------------------------------------------------------------------------------------
# Topology
# ----------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ParallelTopology:
    """``ep * edp == dp * tp * pp == world_size``; TP stays inside a node."""

    num_nodes: int
    gpus_per_node: int
    ep: int
    edp: int
    dp: int
    tp: int
    pp: int = 1

    @property
    def world_size(self) -> int:
        return self.num_nodes * self.gpus_per_node


def validate_parallel_topology(topo: ParallelTopology) -> None:
    if topo.num_nodes < 1 or topo.gpus_per_node < 1:
        raise LaunchConfigError(f"Invalid cluster shape {topo.num_nodes}x{topo.gpus_per_node}")
    if topo.pp != 1:
        raise LaunchConfigError(f"PRM-V6 trainer requires PP=1, got PP={topo.pp}")
    if topo.ep * topo.edp != topo.world_size:
        raise LaunchConfigError(f"EP={topo.ep} x EDP={topo.edp} != world size {topo.world_size}")
    if topo.dp * topo.tp * topo.pp != topo.world_size:
        raise LaunchConfigError(f"DP={topo.dp} x TP={topo.tp} x PP={topo.pp} != world size {topo.world_size}")
    if topo.tp < 1 or topo.gpus_per_node % topo.tp != 0:
        raise LaunchConfigError(f"TP={topo.tp} must divide gpus_per_node={topo.gpus_per_node}")
    if topo.ep % topo.tp != 0:
        raise LaunchConfigError(f"EP={topo.ep} must be a multiple of TP={topo.tp}")


def derive_parallel_topology(num_nodes: int, gpus_per_node: int) -> ParallelTopology:
    """24x8 -> EP=32 EDP=6 DP=24 TP=8; 8x8 -> EP=32 EDP=2 DP=8 TP=8; 1x8 -> EP=4 EDP=2 DP=8 TP=1."""
    if num_nodes < 1 or gpus_per_node < 1:
        raise LaunchConfigError(f"Invalid cluster shape {num_nodes}x{gpus_per_node}")
    world = num_nodes * gpus_per_node
    if num_nodes == 1:
        if gpus_per_node % 2 != 0:
            raise LaunchConfigError(f"Single-node launch needs an even GPU count, got {gpus_per_node}")
        ep, tp = gpus_per_node // 2, 1
    elif world % 32 == 0:
        ep, tp = 32, gpus_per_node
    else:
        ep, tp = world, gpus_per_node
    topo = ParallelTopology(num_nodes, gpus_per_node, ep=ep, edp=world // ep, dp=world // tp, tp=tp)
    validate_parallel_topology(topo)
    return topo


# ----------------------------------------------------------------------------------------------------------------
# Inputs: preflight report / HCA map, hosts, plan
# ----------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PreflightInfo:
    hca_allowlist: dict[str, str]
    node_ips: dict[str, str]


def _preflight_nodes(path: Path, data: Any) -> dict[str, Any]:
    """The node mapping of a cluster-preflight report; refuses a report without a passing cluster verdict."""
    if isinstance(data, dict) and ("passed" in data or "cluster_failures" in data or "schema" in data):
        failures = data.get("cluster_failures")
        if failures is None or not isinstance(failures, list):
            raise LaunchConfigError(f"Preflight report {path} has no cluster_failures list")
        if failures:
            raise LaunchConfigError(
                f"Preflight report {path} lists {len(failures)} cluster failure(s): {failures[0]!r}"
            )
        if data.get("passed") is not True:
            raise LaunchConfigError(f"Preflight report {path}: cluster preflight did not pass")
    elif isinstance(data, dict) and "nodes" not in data:
        logger.warning("Preflight report %s is a legacy per-node mapping without a cluster verdict", path)
    nodes: Any = data.get("nodes", data) if isinstance(data, dict) else data
    if isinstance(nodes, list):
        nodes = {str(n.get("node_name") or n.get("name")): n for n in nodes if isinstance(n, dict)}
    if not isinstance(nodes, dict):
        raise LaunchConfigError(f"Preflight report {path} has no node mapping")
    return nodes


def load_preflight_report(path: str | Path) -> PreflightInfo:
    """Per-node ``NCCL_IB_HCA`` and ``node_ip`` of a cluster-preflight JSON report (same rules as yeto's)."""
    p = Path(path)
    if not p.is_file():
        raise LaunchConfigError(f"Preflight report not found: {p}")
    allowlist: dict[str, str] = {}
    node_ips: dict[str, str] = {}
    for name, report in _preflight_nodes(p, json.loads(p.read_text(encoding="utf-8"))).items():
        if not isinstance(report, dict):
            continue
        if report.get("passed") is False:
            raise LaunchConfigError(f"Preflight report {p}: node {name} did not pass preflight")
        hca = (report.get("nccl_env") or {}).get("NCCL_IB_HCA") or report.get("nccl_ib_hca")
        if hca:
            allowlist[str(name)] = str(hca)
        if report.get("node_ip"):
            node_ips[str(name)] = str(report["node_ip"])
    return PreflightInfo(hca_allowlist=allowlist, node_ips=node_ips)


def load_hca_map(path: str | Path) -> dict[str, str]:
    """A plain ``{host: "=mlx5_0,..."}`` JSON map."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(isinstance(v, str) and v for v in data.values()):
        raise LaunchConfigError(f"--hca-map {path} must be a JSON object of host -> non-empty NCCL_IB_HCA")
    return {str(k): v for k, v in data.items()}


def read_hostfile(path: str | Path) -> list[str]:
    """One host per line, node-rank order; ``#`` comments and anything after the first token are ignored."""
    p = Path(path)
    if not p.is_file():
        raise LaunchConfigError(f"Hostfile not found: {p}")
    lines = [ln.split("#", 1)[0].strip() for ln in p.read_text(encoding="utf-8").splitlines()]
    return [ln.split()[0] for ln in lines if ln]


def load_plan(path: str | Path) -> dict[str, Any]:
    """A YAML (needs PyYAML) or JSON wave plan."""
    p = Path(path)
    if not p.is_file():
        raise LaunchConfigError(f"Plan file not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return json.loads(text) or {}
    try:
        import yaml  # optional: only YAML plans need it
    except ImportError:
        try:
            return json.loads(text) or {}
        except json.JSONDecodeError as err:
            raise LaunchConfigError(f"{p} is YAML but PyYAML is not installed") from err
    return yaml.safe_load(text) or {}


def ssh_config_hostname(
    host: str,
    run_fn: Callable[..., Any],
    ssh_user: str = "",
    ssh_options: Sequence[str] = (),
    ssh_port: int | None = None,
) -> str | None:
    """The ``HostName`` ``ssh -G`` maps ``host`` to, or ``None`` when it cannot tell."""
    if shutil.which("ssh") is None:
        return None
    port = ["-p", str(ssh_port)] if ssh_port else []
    argv = ["ssh", "-G", *ssh_options, *port, f"{ssh_user}@{host}" if ssh_user else host]
    try:
        proc = run_fn(argv, capture_output=True, text=True, check=False, timeout=15)
    except Exception as err:  # noqa: BLE001 - an unprobeable alias is reported, not fatal
        logger.warning("ssh -G %s failed: %s", host, err)
        return None
    if proc.returncode != 0:
        return None
    for line in str(proc.stdout or "").splitlines():
        key, _, value = line.strip().partition(" ")
        if key.lower() == "hostname" and value.strip():
            return value.strip()
    return None


# ----------------------------------------------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class WaveLaunchSpec:
    wave_id: int
    jsonl_data_path: str
    fill_steps: int
    polish_steps: int
    opd_steps: int
    opd_replay_path: str = ""
    active_banks: list[int] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class PRMLaunchConfig:
    """Cluster, trainer and environment settings; the init fields are exactly the plan's ``launcher`` keys.

    ``stage1_attestation_path`` / ``stage2_attestation_path`` name the attestations yeto's Stage 1 MoE gate and
    Stage 2 calibration signed. A path that is given is verified at construction (HMAC, PASS, fields), and a
    verified Stage 1 attestation supplies ``opd_kl_mode``; an ``opd_kl_mode`` set to another value is refused.
    Without both attestations a production launch is not ready unless ``allow_missing_stage_attestation``
    waives it, which the launcher records.
    """

    hosts: list[str]
    gpus_per_node: int = 8
    master_addr: str = ""
    master_port: int = 29500
    ssh_user: str = ""
    ssh_port: int | None = None
    ssh_options: list[str] = dataclasses.field(default_factory=lambda: list(DEFAULT_SSH_OPTIONS))
    torchrun_bin: str = "torchrun"
    python_bin: str = "python3"
    trainer_module: str = TRAINER_MODULE
    miles_root: str = "/opt/miles"
    remote_log_dir: str = "/tmp/data/yeto_prm_logs"
    hidden_size: int = 7168
    seq_len: int = 8192
    global_batch_size: int = 2040
    opd_global_batch_size: int = 480
    total_waves: int = 4
    banks_per_wave: int = 64
    checkpoint_root: str = "/tmp/data/prm_ckpt"
    export_root: str = "/workspace/prm_waves"
    sealed_sha256_path: str = "/workspace/prm_waves/sealed_pre_attn_sha256.json"
    sealed_dense_state_path: str = "/workspace/prm_waves/sealed_pre_attn_dense.pt"
    hf_checkpoint: str = ""
    prm_router_path: str = ""
    opd_kl_report_name: str = "opd_kl_report.json"
    require_native_blackwell_accel: bool = True
    no_moe_recompute: bool = True
    sequence_parallel: bool = False
    block_fp8_backbone: bool = True
    sparse_grad: bool = True
    lr_pre_attn: float = DEFAULT_LR_PRE_ATTN
    opd_kl_mode: str = ""  # "": the verified Stage 1 attestation's selected mode, else DEFAULT_OPD_KL_MODE
    stage1_attestation_path: str = ""
    stage2_attestation_path: str = ""
    allow_missing_stage_attestation: bool = False
    checkpoint_interval: int = 250
    parallelism: ParallelTopology | None = None
    extra_env: dict[str, str] = dataclasses.field(default_factory=dict)
    extra_trainer_args: list[str] = dataclasses.field(default_factory=list)
    preflight_report_path: str | None = None
    nccl_ib_hca_default: str = ""
    nccl_ib_hca_per_node: dict[str, str] = dataclasses.field(default_factory=dict)
    precompile_sparse_adamw: bool = True
    pid_state_dir: str = "/tmp/data/yeto_prm_state/launcher"
    poll_interval_s: float = 5.0
    teardown_grace_s: float = 30.0
    master_addr_source: str = dataclasses.field(default="", init=False)
    # "stage1" / "stage2" -> "verified" | "missing"
    stage_attestation_status: dict[str, str] = dataclasses.field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.hosts = [str(h).strip() for h in self.hosts if str(h).strip()]
        if not self.hosts:
            raise LaunchConfigError("PRMLaunchConfig needs at least one host")
        if len(set(self.hosts)) != len(self.hosts):
            raise LaunchConfigError(f"Duplicate hosts in launch config: {self.hosts}")
        node_ips: dict[str, str] = {}
        if self.preflight_report_path:
            info = load_preflight_report(self.preflight_report_path)
            node_ips = info.node_ips
            if not self.nccl_ib_hca_per_node:
                self.nccl_ib_hca_per_node = info.hca_allowlist
        if self.master_addr:
            self.master_addr_source = "explicit"
        elif node_ips.get(self.hosts[0]):
            self.master_addr, self.master_addr_source = node_ips[self.hosts[0]], "preflight_node_ip"
        else:
            self.master_addr, self.master_addr_source = self.hosts[0], "hosts[0]"
        self._verify_stage_attestations()

    def _verify_stage_attestations(self) -> None:
        """Verify the attestations that were named and settle ``opd_kl_mode`` (see the class docstring)."""
        selected_kl_mode = ""
        for name, stage, path in (
            ("stage1", STAGE1_ATTESTATION_STAGE, self.stage1_attestation_path),
            ("stage2", STAGE2_ATTESTATION_STAGE, self.stage2_attestation_path),
        ):
            if not path:
                self.stage_attestation_status[name] = "missing"
                continue
            try:
                attestation = load_verified_stage_attestation(path, stage=stage)
                if name == "stage1":
                    selected_kl_mode = stage1_selected_kl_mode(attestation)
            except StageAttestationError as err:
                raise LaunchConfigError(str(err)) from err
            self.stage_attestation_status[name] = "verified"
        if selected_kl_mode and self.opd_kl_mode and self.opd_kl_mode != selected_kl_mode:
            raise LaunchConfigError(
                f"launcher.opd_kl_mode={self.opd_kl_mode!r} contradicts the Stage 1 attestation's selected "
                f"kl_mode {selected_kl_mode!r} ({self.stage1_attestation_path})"
            )
        self.opd_kl_mode = self.opd_kl_mode or selected_kl_mode or DEFAULT_OPD_KL_MODE
        if self.opd_kl_mode not in OPD_KL_MODES:
            raise LaunchConfigError(f"launcher.opd_kl_mode must be one of {OPD_KL_MODES}, got {self.opd_kl_mode!r}")
        if not float(self.lr_pre_attn) > 0:
            raise LaunchConfigError(f"launcher.lr_pre_attn must be positive, got {self.lr_pre_attn!r}")

    @property
    def unverified_stage_attestations(self) -> list[str]:
        return sorted(name for name, status in self.stage_attestation_status.items() if status != "verified")

    @property
    def num_nodes(self) -> int:
        return len(self.hosts)

    @property
    def topology(self) -> ParallelTopology:
        derived = derive_parallel_topology(self.num_nodes, self.gpus_per_node)
        if self.parallelism is None:
            return derived
        validate_parallel_topology(self.parallelism)
        if (self.parallelism.num_nodes, self.parallelism.gpus_per_node) != (self.num_nodes, self.gpus_per_node):
            raise LaunchConfigError(f"Configured parallelism is not for {self.num_nodes}x{self.gpus_per_node}")
        if self.parallelism != derived:
            raise LaunchConfigError(f"Configured parallelism {self.parallelism} differs from the derived {derived}")
        return self.parallelism

    def wave_checkpoint_dir(self, wave_id: int) -> str:
        return f"{self.checkpoint_root.rstrip('/')}/wave_{wave_id}"

    def wave_export_dir(self, wave_id: int) -> str:
        return f"{self.export_root.rstrip('/')}/wave_{wave_id}_int4_g32"

    def node_hca(self, host: str) -> str:
        return self.nccl_ib_hca_per_node.get(host) or self.nccl_ib_hca_default

    @classmethod
    def from_plan(
        cls,
        plan: Mapping[str, Any],
        *,
        hosts: Sequence[str] | None = None,
        preflight_report_path: str | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> PRMLaunchConfig:
        """Same construction as yeto's ``PRMLaunchConfig.from_plan``; ``overrides`` are CLI launcher keys."""
        cluster = dict(plan.get("cluster") or {})
        launcher = {**dict(plan.get("launcher") or {}), **dict(overrides or {})}
        host_list = list(hosts) if hosts else list(cluster.get("hosts") or [])
        if not host_list:
            raise LaunchConfigError("No hosts: set cluster.hosts in the plan or pass --hosts/--hostfile")
        declared = cluster.get("num_nodes")
        if declared is not None and int(declared) != len(host_list):
            raise LaunchConfigError(f"cluster.num_nodes={declared} but {len(host_list)} hosts were given")
        gpus_per_node = int(cluster.get("gpus_per_node", 8))
        known = {f.name for f in dataclasses.fields(cls) if f.init}
        unknown = sorted(set(launcher) - known)
        if unknown:
            raise LaunchConfigError(f"Unknown launcher keys in plan: {unknown}")
        kwargs: dict[str, Any] = dict(launcher)
        kwargs.update(_storage_defaults(cluster, kwargs))
        weights_dir = ((plan.get("bootstrap") or {}).get("weights") or {}).get("local_dir")
        if not kwargs.get("hf_checkpoint") and weights_dir:
            kwargs["hf_checkpoint"] = str(weights_dir)
        env = {str(k): str(v) for k, v in (plan.get("env") or {}).items()}
        env.update({str(k): str(v) for k, v in (kwargs.pop("extra_env", None) or {}).items()})
        if preflight_report_path:
            kwargs["preflight_report_path"] = preflight_report_path
        par = plan.get("parallelism") or {}
        if par and "sequence_parallel" in par:
            kwargs.setdefault("sequence_parallel", bool(par["sequence_parallel"]))
        parallelism = _plan_parallelism(par, len(host_list), gpus_per_node)
        return cls(hosts=host_list, gpus_per_node=gpus_per_node, parallelism=parallelism, extra_env=env, **kwargs)


def _storage_defaults(cluster: Mapping[str, Any], given: Mapping[str, Any]) -> dict[str, str]:
    storage = cluster.get("storage") or {}
    local_nvme = str(storage.get("local_nvme_dir", "/tmp/data")).rstrip("/")
    workspace = str(storage.get("workspace_shared_dir", "/workspace")).rstrip("/")
    defaults = {
        "checkpoint_root": f"{local_nvme}/prm_ckpt",
        "remote_log_dir": f"{local_nvme}/yeto_prm_logs",
        "pid_state_dir": f"{local_nvme}/yeto_prm_state/launcher",
        "export_root": f"{workspace}/prm_waves",
        "sealed_sha256_path": f"{workspace}/prm_waves/sealed_pre_attn_sha256.json",
        "sealed_dense_state_path": f"{workspace}/prm_waves/sealed_pre_attn_dense.pt",
    }
    return {k: v for k, v in defaults.items() if k not in given}


def _plan_parallelism(par: Mapping[str, Any], num_nodes: int, gpus_per_node: int) -> ParallelTopology | None:
    if not par:
        return None
    world = num_nodes * gpus_per_node
    ep, tp, pp = int(par["ep"]), int(par["tp"]), int(par.get("pp", 1))
    return ParallelTopology(
        num_nodes=num_nodes,
        gpus_per_node=gpus_per_node,
        ep=ep,
        edp=int(par.get("edp", world // ep)),
        dp=int(par.get("dp", world // (tp * pp))),
        tp=tp,
        pp=pp,
    )


def _plan_wave_banks(entry: Mapping[str, Any]) -> list[int]:
    """``banks: [lo, hi]`` is an inclusive range; any other list is the bank ids themselves."""
    b_range = entry.get("banks", [0, 63])
    if isinstance(b_range, list) and len(b_range) == 2 and all(isinstance(b, int) for b in b_range):
        return list(range(b_range[0], b_range[1] + 1))
    return list(b_range)


def _ceil_steps(tokens: float, tokens_per_step: int) -> int:
    return int(math.ceil(tokens / tokens_per_step)) if tokens > 0 else 0


def wave_spec_from_plan(plan: Mapping[str, Any], wave_id: int, config: PRMLaunchConfig) -> WaveLaunchSpec:
    """One wave's trainer inputs (token budgets -> steps, rounded up), as yeto's ``wave_launch_spec``."""
    key = f"wave_{wave_id}"
    entry = (plan.get("waves") or {}).get(key)
    if entry is None:
        raise LaunchConfigError(f"Configuration for {key} is missing.")
    plan_wave_id = int(entry.get("wave_id", wave_id))
    cpt_per_step = config.seq_len * config.global_batch_size
    opd_per_step = config.seq_len * (config.opd_global_batch_size or config.global_batch_size)
    if cpt_per_step <= 0 or opd_per_step <= 0:
        raise LaunchConfigError("seq_len and the global batch sizes must be positive")
    cpt_steps = _ceil_steps(float(entry.get("cpt_tokens_budget", 100e9)), cpt_per_step)
    opd_steps = _ceil_steps(float(entry.get("opd_tokens_budget", 1.0e9)), opd_per_step)
    if plan_wave_id == 1:
        fill = int(math.ceil(cpt_steps * float(entry.get("fill_fraction", 0.50 if key == "wave_1" else 1.0))))
        polish = max(cpt_steps - fill, 0)
    else:
        fill, polish = cpt_steps, 0
    workspace = str((plan.get("cluster") or {}).get("storage", {}).get("workspace_shared_dir", "/workspace"))
    replay = str(entry.get("opd_replay_jsonl") or entry.get("opd_replay_path") or "") or str(
        PurePosixPath(workspace) / "prm_opd" / f"wave_{plan_wave_id}_opd_rollouts.jsonl"
    )

    def _override(name: str, derived: int) -> int:
        return int(entry[name]) if entry.get(name) is not None else derived

    return WaveLaunchSpec(
        wave_id=plan_wave_id,
        jsonl_data_path=str(entry.get("jsonl_data_path", "")),
        fill_steps=_override("fill_steps", fill),
        polish_steps=_override("polish_steps", polish),
        opd_steps=_override("opd_steps", opd_steps),
        opd_replay_path=replay,
        active_banks=_plan_wave_banks(entry),
    )
