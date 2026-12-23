"""Multi-node SSH + ``torchrun`` launcher for the PRM-V6 wave trainer, with no yeto dependency.

``python -m miles.backends.megatron_utils.prm_native_launcher {dry-run,launch,stop,terminate,status}``

Reads the same declarative wave plan as yeto (``examples/k31_prm_v6/wave_plan_24nodes.yaml``: ``cluster`` +
``launcher`` + ``parallelism`` + ``env`` + ``waves``), a host list (``--hosts`` / ``--hostfile``, line order
is ``node_rank``) and the per-node ``NCCL_IB_HCA`` allowlist (``--preflight-report`` in the cluster-preflight
format, or a plain ``--hca-map`` ``{host: hca}`` JSON). For every node it renders one static-rendezvous
``torchrun`` (``--rdzv_backend=static``, ``--node_rank`` = hostfile line) of
``miles.backends.megatron_utils.prm_cpt_trainer``. The per-node environment, ``torchrun`` argv, trainer argv,
pid file and log file are the same, item for item, as ``yeto/prm_v6/launcher.py`` renders for the same plan;
the remote shell script differs only by an explicit ``unset MILES_K31_KDA_BLOCK_FP8`` before the exports, so
a login profile cannot leak that switch into the trainer.

Process control is exact-PID only; name-pattern matching (``pkill`` / ``pgrep`` / ``killall``) is never used:

* each remote ``torchrun`` runs as ``setsid -w bash -c 'echo $$ > <pidfile>; exec torchrun ...'``, so the pid
  file holds torchrun's own PID (also its process-group id);
* ``launch`` waits on every node; the first non-zero exit is logged with its node and exit code and every node
  still running is stopped at once (remote torchrun by pid file, then the local ``ssh`` client);
* ``stop`` signals a PID only after checking that ``/proc/<pid>/cmdline`` is ``torchrun`` with this node's
  ``--node_rank=<r>`` and this run's wave/phase tag (the metrics path argument), and that the process started
  when the pid file was written (``/proc/<pid>/stat`` start time vs. pid-file mtime, against PID reuse). It
  sends ``SIGTERM`` to that one PID, waits longer than torchrun's own 30 s rank grace, then ``SIGKILL``s the
  same process and the trainer ranks it had started, each re-verified by start time.

Unsafe trainer defaults (see :mod:`miles.backends.megatron_utils.prm_launch_guards`) are refused at render
time, for ``dry-run`` and ``launch`` alike, before anything reaches a node.

Stage gates: ``--stage1-attestation`` / ``--stage2-attestation`` name the attestations yeto's gates signed; each
is verified (HMAC with ``$YETO_PRM_ATTESTATION_HMAC_KEY``, PASS, fields) and the Stage 1 one supplies the
``--opd-kl-mode`` every trainer gets. A production launch without both is not ready unless
``--allow-missing-stage-attestation`` waives it, which is logged as ``PRM_STAGE_ATTESTATION_WAIVED``.

Exit code: a first failure with one of the trainer's gate codes (OPD gate 5, long-context gate 6) is returned
as that code, any other failure as 1. ``torchrun`` itself reports a failed worker as 1, so the gate codes arrive
only through a wrapper that preserves the trainer's; the wave's ``opd_kl_report.json`` (``opd_passed``) is the
record either way.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import logging
import math
import posixpath
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from miles.backends.megatron_utils.prm_launch_guards import (
    KDA_BLOCK_FP8_ENV,
    REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV,
    TRAINER_GATE_EXIT_CODES,
    ProductionLaunchFacts,
    is_production_launch,
    production_launch_problems,
    trainer_guard_parser,
)
from miles.backends.megatron_utils.prm_native_plan import (
    DEFAULT_SSH_OPTIONS,
    TRAINER_MODULE,
    LaunchConfigError,
    LaunchError,
    ParallelTopology,
    PRMLaunchConfig,
    WaveLaunchSpec,
    derive_parallel_topology,
    load_hca_map,
    load_plan,
    load_preflight_report,
    read_hostfile,
    ssh_config_hostname,
    wave_spec_from_plan,
)
from miles.backends.megatron_utils.prm_native_remote import (
    STOP_REFUSED_RC,
    NodeStatus,
    parse_status_line,
    render_remote_status_script,
    render_remote_stop_script,
)

__all__ = [
    "DEFAULT_SSH_OPTIONS",
    "TRAINER_MODULE",
    "LaunchConfigError",
    "LaunchError",
    "ParallelTopology",
    "PRMLaunchConfig",
    "WaveLaunchSpec",
    "derive_parallel_topology",
    "load_preflight_report",
    "PRMNativeLauncher",
    "NodeLaunchSpec",
    "LaunchOutcome",
    "main",
]

logger = logging.getLogger(__name__)

LAUNCH_PHASES = ("cpt", "opd")

# ---- contract shared with yeto/prm_v6/launcher.py (tests pin these to yeto's rendering) ----------------------
B200_ACCEL_ENV: dict[str, str] = {
    "MILES_ENABLE_PRM_V6": "1",
    "MILES_K3_MOE_A2A_OVERLAP": "1",
    "MILES_PRM_BLOCK_FP8_BACKBONE": "1",
    "MILES_K31_MXFP4_REDEQUANT_BACKWARD": "1",
    REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV: "1",
    "NCCL_IB_GID_INDEX": "0",
    "NCCL_NET_GDR_LEVEL": "PIX",
    "NCCL_CROSS_NIC": "0",
    "NCCL_NVLS_ENABLE": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
}
REQUIRED_NODE_ENV_KEYS = tuple(B200_ACCEL_ENV) + ("NCCL_IB_HCA",)
CONFIG_DERIVED_ENV: dict[str, str] = {
    "MILES_PRM_BLOCK_FP8_BACKBONE": "block_fp8_backbone",
    REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV: "require_native_blackwell_accel",
}
FORBIDDEN_NODE_ENV: dict[str, str] = {
    KDA_BLOCK_FP8_ENV: "old linear_attn.py BF16-dequant path; use MILES_PRM_BLOCK_FP8_BACKBONE=1",
}
UNRESOLVED_HCA_MARKER = "<unresolved: run cluster_preflight and pass --preflight-report>"
# Interface pinning a multi-node launch must carry (plan ``env`` or --socket-ifname / --pythonpath).
MULTI_NODE_SOCKET_ENV = ("NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME")

TORCHRUN_RANK_KILL_GRACE_S = 30
TEARDOWN_MIN_WAIT_S = 45  # strictly longer than torchrun's own SIGTERM -> SIGKILL rank grace
TEARDOWN_MAX_PARALLEL = 32

SPARSE_ADAMW_PRECOMPILE_PY = (
    "from miles_plugins.optim.host_sparse_adamw import get_sparse_adamw_lib; "
    "print('sparse_adamw_avx512 ready:', get_sparse_adamw_lib()._name)"
)


# ----------------------------------------------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class NodeLaunchSpec:
    """Fully rendered launch for one host."""

    host: str
    node_rank: int
    env: dict[str, str]
    torchrun_argv: list[str]
    trainer_argv: list[str]
    remote_pidfile: str
    remote_logfile: str
    remote_script: str
    ssh_argv: list[str]
    run_tag: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def run_tag_of(config: PRMLaunchConfig, wave_id: int, phase: str) -> str:
    """The trainer argument that names one wave + phase: its metrics path (also in torchrun's cmdline)."""
    return f"{config.remote_log_dir.rstrip('/')}/wave{wave_id}_{phase}_metrics.jsonl"


def pidfile_of(config: PRMLaunchConfig, wave_id: int, phase: str, node_rank: int) -> str:
    return f"{config.remote_log_dir.rstrip('/')}/torchrun_wave{wave_id}_{phase}_node{node_rank}.pid"


def logfile_of(config: PRMLaunchConfig, wave_id: int, phase: str, node_rank: int) -> str:
    return f"{config.remote_log_dir.rstrip('/')}/torchrun_wave{wave_id}_{phase}_node{node_rank}.log"


def ssh_argv_of(config: PRMLaunchConfig, host: str, remote_script: str) -> list[str]:
    target = f"{config.ssh_user}@{host}" if config.ssh_user else host
    port = ["-p", str(config.ssh_port)] if config.ssh_port else []
    return ["ssh", *config.ssh_options, *port, target, f"bash -lc {shlex.quote(remote_script)}"]


def _validate_config(config: PRMLaunchConfig, topo: ParallelTopology) -> None:
    """The plan-level checks yeto's launcher makes in its constructor."""
    if config.checkpoint_interval < 1:
        raise LaunchConfigError(f"checkpoint_interval must be >= 1, got {config.checkpoint_interval}")
    for name, gbs in (
        ("global_batch_size", config.global_batch_size),
        ("opd_global_batch_size", config.opd_global_batch_size),
    ):
        for label, degree in (("dense DP", topo.dp), ("EDP", topo.edp)):
            if gbs <= 0 or gbs % degree != 0:
                raise LaunchConfigError(f"{name}={gbs} must be a positive multiple of {label}={degree}")
    bad = {k: FORBIDDEN_NODE_ENV[k] for k in config.extra_env if k in FORBIDDEN_NODE_ENV}
    if bad:
        raise LaunchConfigError(f"Forbidden node environment {bad}")
    derived = _derived_env(config)
    clash = {k: (v, derived[k]) for k, v in config.extra_env.items() if k in derived and str(v) != derived[k]}
    if clash:
        raise LaunchConfigError(
            f"Plan env contradicts the launcher switches (plan value, config-derived value): {clash}; "
            "set launcher.block_fp8_backbone / launcher.require_native_blackwell_accel instead"
        )


def _derived_env(config: PRMLaunchConfig) -> dict[str, str]:
    values = {
        "block_fp8_backbone": config.block_fp8_backbone,
        "require_native_blackwell_accel": config.require_native_blackwell_accel,
    }
    return {key: "1" if values[field] else "0" for key, field in CONFIG_DERIVED_ENV.items()}


class PRMNativeLauncher:
    """Render, validate, launch, watch and stop the PRM-V6 trainer on every host."""

    def __init__(
        self,
        config: PRMLaunchConfig,
        *,
        popen_fn: Callable[..., Any] | None = None,
        run_fn: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        echo: Callable[[str], None] = print,
    ) -> None:
        self.config = config
        self.topology = config.topology
        _validate_config(config, self.topology)
        self._popen = popen_fn or subprocess.Popen
        self._run = run_fn or subprocess.run
        self._sleep = sleep_fn
        self._echo = echo

    # ---- rendering (item for item as yeto/prm_v6/launcher.py) -------------------------------------------------

    def node_env(self, host: str, node_rank: int) -> dict[str, str]:
        cfg = self.config
        env: dict[str, str] = dict(B200_ACCEL_ENV)
        env.update(_derived_env(cfg))
        env.update(cfg.extra_env)
        hca = cfg.node_hca(host)
        env["NCCL_IB_HCA"] = hca if hca else UNRESOLVED_HCA_MARKER
        env.update(
            {
                "MASTER_ADDR": cfg.master_addr,
                "MASTER_PORT": str(cfg.master_port),
                "NNODES": str(cfg.num_nodes),
                "NODE_RANK": str(node_rank),
            }
        )
        return env

    def opd_kl_report_path(self, wave_id: int) -> str:
        return f"{self.config.wave_export_dir(wave_id).rstrip('/')}/{self.config.opd_kl_report_name}"

    def _phase_steps(self, wave: WaveLaunchSpec, phase: str) -> tuple[int, int, int, int]:
        """``(fill, polish, opd, global batch)``: CPT runs Fill -> Polish -> export; OPD resumes it."""
        if phase not in LAUNCH_PHASES:
            raise LaunchConfigError(f"Unknown launch phase {phase!r}; expected one of {LAUNCH_PHASES}")
        if phase == "cpt":
            return wave.fill_steps, wave.polish_steps, 0, self.config.global_batch_size
        return 0, 0, wave.opd_steps, self.config.opd_global_batch_size

    def trainer_args(self, wave: WaveLaunchSpec, phase: str) -> list[str]:
        cfg, topo = self.config, self.topology
        fill, polish, opd, gbs = self._phase_steps(wave, phase)
        if not wave.jsonl_data_path:
            raise LaunchConfigError(f"Wave {wave.wave_id} has no jsonl_data_path")
        if wave.active_banks and len({int(b) for b in wave.active_banks}) != cfg.banks_per_wave:
            raise LaunchConfigError(
                f"Wave {wave.wave_id} lists {len(set(wave.active_banks))} active banks, "
                f"banks_per_wave is {cfg.banks_per_wave}"
            )
        args = [
            "--enable-prm-v6",
            "--wave-id", str(wave.wave_id),
            "--total-waves", str(cfg.total_waves),
            "--banks-per-wave", str(cfg.banks_per_wave),
            "--hidden-size", str(cfg.hidden_size),
            "--jsonl-data", wave.jsonl_data_path,
            "--seq-len", str(cfg.seq_len),
            "--global-batch-size", str(gbs),
            "--fill-steps", str(fill),
            "--polish-steps", str(polish),
            "--opd-steps", str(opd),
            "--checkpoint-dir", cfg.wave_checkpoint_dir(wave.wave_id),
            "--export-dir", cfg.wave_export_dir(wave.wave_id),
            "--sealed-sha256-path", cfg.sealed_sha256_path,
            "--sealed-dense-state-path", cfg.sealed_dense_state_path,
            "--distributed-backend", "nccl",
            "--ep-size", str(topo.ep),
            "--dp-size", str(topo.dp),
            "--edp-size", str(topo.edp),
            "--tp-size", str(topo.tp),
            "--opd-kl-report-path", self.opd_kl_report_path(wave.wave_id),
            "--metrics-jsonl", run_tag_of(cfg, wave.wave_id, phase),
            "--lr-pre-attn", repr(float(cfg.lr_pre_attn)),
            "--opd-kl-mode", cfg.opd_kl_mode,
        ]  # fmt: skip
        if wave.active_banks:
            args += ["--prm-active-banks", ",".join(str(b) for b in sorted({int(b) for b in wave.active_banks}))]
        if cfg.hf_checkpoint:
            args += ["--hf-checkpoint", cfg.hf_checkpoint]
        if cfg.prm_router_path:
            args += ["--prm-router-path", cfg.prm_router_path]
        if phase == "cpt":
            args.append("--cpt-only")
        else:
            if not wave.opd_replay_path:
                raise LaunchConfigError(f"Wave {wave.wave_id} OPD launch needs an opd_replay_jsonl path")
            args += ["--opd-replay-jsonl", wave.opd_replay_path]
        return args + self._trailing_switches()

    def _trailing_switches(self) -> list[str]:
        cfg = self.config
        args = []
        if cfg.require_native_blackwell_accel:
            args.append("--require-native-blackwell-accel")
        if cfg.no_moe_recompute:
            args.append("--no-moe-recompute")
        if cfg.sequence_parallel and self.topology.tp > 1:
            args.append("--sequence-parallel")
        if cfg.block_fp8_backbone:
            args.append("--block-fp8-backbone")
        if cfg.sparse_grad:
            args.append("--sparse-grad")
        args += ["--checkpoint-interval", str(cfg.checkpoint_interval)]
        args.extend(cfg.extra_trainer_args)
        args.append("--resume")  # the trainer starts clean when no rank holds a checkpoint
        return args

    def remote_script(self, env: Mapping[str, str], torchrun_argv: Sequence[str], pidfile: str, logfile: str) -> str:
        """yeto's script plus ``unset MILES_K31_KDA_BLOCK_FP8`` before the exports."""
        log_dir = self.config.remote_log_dir.rstrip("/")
        exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        inner = f"echo $$ > {shlex.quote(pidfile)}; exec {shlex.join(torchrun_argv)}"
        return (
            f"set -euo pipefail; mkdir -p {shlex.quote(log_dir)}; "
            f"cd {shlex.quote(self.config.miles_root)}; unset {KDA_BLOCK_FP8_ENV}; export {exports}; "
            f"exec setsid -w bash -c {shlex.quote(inner)} >> {shlex.quote(logfile)} 2>&1"
        )

    def render_node(self, node_rank: int, wave: WaveLaunchSpec, phase: str) -> NodeLaunchSpec:
        cfg = self.config
        host = cfg.hosts[node_rank]
        env = self.node_env(host, node_rank)
        trainer_argv = self.trainer_args(wave, phase)
        torchrun_argv = [
            cfg.torchrun_bin,
            f"--nnodes={cfg.num_nodes}",
            f"--nproc_per_node={cfg.gpus_per_node}",
            f"--node_rank={node_rank}",
            f"--master_addr={cfg.master_addr}",
            f"--master_port={cfg.master_port}",
            "--rdzv_backend=static",
            "-m",
            cfg.trainer_module,
            *trainer_argv,
        ]
        pidfile = pidfile_of(cfg, wave.wave_id, phase, node_rank)
        logfile = logfile_of(cfg, wave.wave_id, phase, node_rank)
        script = self.remote_script(env, torchrun_argv, pidfile, logfile)
        return NodeLaunchSpec(
            host=host,
            node_rank=node_rank,
            env=env,
            torchrun_argv=torchrun_argv,
            trainer_argv=trainer_argv,
            remote_pidfile=pidfile,
            remote_logfile=logfile,
            remote_script=script,
            ssh_argv=ssh_argv_of(cfg, host, script),
            run_tag=run_tag_of(cfg, wave.wave_id, phase),
        )

    def render_all(self, wave: WaveLaunchSpec, phase: str) -> list[NodeLaunchSpec]:
        """Every node's launch; refuses unsafe trainer defaults before anything is started."""
        specs = [self.render_node(r, wave, phase) for r in range(self.config.num_nodes)]
        problems = self.production_problems(specs)
        if problems:
            raise LaunchConfigError("Unsafe PRM-V6 production launch:\n  - " + "\n  - ".join(problems))
        return specs

    def render_precompile(self, host: str) -> list[str]:
        cfg = self.config
        script = (
            f"set -euo pipefail; cd {shlex.quote(cfg.miles_root)}; "
            f"{shlex.quote(cfg.python_bin)} -c {shlex.quote(SPARSE_ADAMW_PRECOMPILE_PY)}"
        )
        return ssh_argv_of(cfg, host, script)

    # ---- validation -------------------------------------------------------------------------------------------

    def production_problems(self, specs: Sequence[NodeLaunchSpec]) -> list[str]:
        """The trainer's production guards applied to each rendered node (argv + env), plus ``--resume``."""
        problems: list[str] = []
        for spec in specs:
            args, _ = trainer_guard_parser().parse_known_args(spec.trainer_argv)
            node_problems = [] if args.resume else ["--resume is missing: a relaunch would not continue the wave"]
            if is_production_launch(
                synthetic_smoke=args.synthetic_smoke,
                random_init_for_smoke=args.random_init_for_smoke,
                stage2_benchmark_steps=args.stage2_benchmark_steps,
            ):
                facts = ProductionLaunchFacts(
                    checkpoint_interval=args.checkpoint_interval,
                    export_dir=args.export_dir,
                    sealed_sha256_path=args.sealed_sha256_path,
                    sealed_dense_state_path=args.sealed_dense_state_path,
                    sparse_grad=args.sparse_grad,
                    global_batch_size=args.global_batch_size,
                    dense_dp=self.topology.dp,
                    require_native_blackwell_accel=args.require_native_blackwell_accel,
                    multi_node=self.config.num_nodes > 1,
                    wave_id=args.wave_id,
                )
                node_problems += production_launch_problems(facts, spec.env)
            problems += [p for p in node_problems if p not in problems]
        return problems

    def readiness_problems(self, specs: Sequence[NodeLaunchSpec]) -> list[str]:
        """What a real launch needs beyond a valid render (``dry-run`` reports these, ``launch`` refuses)."""
        cfg = self.config
        problems: list[str] = []
        unresolved = [s.host for s in specs if s.env.get("NCCL_IB_HCA", "") in ("", UNRESOLVED_HCA_MARKER)]
        if unresolved:
            problems.append(
                f"NCCL_IB_HCA is unresolved on {len(unresolved)} node(s) {unresolved[:4]}: pass --preflight-report "
                "or --hca-map"
            )
        if not cfg.hf_checkpoint:
            problems.append("no --hf-checkpoint: set launcher.hf_checkpoint or bootstrap.weights.local_dir")
        unverified = cfg.unverified_stage_attestations
        if unverified and self._is_production(specs) and not cfg.allow_missing_stage_attestation:
            problems.append(
                f"no verified attestation for {unverified}: pass --stage1-attestation / --stage2-attestation, or "
                "waive the gate on record with --allow-missing-stage-attestation"
            )
        for spec in specs:
            missing = [k for k in REQUIRED_NODE_ENV_KEYS if not spec.env.get(k)]
            if missing:
                problems.append(f"node {spec.host} misses required env {missing}")
        env0 = specs[0].env if specs else {}
        if cfg.num_nodes > 1:
            missing_if = [k for k in MULTI_NODE_SOCKET_ENV if not env0.get(k)]
            if missing_if:
                problems.append(f"{missing_if} unset: pin the bootstrap interface (plan env or --socket-ifname)")
        first_path = (env0.get("PYTHONPATH") or "").split(":")[0]
        if posixpath.normpath(first_path or ".") != posixpath.normpath(cfg.miles_root):
            problems.append(
                f"PYTHONPATH={env0.get('PYTHONPATH', '<unset>')!r} does not start with miles_root {cfg.miles_root}: "
                "an older miles in the image could be imported (plan env PYTHONPATH or --pythonpath)"
            )
        return problems

    @staticmethod
    def _is_production(specs: Sequence[NodeLaunchSpec]) -> bool:
        """Whether the rendered trainer is a production run (not a smoke test or a Stage 2 benchmark)."""
        if not specs:
            return False
        args, _ = trainer_guard_parser().parse_known_args(specs[0].trainer_argv)
        return is_production_launch(
            synthetic_smoke=args.synthetic_smoke,
            random_init_for_smoke=args.random_init_for_smoke,
            stage2_benchmark_steps=args.stage2_benchmark_steps,
        )

    def stage_attestation_waiver(self, specs: Sequence[NodeLaunchSpec]) -> dict[str, Any] | None:
        """The audit record of a production launch that goes ahead without a verified attestation, else None."""
        cfg = self.config
        unverified = cfg.unverified_stage_attestations
        if not (unverified and cfg.allow_missing_stage_attestation and self._is_production(specs)):
            return None
        return {
            "waived_by": "--allow-missing-stage-attestation",
            "unverified": unverified,
            "run_tag": specs[0].run_tag,
            "opd_kl_mode": cfg.opd_kl_mode,
            "hosts": len(cfg.hosts),
        }

    def selfcheck_table(self) -> list[str]:
        topo, cfg = self.topology, self.config
        rows = [
            f"cluster       : {topo.num_nodes} nodes x {topo.gpus_per_node} GPUs = {topo.world_size}",
            f"parallelism   : EP={topo.ep} EDP={topo.edp} DP={topo.dp} TP={topo.tp} PP={topo.pp}",
            f"rendezvous    : static {cfg.master_addr}:{cfg.master_port} (node_rank = hostfile order; "
            f"MASTER_ADDR from {cfg.master_addr_source})",
            f"batch         : CPT {cfg.global_batch_size} x {cfg.seq_len}, OPD {cfg.opd_global_batch_size} x {cfg.seq_len}",
            f"checkpoint    : every {cfg.checkpoint_interval} steps under {cfg.checkpoint_root}",
            f"export        : {cfg.export_root}; sealed {cfg.sealed_sha256_path} + {cfg.sealed_dense_state_path}",
            f"torchrun      : {cfg.torchrun_bin}",
            f"stage gates   : {cfg.stage_attestation_status}"
            f"{' (missing ones WAIVED)' if cfg.allow_missing_stage_attestation else ''}; "
            f"opd_kl_mode={cfg.opd_kl_mode} lr_pre_attn={cfg.lr_pre_attn!r}",
        ]
        unresolved = [h for h in cfg.hosts if not cfg.node_hca(h)]
        rows.append(f"NCCL_IB_HCA   : per node ({len(unresolved)} unresolved of {len(cfg.hosts)})")
        return rows

    # ---- execution ------------------------------------------------------------------------------------------

    def teardown_wait_s(self) -> int:
        return max(int(math.ceil(max(0.0, float(self.config.teardown_grace_s)))), TEARDOWN_MIN_WAIT_S)

    def _ssh_run(self, argv: list[str], timeout: float) -> Any:
        return self._run(argv, capture_output=True, text=True, check=False, timeout=timeout)

    def _parallel(self, fn: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
        if not items:
            return []
        workers = min(len(items), TEARDOWN_MAX_PARALLEL)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="prm-native") as pool:
            return list(pool.map(fn, items))

    def check_master_addr(self) -> None:
        cfg = self.config
        if cfg.master_addr_source != "hosts[0]":
            return
        resolved = ssh_config_hostname(cfg.hosts[0], self._run, cfg.ssh_user, cfg.ssh_options, cfg.ssh_port)
        if resolved is not None and resolved.strip().lower() != cfg.hosts[0].strip().lower():
            raise LaunchError(
                f"MASTER_ADDR would be {cfg.hosts[0]!r}, but ssh -G maps it to HostName {resolved!r} (an SSH alias "
                "the other nodes cannot rendezvous on); set launcher.master_addr / --master-addr to node 0's IP"
            )

    def node_status(self, spec: NodeLaunchSpec) -> NodeStatus:
        script = render_remote_status_script(spec.remote_pidfile, spec.run_tag, spec.node_rank)
        try:
            proc = self._ssh_run(ssh_argv_of(self.config, spec.host, script), timeout=60)
        except Exception as err:  # noqa: BLE001 - an unreachable node is a status, not a crash
            return NodeStatus(spec.host, spec.node_rank, "unreachable", str(err))
        return parse_status_line(spec.host, spec.node_rank, str(proc.stdout or ""))

    def status(self, specs: Sequence[NodeLaunchSpec]) -> list[NodeStatus]:
        return self._parallel(self.node_status, list(specs))

    def stop_node(self, spec: NodeLaunchSpec) -> int:
        """Stop this run's torchrun on one node by its verified PID; the ssh exit code (3: refused)."""
        script = render_remote_stop_script(spec.remote_pidfile, spec.run_tag, spec.node_rank, self.teardown_wait_s())
        try:
            proc = self._ssh_run(ssh_argv_of(self.config, spec.host, script), timeout=self.teardown_wait_s() + 60)
        except Exception as err:  # noqa: BLE001 - keep tearing down the other nodes
            logger.warning("Remote stop on %s failed: %s", spec.host, err)
            return -1
        out = str(proc.stdout or "").strip()
        if out:
            self._echo(f"[stop] node_rank={spec.node_rank} host={spec.host}: {out}")
        return int(proc.returncode or 0)

    def stop(self, specs: Sequence[NodeLaunchSpec]) -> dict[str, int]:
        return dict(zip([s.host for s in specs], self._parallel(self.stop_node, list(specs)), strict=True))

    def _precompile(self) -> None:
        def one(host: str) -> tuple[str, Any]:
            return host, self._run(self.render_precompile(host), capture_output=True, text=True, check=False)

        for host, proc in self._parallel(one, list(self.config.hosts)):
            if proc.returncode != 0:
                raise LaunchError(f"sparse_adamw_avx512 precompile failed on {host}: {str(proc.stderr)[-500:]}")

    def _check_ready(self, specs: Sequence[NodeLaunchSpec]) -> None:
        problems = self.readiness_problems(specs)
        if problems:
            raise LaunchError("PRM-V6 launch is not ready:\n  - " + "\n  - ".join(problems))
        self.check_master_addr()
        live = [s for s in self.status(specs) if s.state == "running"]
        if live:
            raise LaunchError(
                f"{len(live)} node(s) still run this wave/phase (e.g. {live[0].host} pid {live[0].pid}); "
                "`stop` it before relaunching"
            )

    def launch(self, wave: WaveLaunchSpec, phase: str) -> LaunchOutcome:
        """Start every node, wait for all; on the first non-zero exit stop every node still running."""
        specs = self.render_all(wave, phase)
        for row in self.selfcheck_table():
            self._echo(f"[prm-v6 selfcheck] {row}")
        self._check_ready(specs)
        waiver = self.stage_attestation_waiver(specs)
        if waiver is not None:
            logger.warning("PRM_STAGE_ATTESTATION_WAIVED %s", json.dumps(waiver))
            self._echo(f"[launch] stage attestation gate WAIVED: {json.dumps(waiver)}")
        if self.config.precompile_sparse_adamw:
            self._precompile()
        started = time.time()
        procs: dict[int, Any] = {}
        try:
            for spec in specs:
                procs[spec.node_rank] = self._popen(spec.ssh_argv, stdin=subprocess.DEVNULL)
            outcome = self._watch(specs, procs)
        except BaseException:
            self._teardown(specs, procs, exited={})
            raise
        outcome.elapsed_s = time.time() - started
        return outcome

    def _watch(self, specs: Sequence[NodeLaunchSpec], procs: Mapping[int, Any]) -> LaunchOutcome:
        returncodes: dict[int, int] = {}
        while len(returncodes) < len(specs):
            for spec in specs:
                if spec.node_rank in returncodes:
                    continue
                rc = procs[spec.node_rank].poll()
                if rc is None:
                    continue
                returncodes[spec.node_rank] = int(rc)
                if rc != 0:
                    return self._fail_fast(specs, procs, returncodes, failed=spec)
            if len(returncodes) < len(specs):
                self._sleep(self.config.poll_interval_s)
        return LaunchOutcome(specs=list(specs), returncodes={s.host: returncodes[s.node_rank] for s in specs})

    def _fail_fast(
        self, specs: Sequence[NodeLaunchSpec], procs: Mapping[int, Any], exited: dict[int, int], failed: NodeLaunchSpec
    ) -> LaunchOutcome:
        rc = exited[failed.node_rank]
        logger.error(
            "PRM-V6 first failure: node_rank=%d host=%s exit code %d (log %s); tearing down every other node",
            failed.node_rank, failed.host, rc, failed.remote_logfile,
        )  # fmt: skip
        self._echo(f"[launch] FIRST FAILURE node_rank={failed.node_rank} host={failed.host} rc={rc}")
        torn_down = self._teardown(specs, procs, exited=exited)
        return LaunchOutcome(
            specs=list(specs),
            returncodes={s.host: exited[s.node_rank] for s in specs if s.node_rank in exited},
            first_failure=(failed.host, failed.node_rank, rc),
            torn_down=torn_down,
        )

    def _teardown(
        self, specs: Sequence[NodeLaunchSpec], procs: Mapping[int, Any], exited: Mapping[int, int]
    ) -> list[str]:
        """Stop every node that has not exited: remote torchrun by verified PID, then our own ssh client."""
        running = [s for s in specs if s.node_rank in procs and s.node_rank not in exited]

        def one(spec: NodeLaunchSpec) -> str:
            self.stop_node(spec)
            _stop_local_client(procs[spec.node_rank], grace_s=self.config.teardown_grace_s)
            return spec.host

        return self._parallel(one, running)


@dataclasses.dataclass
class LaunchOutcome:
    specs: list[NodeLaunchSpec]
    returncodes: dict[str, int]
    first_failure: tuple[str, int, int] | None = None  # (host, node_rank, exit code)
    torn_down: list[str] = dataclasses.field(default_factory=list)
    elapsed_s: float = 0.0


def _stop_local_client(proc: Any, *, grace_s: float) -> None:
    """Our own ``ssh`` child, by its Popen handle (exact PID)."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=max(grace_s, 1.0))
    except subprocess.TimeoutExpired:
        proc.kill()


# ----------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m miles.backends.megatron_utils.prm_native_launcher",
        description="PRM-V6 multi-node launcher (static rendezvous, exact-PID stop; no yeto dependency).",
    )
    parser.add_argument("command", choices=["dry-run", "launch", "stop", "terminate", "status"])
    parser.add_argument("--plan", required=True, help="Wave plan (YAML or JSON), same schema as yeto's.")
    parser.add_argument("--wave", type=int, required=True, help="Wave id (1-4).")
    parser.add_argument("--phase", choices=LAUNCH_PHASES, default="cpt")
    hosts = parser.add_mutually_exclusive_group()
    hosts.add_argument("--hosts", help="Comma-separated hosts in node-rank order.")
    hosts.add_argument("--hostfile", help="One host per line; line order is node_rank.")
    parser.add_argument("--preflight-report", help="Cluster-preflight JSON (per-node NCCL_IB_HCA and node_ip).")
    parser.add_argument("--hca-map", help="JSON {host: NCCL_IB_HCA}; overrides the preflight allowlist.")
    parser.add_argument("--master-addr", help="Node 0's rendezvous address (launcher.master_addr).")
    parser.add_argument("--torchrun-bin", help="torchrun or a wrapper such as /opt/prm/bin/torchrun-docker.")
    parser.add_argument("--socket-ifname", help="Sets NCCL_SOCKET_IFNAME and GLOO_SOCKET_IFNAME on every node.")
    parser.add_argument("--pythonpath", help="Sets PYTHONPATH on every node (must start with miles_root).")
    parser.add_argument("--stage1-attestation", help="Stage 1 MoE-gate attestation; verified, supplies --opd-kl-mode.")
    parser.add_argument("--stage2-attestation", help="Stage 2 calibration attestation; verified.")
    parser.add_argument(
        "--allow-missing-stage-attestation",
        action="store_true",
        help="Launch production without both attestations; the waiver is logged for audit.",
    )
    parser.add_argument("--dry-run", action="store_true", help="With launch: render and validate only.")
    parser.add_argument("--json", action="store_true", help="dry-run: print the rendered nodes as JSON.")
    return parser


def config_from_cli(args: argparse.Namespace, plan: Mapping[str, Any]) -> PRMLaunchConfig:
    hosts = [h.strip() for h in args.hosts.split(",") if h.strip()] if args.hosts else None
    if args.hostfile:
        hosts = read_hostfile(args.hostfile)
    overrides: dict[str, Any] = {}
    if args.master_addr:
        overrides["master_addr"] = args.master_addr
    if args.torchrun_bin:
        overrides["torchrun_bin"] = args.torchrun_bin
    extra_env = dict((plan.get("launcher") or {}).get("extra_env") or {})
    if args.socket_ifname:
        extra_env.update({k: args.socket_ifname for k in MULTI_NODE_SOCKET_ENV})
    if args.pythonpath:
        extra_env["PYTHONPATH"] = args.pythonpath
    if extra_env:
        overrides["extra_env"] = extra_env
    if args.hca_map:
        overrides["nccl_ib_hca_per_node"] = load_hca_map(args.hca_map)
    if args.stage1_attestation:
        overrides["stage1_attestation_path"] = args.stage1_attestation
    if args.stage2_attestation:
        overrides["stage2_attestation_path"] = args.stage2_attestation
    if args.allow_missing_stage_attestation:
        overrides["allow_missing_stage_attestation"] = True
    return PRMLaunchConfig.from_plan(
        plan, hosts=hosts, preflight_report_path=args.preflight_report, overrides=overrides
    )


def _print_dry_run(launcher: PRMNativeLauncher, specs: Sequence[NodeLaunchSpec], as_json: bool) -> None:
    readiness = launcher.readiness_problems(specs)
    waiver = launcher.stage_attestation_waiver(specs)
    if as_json:
        doc = {
            "nodes": [s.to_dict() for s in specs],
            "readiness_problems": readiness,
            "stage_attestations": dict(launcher.config.stage_attestation_status),
            "stage_attestation_waiver": waiver,
        }
        print(json.dumps(doc, indent=2))
        return
    for row in launcher.selfcheck_table():
        print(f"[prm-v6 selfcheck] {row}")
    for spec in specs:
        print(f"[dry-run] node_rank={spec.node_rank} host={spec.host} pidfile={spec.remote_pidfile}")
        print(f"[dry-run]   env: {' '.join(f'{k}={shlex.quote(v)}' for k, v in spec.env.items())}")
        print(f"[dry-run]   torchrun: {shlex.join(spec.torchrun_argv)}")
        print(f"[dry-run]   ssh: {shlex.join(spec.ssh_argv)}")
    print("[dry-run] production guards: PASS")
    if waiver is not None:
        print(f"[dry-run] stage attestation gate WAIVED: {json.dumps(waiver)}")
    for problem in readiness:
        print(f"[dry-run] launch readiness: BLOCKED: {problem}")
    if not readiness:
        print("[dry-run] launch readiness: PASS")
    print("Dry run complete: no SSH, no process started.")


def main(argv: Sequence[str] | None = None, *, launcher_kwargs: Mapping[str, Any] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_cli_parser().parse_args(argv)
    command = "dry-run" if args.command == "launch" and args.dry_run else args.command
    try:
        plan = load_plan(args.plan)
        config = config_from_cli(args, plan)
        launcher = PRMNativeLauncher(config, **dict(launcher_kwargs or {}))
        wave = wave_spec_from_plan(plan, args.wave, config)
        if command in ("stop", "terminate", "status"):
            # Pid files and run tags only: a stop never re-validates the plan's trainer flags.
            specs = [launcher.render_node(r, wave, args.phase) for r in range(config.num_nodes)]
        else:
            specs = launcher.render_all(wave, args.phase)
    except (LaunchConfigError, LaunchError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    if command == "dry-run":
        _print_dry_run(launcher, specs, args.json)
        return 0
    if command == "status":
        for st in launcher.status(specs):
            print(f"node_rank={st.node_rank} host={st.host} {st.state} {st.detail}")
        return 0
    if command in ("stop", "terminate"):
        codes = launcher.stop(specs)
        refused = sorted(h for h, rc in codes.items() if rc == STOP_REFUSED_RC)
        failed = sorted(h for h, rc in codes.items() if rc not in (0, STOP_REFUSED_RC))
        print(f"stop: {len(codes) - len(refused) - len(failed)} ok, refused {refused}, failed {failed}")
        return 0 if not refused and not failed else 1
    try:
        outcome = launcher.launch(wave, args.phase)
    except (LaunchConfigError, LaunchError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    if outcome.first_failure:
        host, rank, rc = outcome.first_failure
        print(f"launch FAILED: first failure node_rank={rank} host={host} rc={rc}; tore down {outcome.torn_down}")
        if rc in TRAINER_GATE_EXIT_CODES:  # the trainer's own verdict: hand it to the caller unchanged
            print(f"trainer gate exit code {rc}: {TRAINER_GATE_EXIT_CODES[rc]}", file=sys.stderr)
            return rc
        return 1
    print(f"launch complete: {len(outcome.returncodes)} nodes exited 0 in {outcome.elapsed_s:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
