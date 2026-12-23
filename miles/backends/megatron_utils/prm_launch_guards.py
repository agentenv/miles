"""Production-launch guards for the PRM-V6 wave trainer, shared by the trainer and the native launcher.

Standard library only: ``prm_native_launcher`` imports this on a head node without torch, and
``prm_cpt_trainer._main_megatron`` runs the same checks on every rank before the model is built or a weight
is loaded.

A *production* launch is any real-model run that is not a smoke or benchmark: ``--synthetic-smoke``,
``--random-init-for-smoke`` and ``--stage2-benchmark-steps > 0`` are exempt. A production launch is refused
when any trainer default that is unsafe at 24 x 8 B200 scale was left in place:

* ``--checkpoint-interval`` below :data:`MIN_PRODUCTION_CHECKPOINT_INTERVAL` (the trainer default 5 writes a
  ~0.83 TB NVMe snapshot every ~100 s);
* ``--export-dir`` (or a sealed pre_attn path) on node-local ``/tmp`` in a multi-node run: rank 0 merges every
  rank's export parts there, and Waves 2-4 read the sealed files on every rank;
* no ``--sealed-sha256-path`` / ``--sealed-dense-state-path`` (Wave 1 would not persist its sealed pre_attn
  where Waves 2-4 look for it);
* no ``--sparse-grad`` (dense PRM-table grads are ~69 GB per mounted layer);
* ``--global-batch-size`` missing or not a multiple of the dense DP (``world / (TP * PP)``);
* ``MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL=1`` and ``--require-native-blackwell-accel`` not set together;
* ``MILES_K31_KDA_BLOCK_FP8`` present in the environment at all (old ``linear_attn.py`` BF16-dequant path).

The module also owns what the trainer and the launcher must agree on without importing each other: the
``--lr-pre-attn`` production default, the OPD KL modes, the trainer's gate exit codes, and the verification of
the Stage 1 / Stage 2 attestations yeto's gates sign (same canonical JSON and HMAC as
``yeto/prm_v6/stage1_moe_gate.py``).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import hmac
import json
import os
import posixpath
from collections.abc import Mapping, Sequence
from typing import Any

MIN_PRODUCTION_CHECKPOINT_INTERVAL = 50
# Same names as miles_plugins.models.linear_attn.KDA_BLOCK_FP8_ENV and
# miles_plugins.kernels.mxfp4_transpose_mxfp8.REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV (a test pins them).
KDA_BLOCK_FP8_ENV = "MILES_K31_KDA_BLOCK_FP8"
REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV = "MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL"
# Directories that are node-local on every cluster we launch on (never shared between hosts).
NODE_LOCAL_DIRS = ("/tmp", "/var/tmp", "/dev/shm", "/private/tmp", "/run/user")

# pre_attn learning rate of Wave 1 Polish / OPD: 1e-4 (the Reader's) disturbs q_lora -> DSA Indexer.
DEFAULT_LR_PRE_ATTN = 1.5e-5
OPD_KL_MODES = ("reverse_kl", "forward_kl", "jsd")
DEFAULT_OPD_KL_MODE = "forward_kl"

# Exit codes of prm_cpt_trainer.main() for a wave that ran but may not be taken as completed.
EXIT_OPD_GATE_FAILED = 5  # OPD KL above the threshold, no token distilled, or the replay ran dry
EXIT_LONG_CONTEXT_GATE_FAILED = 6  # Wave 1: the long-context regression report blocks the seal
TRAINER_GATE_EXIT_CODES = {
    EXIT_OPD_GATE_FAILED: "OPD gate failed: the wave is not completed; add replay samples and relaunch with --resume",
    EXIT_LONG_CONTEXT_GATE_FAILED: (
        "long-context gate blocked the Wave 1 seal; provide a passing report and relaunch with --resume"
    ),
}

# Trainer defaults of the flags these guards read (a test pins them to prm_cpt_trainer.build_arg_parser()).
TRAINER_DEFAULTS: dict[str, object] = {
    "checkpoint_interval": 5,
    "export_dir": "/tmp/prm_export",
    "sealed_sha256_path": None,
    "sealed_dense_state_path": None,
    "sparse_grad": False,
    "global_batch_size": None,
    "tp_size": 1,
    "pp_size": 1,
    "wave_id": 1,
    "require_native_blackwell_accel": False,
    "stage2_benchmark_steps": 0,
    "random_init_for_smoke": False,
    "synthetic_smoke": False,
    "resume": False,
    "lr_pre_attn": DEFAULT_LR_PRE_ATTN,
    "opd_kl_mode": DEFAULT_OPD_KL_MODE,
}


class ProductionLaunchRefused(SystemExit):
    """A production launch kept an unsafe default; raised before any weight is loaded."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__(
            "PRM-V6 production launch refused before loading weights:\n  - " + "\n  - ".join(self.problems)
        )


def is_node_local_path(path: str | None) -> bool:
    """``True`` for a path inside one of :data:`NODE_LOCAL_DIRS` (``/tmp/x``, ``/tmp``; not ``/tmpfs``)."""
    if not path:
        return False
    norm = posixpath.normpath(str(path))
    return any(norm == d or norm.startswith(d + "/") for d in NODE_LOCAL_DIRS)


def is_production_launch(
    *, synthetic_smoke: bool = False, random_init_for_smoke: bool = False, stage2_benchmark_steps: int = 0
) -> bool:
    """Real weights and a real wave: neither a smoke test nor a Stage 2 benchmark."""
    return not synthetic_smoke and not random_init_for_smoke and int(stage2_benchmark_steps or 0) <= 0


@dataclasses.dataclass(frozen=True)
class ProductionLaunchFacts:
    """What the production guards look at, whether read from trainer args or from a rendered argv."""

    checkpoint_interval: int
    export_dir: str
    sealed_sha256_path: str | None
    sealed_dense_state_path: str | None
    sparse_grad: bool
    global_batch_size: int | None
    dense_dp: int
    require_native_blackwell_accel: bool
    multi_node: bool
    wave_id: int = 1


def production_launch_problems(facts: ProductionLaunchFacts, env: Mapping[str, str]) -> list[str]:
    """Every unsafe default of a production launch, as one message per problem naming the flag to set."""
    problems: list[str] = []
    if facts.checkpoint_interval is None or int(facts.checkpoint_interval) < MIN_PRODUCTION_CHECKPOINT_INTERVAL:
        problems.append(
            f"--checkpoint-interval {facts.checkpoint_interval} < {MIN_PRODUCTION_CHECKPOINT_INTERVAL}: the trainer "
            "default 5 writes a ~0.83 TB NVMe snapshot every 5 steps; pass --checkpoint-interval 250"
        )
    if facts.multi_node:
        for flag, value in (
            ("--export-dir", facts.export_dir),
            ("--sealed-sha256-path", facts.sealed_sha256_path),
            ("--sealed-dense-state-path", facts.sealed_dense_state_path),
        ):
            if is_node_local_path(value):
                problems.append(
                    f"{flag} {value} is on node-local storage in a multi-node run: every rank must see it; "
                    "use the shared filesystem (e.g. /workspace/prm_waves/...)"
                )
    for flag, value in (
        ("--sealed-sha256-path", facts.sealed_sha256_path),
        ("--sealed-dense-state-path", facts.sealed_dense_state_path),
    ):
        if not value:
            problems.append(
                f"{flag} is not set: Wave {facts.wave_id} would not persist / find the sealed pre_attn where "
                "Waves 2-4 load it; pass it explicitly (shared storage)"
            )
    if not facts.sparse_grad:
        problems.append("--sparse-grad is not set: dense PRM-table gradients are ~69 GB per mounted layer")
    if facts.global_batch_size is None:
        problems.append("--global-batch-size is not set")
    elif facts.dense_dp < 1 or int(facts.global_batch_size) % int(facts.dense_dp) != 0:
        problems.append(
            f"--global-batch-size {facts.global_batch_size} is not a multiple of the dense DP {facts.dense_dp} "
            "(world / (TP * PP)); --allow-gbs-round-down is not accepted in production"
        )
    env_native = env.get(REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV) == "1"
    if env_native != bool(facts.require_native_blackwell_accel):
        problems.append(
            f"{REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV}={env.get(REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV, '<unset>')} and "
            f"--require-native-blackwell-accel={'on' if facts.require_native_blackwell_accel else 'off'} are not "
            f"paired: set both ({REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV}=1 with the flag) or neither"
        )
    if KDA_BLOCK_FP8_ENV in env:
        problems.append(
            f"{KDA_BLOCK_FP8_ENV}={env[KDA_BLOCK_FP8_ENV]!r} is set: it selects the old linear_attn.py "
            "BF16-dequant path; unset it and use --block-fp8-backbone / MILES_PRM_BLOCK_FP8_BACKBONE=1"
        )
    return problems


def trainer_guard_parser() -> argparse.ArgumentParser:
    """The subset of ``prm_cpt_trainer.build_arg_parser()`` the guards read, with the trainer's defaults."""
    parser = argparse.ArgumentParser(add_help=False)
    d = TRAINER_DEFAULTS
    parser.add_argument("--checkpoint-interval", type=int, default=d["checkpoint_interval"])
    parser.add_argument("--export-dir", type=str, default=d["export_dir"])
    parser.add_argument("--sealed-sha256-path", type=str, default=d["sealed_sha256_path"])
    parser.add_argument("--sealed-dense-state-path", type=str, default=d["sealed_dense_state_path"])
    parser.add_argument("--sparse-grad", action="store_true")
    parser.add_argument("--global-batch-size", type=int, default=d["global_batch_size"])
    parser.add_argument("--tp-size", type=int, default=d["tp_size"])
    parser.add_argument("--pp-size", type=int, default=d["pp_size"])
    parser.add_argument("--wave-id", type=int, default=d["wave_id"])
    parser.add_argument("--require-native-blackwell-accel", action="store_true")
    parser.add_argument("--stage2-benchmark-steps", type=int, default=d["stage2_benchmark_steps"])
    parser.add_argument("--random-init-for-smoke", action="store_true")
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--lr-pre-attn", type=float, default=d["lr_pre_attn"])
    parser.add_argument("--opd-kl-mode", choices=list(OPD_KL_MODES), default=d["opd_kl_mode"])
    return parser


def facts_from_trainer_args(
    args: argparse.Namespace, *, world_size: int, local_world_size: int
) -> ProductionLaunchFacts:
    """Facts of a parsed trainer namespace on a rank (``WORLD_SIZE`` / ``LOCAL_WORLD_SIZE`` from torchrun)."""
    model_parallel = max(int(args.tp_size) * int(args.pp_size), 1)
    dense_dp = world_size // model_parallel if world_size % model_parallel == 0 else 0
    return ProductionLaunchFacts(
        checkpoint_interval=args.checkpoint_interval,
        export_dir=args.export_dir,
        sealed_sha256_path=args.sealed_sha256_path,
        sealed_dense_state_path=args.sealed_dense_state_path,
        sparse_grad=bool(args.sparse_grad),
        global_batch_size=args.global_batch_size,
        dense_dp=dense_dp,
        require_native_blackwell_accel=bool(args.require_native_blackwell_accel),
        multi_node=world_size > max(local_world_size, 1),
        wave_id=int(args.wave_id),
    )


def check_trainer_production_launch(args: argparse.Namespace, env: Mapping[str, str] | None = None) -> list[str]:
    """Trainer-side entry: ``[]`` when not a production launch or when nothing is unsafe; raises otherwise."""
    if not is_production_launch(
        synthetic_smoke=bool(args.synthetic_smoke),
        random_init_for_smoke=bool(args.random_init_for_smoke),
        stage2_benchmark_steps=int(args.stage2_benchmark_steps or 0),
    ):
        return []
    env = os.environ if env is None else env
    world_size = int(env.get("WORLD_SIZE", "1"))
    local_world_size = int(env.get("LOCAL_WORLD_SIZE", str(world_size)))
    problems = production_launch_problems(
        facts_from_trainer_args(args, world_size=world_size, local_world_size=local_world_size), env
    )
    if problems:
        raise ProductionLaunchRefused(problems)
    return []


# ----------------------------------------------------------------------------------------------------------------
# Stage 1 / Stage 2 attestations (signed by yeto/prm_v6/stage1_moe_gate.py and stage2_k31_calibration.py)
# ----------------------------------------------------------------------------------------------------------------

ATTESTATION_HMAC_KEY_ENV = "YETO_PRM_ATTESTATION_HMAC_KEY"
ATTESTATION_SIGNATURE_FIELD = "attestation_sha256"
STAGE1_ATTESTATION_STAGE = "stage1_moe_gate"
STAGE2_ATTESTATION_STAGE = "stage2_k31_calibration"


class StageAttestationError(ValueError):
    """A Stage 1 / Stage 2 attestation is missing, unsigned, altered or not a PASS."""


def attestation_signature(payload: Mapping[str, Any], secret_key: str) -> str:
    """HMAC-SHA256 of the payload's canonical JSON (sorted keys, no whitespace), as yeto's gates sign it."""
    canonical = json.dumps(dict(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(secret_key.encode("utf-8"), canonical, hashlib.sha256).hexdigest()


def load_verified_stage_attestation(
    path: str, *, stage: str, secret_key: str | None = None, env: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """The attestation at ``path`` once it is shown to be a keyed, unaltered PASS of ``stage``.

    The key is ``secret_key``, else ``$YETO_PRM_ATTESTATION_HMAC_KEY``; without one nothing is accepted (the
    unkeyed SHA-256 yeto writes without a key can be recomputed by anyone who edits the file).
    """
    env = os.environ if env is None else env
    key = secret_key or env.get(ATTESTATION_HMAC_KEY_ENV)
    if not key:
        raise StageAttestationError(
            f"{stage} attestation {path}: no HMAC key; set {ATTESTATION_HMAC_KEY_ENV} to the key the gate signed with"
        )
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as err:
        raise StageAttestationError(f"{stage} attestation not found: {path}") from err
    except (OSError, ValueError) as err:
        raise StageAttestationError(f"{stage} attestation {path} is unreadable: {err}") from err
    if not isinstance(data, dict):
        raise StageAttestationError(f"{stage} attestation {path} is not a JSON object")
    if data.get("stage") != stage or data.get("status") != "PASS":
        raise StageAttestationError(
            f"attestation {path} is not a PASS of {stage}: stage={data.get('stage')!r} status={data.get('status')!r}"
        )
    stored = data.get(ATTESTATION_SIGNATURE_FIELD)
    payload = {name: value for name, value in data.items() if name != ATTESTATION_SIGNATURE_FIELD}
    if not isinstance(stored, str) or not hmac.compare_digest(stored, attestation_signature(payload, key)):
        raise StageAttestationError(
            f"{stage} attestation {path}: HMAC signature is missing or does not match (altered content or another key)"
        )
    return data


def stage1_selected_kl_mode(attestation: Mapping[str, Any]) -> str:
    """The KL mode the Stage 1 gate selected, after checking the fields a launch relies on (``model``,
    ``hardware``, ``selected_candidate.kl_mode``)."""
    for name in ("model", "hardware"):
        value = attestation.get(name)
        if not isinstance(value, str) or not value.strip():
            raise StageAttestationError(f"Stage 1 attestation field {name!r} is missing or empty")
    selected = attestation.get("selected_candidate")
    kl_mode = selected.get("kl_mode") if isinstance(selected, Mapping) else None
    if kl_mode not in OPD_KL_MODES:
        raise StageAttestationError(
            f"Stage 1 attestation selected_candidate.kl_mode {kl_mode!r} is not one of {OPD_KL_MODES}"
        )
    return str(kl_mode)
