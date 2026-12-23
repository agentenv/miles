"""PRM-V6 native launcher (no yeto) and the production-launch guards it shares with the trainer.

* 24-node static-rendezvous rendering, ``node_rank`` = hostfile line, per-node ``NCCL_IB_HCA``;
* item-for-item parity with ``yeto/prm_v6/launcher.py``: a self-contained golden that always runs, plus a
  direct comparison against yeto's own renderer when a yeto checkout is available locally (skipped in CI);
* the seven unsafe production defaults, refused by the launcher and by the trainer, smoke modes exempt;
* fail-fast: one of 24 nodes exits non-zero -> the other 23 are torn down, first failure recorded;
* exact-PID stop: cmdline / run tag / start-time verification, never ``pkill`` / ``pgrep``.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from miles.backends.megatron_utils import prm_launch_guards as guards
from miles.backends.megatron_utils import prm_native_launcher as nl
from miles.backends.megatron_utils import prm_native_plan as plan_mod
from miles.backends.megatron_utils import prm_native_remote as remote

HOSTS_24 = [f"b200-{i}" for i in range(1, 25)]
B200_HCAS = [f"mlx5_{i}" for i in range(8)]

# The production plan of yeto examples/k31_prm_v6/wave_plan_24nodes.yaml, minus comments and the sections the
# launcher does not read (acceleration, schedule, gates, stage5).
PLAN_24 = {
    "cluster": {
        "num_nodes": 24,
        "gpus_per_node": 8,
        "hosts": HOSTS_24,
        "storage": {"local_nvme_dir": "/tmp/data", "workspace_shared_dir": "/workspace"},
    },
    "parallelism": {"ep": 32, "edp": 6, "dp": 24, "tp": 8, "pp": 1, "sequence_parallel": True},
    "env": {"MILES_K3_ATTN_RES_FUSED": "1", "MILES_K3_SITU_TRITON": "1"},
    "launcher": {
        "master_port": 29500,
        "torchrun_bin": "torchrun",
        "python_bin": "python3",
        "trainer_module": "miles.backends.megatron_utils.prm_cpt_trainer",
        "miles_root": "/opt/miles",
        "hidden_size": 7168,
        "seq_len": 8192,
        "global_batch_size": 2040,
        "opd_global_batch_size": 480,
        "total_waves": 4,
        "banks_per_wave": 64,
        "checkpoint_root": "/tmp/data/prm_ckpt",
        "export_root": "/workspace/prm_waves",
        "sealed_sha256_path": "/workspace/prm_waves/sealed_pre_attn_sha256.json",
        "sealed_dense_state_path": "/workspace/prm_waves/sealed_pre_attn_dense.pt",
        "hf_checkpoint": "",
        "prm_router_path": "/workspace/prm_attestations/router_hyb13.pt",
        "opd_kl_report_name": "opd_kl_report.json",
        "require_native_blackwell_accel": True,
        "no_moe_recompute": True,
        "block_fp8_backbone": True,
        "sparse_grad": True,
        "checkpoint_interval": 250,
        "precompile_sparse_adamw": True,
        "nccl_ib_hca_default": "",
    },
    "bootstrap": {"weights": {"local_dir": "/workspace/prm_models/k31_pro"}},
    "waves": {
        f"wave_{w}": {
            "wave_id": w,
            "banks": [64 * (w - 1), 64 * w - 1],
            "cpt_tokens_budget": 100000000000,
            "opd_tokens_budget": 1000000000,
            "fill_fraction": 0.50 if w == 1 else 1.00,
            "jsonl_data_path": f"/workspace/prm_data/wave_{w}/*.jsonl",
            "opd_replay_jsonl": f"/workspace/prm_opd/wave_{w}_opd_rollouts.jsonl",
            "active_banks_count": 64,
        }
        for w in (1, 2, 3, 4)
    },
}

# What yeto/prm_v6/launcher.py (origin/main) renders for PLAN_24, wave 1 CPT, node 0 / node 23, with the
# preflight report written by ``_write_preflight`` (golden captured from yeto's renderer), plus the two flags
# every production trainer now gets explicitly: the pre_attn learning rate and the OPD KL mode.
LR_AND_KL_MODE_ARGV = ["--lr-pre-attn", "1.5e-05", "--opd-kl-mode", "forward_kl"]
GOLDEN_ENV_BASE = {
    "MILES_ENABLE_PRM_V6": "1",
    "MILES_K3_MOE_A2A_OVERLAP": "1",
    "MILES_PRM_BLOCK_FP8_BACKBONE": "1",
    "MILES_K31_MXFP4_REDEQUANT_BACKWARD": "1",
    "MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL": "1",
    "NCCL_IB_GID_INDEX": "0",
    "NCCL_NET_GDR_LEVEL": "PIX",
    "NCCL_CROSS_NIC": "0",
    "NCCL_NVLS_ENABLE": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "MILES_K3_ATTN_RES_FUSED": "1",
    "MILES_K3_SITU_TRITON": "1",
}


def _golden_env(node_rank: int) -> dict[str, str]:
    return {
        **GOLDEN_ENV_BASE,
        "NCCL_IB_HCA": _hca_of(node_rank),
        "MASTER_ADDR": "10.1.0.1",
        "MASTER_PORT": "29500",
        "NNODES": "24",
        "NODE_RANK": str(node_rank),
    }


def _golden_trainer_argv(wave: int, phase: str) -> list[str]:
    cpt = phase == "cpt"
    fill, polish = ((2992, 2992) if wave == 1 else (5984, 0)) if cpt else (0, 0)
    argv = [
        "--enable-prm-v6", "--wave-id", str(wave), "--total-waves", "4", "--banks-per-wave", "64",
        "--hidden-size", "7168", "--jsonl-data", f"/workspace/prm_data/wave_{wave}/*.jsonl", "--seq-len", "8192",
        "--global-batch-size", "2040" if cpt else "480", "--fill-steps", str(fill), "--polish-steps", str(polish),
        "--opd-steps", "0" if cpt else "255", "--checkpoint-dir", f"/tmp/data/prm_ckpt/wave_{wave}",
        "--export-dir", f"/workspace/prm_waves/wave_{wave}_int4_g32",
        "--sealed-sha256-path", "/workspace/prm_waves/sealed_pre_attn_sha256.json",
        "--sealed-dense-state-path", "/workspace/prm_waves/sealed_pre_attn_dense.pt",
        "--distributed-backend", "nccl", "--ep-size", "32", "--dp-size", "24", "--edp-size", "6", "--tp-size", "8",
        "--opd-kl-report-path", f"/workspace/prm_waves/wave_{wave}_int4_g32/opd_kl_report.json",
        "--metrics-jsonl", f"/tmp/data/yeto_prm_logs/wave{wave}_{phase}_metrics.jsonl",
        *LR_AND_KL_MODE_ARGV,
        "--prm-active-banks", ",".join(str(b) for b in range(64 * (wave - 1), 64 * wave)),
        "--hf-checkpoint", "/workspace/prm_models/k31_pro",
        "--prm-router-path", "/workspace/prm_attestations/router_hyb13.pt",
    ]  # fmt: skip
    argv += ["--cpt-only"] if cpt else ["--opd-replay-jsonl", f"/workspace/prm_opd/wave_{wave}_opd_rollouts.jsonl"]
    return argv + [
        "--require-native-blackwell-accel", "--no-moe-recompute", "--sequence-parallel", "--block-fp8-backbone",
        "--sparse-grad", "--checkpoint-interval", "250", "--resume",
    ]  # fmt: skip


def _hca_of(node_rank: int) -> str:
    # node 5 lost a degraded HCA in preflight: its allowlist is shorter than the others'
    hcas = [h for h in B200_HCAS if not (node_rank == 5 and h == "mlx5_3")]
    return "=" + ",".join(hcas)


def _write_preflight(path: Path, hosts=HOSTS_24) -> Path:
    report = {
        "passed": True,
        "cluster_failures": [],
        "nodes": {
            host: {"passed": True, "nccl_env": {"NCCL_IB_HCA": _hca_of(r)}, "node_ip": f"10.1.0.{r + 1}"}
            for r, host in enumerate(hosts)
        },
    }
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def _launcher(tmp_path: Path, plan=None, overrides=None, **kwargs) -> nl.PRMNativeLauncher:
    """A launcher on the 24-node plan. The Stage 1 / 2 attestation gate is waived unless ``overrides`` say
    otherwise: the tests of that gate set it up themselves."""
    plan = PLAN_24 if plan is None else plan
    overrides = {"allow_missing_stage_attestation": True, **(overrides or {})}
    config = nl.PRMLaunchConfig.from_plan(
        plan, preflight_report_path=str(_write_preflight(tmp_path / "preflight.json")), overrides=overrides
    )
    return nl.PRMNativeLauncher(config, echo=lambda _: None, **kwargs)


def _wave(launcher: nl.PRMNativeLauncher, wave_id: int = 1, plan=None) -> nl.WaveLaunchSpec:
    return plan_mod.wave_spec_from_plan(PLAN_24 if plan is None else plan, wave_id, launcher.config)


READY_ENV = {"NCCL_SOCKET_IFNAME": "bond0", "GLOO_SOCKET_IFNAME": "bond0", "PYTHONPATH": "/opt/miles"}


# ---- 24-node static rendezvous ---------------------------------------------------------------------------------


def test_24_node_static_rendezvous_binds_node_rank_and_hca_per_host(tmp_path):
    launcher = _launcher(tmp_path)
    topo = launcher.topology
    assert (topo.ep, topo.edp, topo.dp, topo.tp, topo.pp) == (32, 6, 24, 8, 1)
    specs = launcher.render_all(_wave(launcher), "cpt")
    assert [s.host for s in specs] == HOSTS_24 and [s.node_rank for s in specs] == list(range(24))
    for rank, spec in enumerate(specs):
        assert spec.torchrun_argv[:9] == [
            "torchrun", "--nnodes=24", "--nproc_per_node=8", f"--node_rank={rank}", "--master_addr=10.1.0.1",
            "--master_port=29500", "--rdzv_backend=static", "-m", "miles.backends.megatron_utils.prm_cpt_trainer",
        ]  # fmt: skip
        assert spec.env["NCCL_IB_HCA"] == _hca_of(rank) and spec.env["NODE_RANK"] == str(rank)
        assert spec.remote_pidfile == f"/tmp/data/yeto_prm_logs/torchrun_wave1_cpt_node{rank}.pid"
        script = spec.remote_script
        assert "exec setsid -w bash -c" in script and f"echo $$ > {spec.remote_pidfile}; exec torchrun" in script
        assert script.index("unset MILES_K31_KDA_BLOCK_FP8;") < script.index("export ")
        assert spec.ssh_argv[-2] == spec.host and spec.ssh_argv[-1].startswith("bash -lc ")
    assert "mlx5_3" not in specs[5].env["NCCL_IB_HCA"] and "mlx5_3" in specs[4].env["NCCL_IB_HCA"]
    # HCAs come from preflight and the weights from bootstrap: only the interface / PYTHONPATH pins are missing
    problems = launcher.readiness_problems(specs)
    assert len(problems) == 2 and "SOCKET_IFNAME" in problems[0] and "PYTHONPATH" in problems[1]


def test_hostfile_line_order_is_node_rank_and_torchrun_wrapper_is_rendered(tmp_path):
    hostfile = tmp_path / "hosts.txt"
    hostfile.write_text(
        "# 24 x B200\n" + "\n".join(f"{h}  slots=8  # rack {i // 4}" for i, h in enumerate(reversed(HOSTS_24))) + "\n"
    )
    hosts = plan_mod.read_hostfile(hostfile)
    assert hosts == list(reversed(HOSTS_24))
    config = nl.PRMLaunchConfig.from_plan(
        PLAN_24, hosts=hosts, overrides={"torchrun_bin": "/opt/prm/bin/torchrun-docker", "master_addr": "10.9.9.9"}
    )
    launcher = nl.PRMNativeLauncher(config, echo=lambda _: None)
    specs = launcher.render_all(_wave(launcher), "cpt")
    assert specs[0].host == "b200-24" and specs[23].host == "b200-1"
    assert specs[0].torchrun_argv[0] == "/opt/prm/bin/torchrun-docker"
    assert "--master_addr=10.9.9.9" in specs[7].torchrun_argv and "--node_rank=7" in specs[7].torchrun_argv
    assert all(s.env["NCCL_IB_HCA"] == nl.UNRESOLVED_HCA_MARKER for s in specs)
    assert any("NCCL_IB_HCA is unresolved on 24" in p for p in launcher.readiness_problems(specs))


def test_preflight_report_and_hca_map_inputs(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"passed": False, "cluster_failures": [], "nodes": {}}))
    with pytest.raises(nl.LaunchConfigError, match="did not pass"):
        plan_mod.load_preflight_report(bad)
    failed_node = tmp_path / "node.json"
    failed_node.write_text(json.dumps({"passed": True, "cluster_failures": [], "nodes": {"a": {"passed": False}}}))
    with pytest.raises(nl.LaunchConfigError, match="node a did not pass"):
        plan_mod.load_preflight_report(failed_node)
    hca_map = tmp_path / "hca.json"
    hca_map.write_text(json.dumps({h: "=mlx5_0" for h in HOSTS_24}))
    assert plan_mod.load_hca_map(hca_map)["b200-24"] == "=mlx5_0"


# ---- parity with yeto/prm_v6/launcher.py -----------------------------------------------------------------------


def test_rendering_matches_the_yeto_launcher_golden_item_for_item(tmp_path):
    launcher = _launcher(tmp_path)
    for wave in (1, 2):
        spec = _wave(launcher, wave)
        assert (spec.fill_steps, spec.polish_steps, spec.opd_steps) == (
            (2992, 2992, 255) if wave == 1 else (5984, 0, 255)
        )
        for phase in ("cpt", "opd"):
            nodes = launcher.render_all(spec, phase)
            for rank in (0, 5, 23):
                assert nodes[rank].env == _golden_env(rank)
                assert list(nodes[rank].env) == list(_golden_env(rank))  # export order too
                assert nodes[rank].trainer_argv == _golden_trainer_argv(wave, phase)
                assert nodes[rank].torchrun_argv[9:] == _golden_trainer_argv(wave, phase)
    assert nl.B200_ACCEL_ENV == {k: GOLDEN_ENV_BASE[k] for k in nl.B200_ACCEL_ENV}


def _without_lr_and_kl_mode(argv: list[str]) -> list[str]:
    """``argv`` without the ``--lr-pre-attn`` / ``--opd-kl-mode`` pairs."""
    out, skip = [], False
    for item in argv:
        if skip:
            skip = False
        elif item in ("--lr-pre-attn", "--opd-kl-mode"):
            skip = True
        else:
            out.append(item)
    return out


def test_production_launch_passes_lr_pre_attn_and_opd_kl_mode_explicitly(tmp_path):
    """Every rendered trainer carries ``--lr-pre-attn 1.5e-5`` (never the Reader's 1e-4 by default) and the OPD
    KL mode; the plan's launcher keys change them."""
    launcher = _launcher(tmp_path)
    assert launcher.config.lr_pre_attn == guards.DEFAULT_LR_PRE_ATTN == 1.5e-5
    for wave, phase in ((1, "cpt"), (1, "opd"), (3, "cpt"), (4, "opd")):
        argv = launcher.render_all(_wave(launcher, wave), phase)[0].trainer_argv
        args, _ = guards.trainer_guard_parser().parse_known_args(argv)
        assert (args.lr_pre_attn, args.opd_kl_mode) == (1.5e-5, "forward_kl")
        assert argv.count("--lr-pre-attn") == argv.count("--opd-kl-mode") == 1
    if prm_cpt_trainer is not None:  # the trainer reads the same values from the same argv
        parsed = prm_cpt_trainer.build_arg_parser().parse_args(argv)
        assert (parsed.lr_pre_attn, parsed.opd_kl_mode) == (1.5e-5, "forward_kl")
        assert prm_cpt_trainer.build_arg_parser().parse_args([]).lr_pre_attn == 1.5e-5

    tuned = _launcher(tmp_path, plan=_plan_with(lr_pre_attn=2e-5, opd_kl_mode="reverse_kl"))
    argv = tuned.render_all(_wave(tuned), "opd")[0].trainer_argv
    assert argv[argv.index("--lr-pre-attn") + 1] == "2e-05" and argv[argv.index("--opd-kl-mode") + 1] == "reverse_kl"
    with pytest.raises(nl.LaunchConfigError, match="opd_kl_mode must be one of"):
        _launcher(tmp_path, plan=_plan_with(opd_kl_mode="kl"))
    with pytest.raises(nl.LaunchConfigError, match="lr_pre_attn must be positive"):
        _launcher(tmp_path, plan=_plan_with(lr_pre_attn=0))


def _yeto_source(tmp_path: Path) -> Path | None:
    """A directory with yeto/prm_v6/launcher.py on it: MILES_PRM_YETO_SRC, an importable yeto, or the
    origin/main of a local yeto checkout (MILES_PRM_YETO_REPO, default ~/work/yeto) extracted read-only."""
    explicit = os.environ.get("MILES_PRM_YETO_SRC")
    if explicit and (Path(explicit) / "yeto/prm_v6/launcher.py").is_file():
        return Path(explicit)
    try:
        found = importlib.util.find_spec("yeto.prm_v6.launcher")
    except ModuleNotFoundError:
        found = None
    if found and found.origin:
        return Path(found.origin).parents[2]
    repo = Path(os.environ.get("MILES_PRM_YETO_REPO", Path.home() / "work" / "yeto"))
    if not (repo / ".git").exists() or shutil.which("git") is None:
        return None
    archive = tmp_path / "yeto.tar"
    members = ["yeto/__init__.py", "yeto/prm_v6", "examples/k31_prm_v6/wave_plan_24nodes.yaml"]
    proc = subprocess.run(
        ["git", "-C", str(repo), "archive", "-o", str(archive), "origin/main", *members], capture_output=True
    )
    if proc.returncode != 0:
        return None
    out = tmp_path / "yeto_src"
    with tarfile.open(archive) as tar:
        try:
            tar.extractall(out, filter="data")
        except TypeError:  # Python without extraction filters; the archive is our own git output
            tar.extractall(out)
    return out


YETO_RENDER_SCRIPT = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from yeto.prm_v6 import launcher as yl
plan = json.load(open(sys.argv[2])); waves = json.load(open(sys.argv[4]))
cfg = yl.PRMLaunchConfig.from_plan(plan, preflight_report_path=sys.argv[3])
run = yl.MultiNodeTorchrunLauncher(cfg, dry_run=True, echo=lambda s: None)
out = {}
for key, w in waves.items():
    for phase in ("cpt", "opd"):
        out[f"{key}/{phase}"] = [
            {k: getattr(s, k) for k in ("host", "node_rank", "env", "torchrun_argv", "trainer_argv",
                                         "remote_pidfile", "remote_logfile", "remote_script")}
            for s in run.render_all(yl.WaveLaunchSpec(**w), phase)
        ]
print(json.dumps(out))
"""


def _plans_for_yeto_parity(src: Path) -> dict[str, dict]:
    plans = {"inline": copy.deepcopy(PLAN_24)}
    yaml_plan = src / "examples/k31_prm_v6/wave_plan_24nodes.yaml"
    if yaml_plan.is_file():
        plans["yeto_yaml"] = plan_mod.load_plan(yaml_plan)
    for plan in plans.values():
        plan["cluster"]["hosts"] = HOSTS_24
        plan["env"] = {**plan.get("env", {}), **READY_ENV}
    return plans


def test_rendering_matches_yeto_launcher_directly_when_a_yeto_checkout_is_available(tmp_path):
    src = _yeto_source(tmp_path)
    if src is None:
        pytest.skip("no yeto checkout: the golden test above pins the same rendering")
    preflight = _write_preflight(tmp_path / "preflight.json")
    for name, plan in _plans_for_yeto_parity(src).items():
        config = nl.PRMLaunchConfig.from_plan(plan, preflight_report_path=str(preflight))
        launcher = nl.PRMNativeLauncher(config, echo=lambda _: None)
        waves = {str(w): plan_mod.wave_spec_from_plan(plan, w, config) for w in (1, 2, 3, 4)}
        (tmp_path / "plan.json").write_text(json.dumps(plan))
        (tmp_path / "waves.json").write_text(json.dumps({k: vars(v) for k, v in waves.items()}))
        proc = subprocess.run(
            [sys.executable, "-c", YETO_RENDER_SCRIPT, str(src), str(tmp_path / "plan.json"), str(preflight),
             str(tmp_path / "waves.json")],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        yeto = json.loads(proc.stdout)
        compared = 0
        for key, wave in waves.items():
            for phase in ("cpt", "opd"):
                for ours, theirs in zip(launcher.render_all(wave, phase), yeto[f"{key}/{phase}"], strict=True):
                    assert list(ours.env.items()) == list(theirs["env"].items()), (name, key, phase)
                    for field in ("host", "node_rank", "remote_pidfile"):
                        assert getattr(ours, field) == theirs[field], (name, key, phase, field)
                    assert ours.remote_logfile == theirs["remote_logfile"]
                    if "--lr-pre-attn" in theirs["trainer_argv"]:
                        for field in ("torchrun_argv", "trainer_argv"):
                            assert getattr(ours, field) == theirs[field], (name, key, phase, field)
                        # the one deliberate difference: an explicit unset of the forbidden KDA switch
                        ours_script = ours.remote_script.replace("unset MILES_K31_KDA_BLOCK_FP8; ", "")
                        assert ours_script == theirs["remote_script"]
                    else:
                        # a yeto checkout from before its launcher passed --lr-pre-attn / --opd-kl-mode: every
                        # other item still matches, in order
                        for field in ("torchrun_argv", "trainer_argv"):
                            assert _without_lr_and_kl_mode(getattr(ours, field)) == theirs[field], (name, key, field)
                    compared += 1
        assert compared == 4 * 2 * 24, name


def test_wave_steps_follow_yeto_token_budget_rounding(tmp_path):
    launcher = _launcher(tmp_path)
    plan = copy.deepcopy(PLAN_24)
    plan["waves"]["wave_3"]["fill_steps"] = 10
    plan["waves"]["wave_3"]["banks"] = list(range(128, 192))
    del plan["waves"]["wave_4"]["opd_replay_jsonl"]
    w3 = plan_mod.wave_spec_from_plan(plan, 3, launcher.config)
    assert (w3.fill_steps, w3.polish_steps, w3.opd_steps) == (10, 0, 255) and w3.active_banks == list(range(128, 192))
    assert plan_mod.wave_spec_from_plan(plan, 4, launcher.config).opd_replay_path == (
        "/workspace/prm_opd/wave_4_opd_rollouts.jsonl"
    )
    with pytest.raises(nl.LaunchConfigError, match="wave_5 is missing"):
        plan_mod.wave_spec_from_plan(plan, 5, launcher.config)
    bad = copy.deepcopy(PLAN_24)
    bad["launcher"]["socket_ifname"] = "bond0"
    with pytest.raises(nl.LaunchConfigError, match="Unknown launcher keys"):
        nl.PRMLaunchConfig.from_plan(bad)


# ---- unsafe production defaults: launcher side -----------------------------------------------------------------


def _plan_with(**launcher_keys):
    plan = copy.deepcopy(PLAN_24)
    plan["launcher"].update(launcher_keys)
    return plan


@pytest.mark.parametrize(
    "launcher_keys, message",
    [
        ({"checkpoint_interval": 5}, "--checkpoint-interval 5 < 50"),
        ({"extra_trainer_args": ["--checkpoint-interval", "5"]}, "--checkpoint-interval 5 < 50"),
        ({"export_root": "/tmp/prm_export"}, "--export-dir /tmp/prm_export/wave_1_int4_g32 is on node-local"),
        ({"sealed_dense_state_path": ""}, "--sealed-dense-state-path is not set"),
        ({"sealed_sha256_path": ""}, "--sealed-sha256-path is not set"),
        ({"sparse_grad": False}, "--sparse-grad is not set"),
        ({"global_batch_size": 2046}, "global_batch_size=2046 must be a positive multiple of dense DP=24"),
        ({"extra_trainer_args": ["--global-batch-size", "2052"]}, "not a multiple of the dense DP 24"),
        (
            {"require_native_blackwell_accel": False, "extra_trainer_args": ["--require-native-blackwell-accel"]},
            "MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL=0 and --require-native-blackwell-accel=on are not paired",
        ),
        ({"extra_env": {"MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL": "0"}}, "Plan env contradicts the launcher"),
        ({"extra_env": {"MILES_K31_KDA_BLOCK_FP8": "0"}}, "Forbidden node environment"),
    ],
)
def test_launcher_refuses_unsafe_defaults_before_anything_starts(tmp_path, launcher_keys, message):
    calls = []
    with pytest.raises(nl.LaunchConfigError, match=re.escape(message)):
        launcher = _launcher(tmp_path, plan=_plan_with(**launcher_keys), popen_fn=calls.append, run_fn=calls.append)
        launcher.launch(_wave(launcher), "cpt")
    assert calls == []  # no ssh, no torchrun


def test_launcher_production_guards_skip_a_stage2_benchmark_and_pass_the_production_plan(tmp_path):
    launcher = _launcher(
        tmp_path, plan=_plan_with(checkpoint_interval=5, extra_trainer_args=["--stage2-benchmark-steps", "20"])
    )
    assert len(launcher.render_all(_wave(launcher), "cpt")) == 24
    launcher = _launcher(tmp_path)
    assert launcher.production_problems(launcher.render_all(_wave(launcher, 2), "opd")) == []


def test_launcher_single_node_may_export_to_local_tmp(tmp_path):
    plan = _plan_with(export_root="/tmp/prm_export", global_batch_size=2040, opd_global_batch_size=480)
    plan["cluster"].update(num_nodes=1, hosts=["solo"])
    del plan["parallelism"]
    config = nl.PRMLaunchConfig.from_plan(plan)
    launcher = nl.PRMNativeLauncher(config, echo=lambda _: None)
    assert (launcher.topology.ep, launcher.topology.dp, launcher.topology.tp) == (4, 8, 1)
    assert launcher.render_all(plan_mod.wave_spec_from_plan(plan, 1, config), "cpt")[0].env["NNODES"] == "1"


def test_cli_dry_run_prints_every_node_and_runs_no_ssh(tmp_path, capsys):
    (tmp_path / "plan.json").write_text(json.dumps(PLAN_24))
    hostfile = tmp_path / "hosts.txt"
    hostfile.write_text("\n".join(HOSTS_24) + "\n")
    forbidden = {"popen_fn": _no_call, "run_fn": _no_call}
    base = ["--plan", str(tmp_path / "plan.json"), "--wave", "1", "--hostfile", str(hostfile)]
    preflight = ["--preflight-report", str(_write_preflight(tmp_path / "preflight.json"))]
    ready = ["--socket-ifname", "bond0", "--pythonpath", "/opt/miles", "--allow-missing-stage-attestation"]
    assert nl.main(["dry-run", *base, *preflight, *ready], launcher_kwargs=forbidden) == 0
    out = capsys.readouterr().out
    assert out.count("[dry-run] node_rank=") == 24 and "launch readiness: PASS" in out
    assert "stage attestation gate WAIVED" in out and "--lr-pre-attn 1.5e-05 --opd-kl-mode forward_kl" in out
    assert "NCCL_SOCKET_IFNAME=bond0" in out and "--node_rank=23" in out and "production guards: PASS" in out

    assert nl.main(["launch", "--dry-run", *base, "--json"], launcher_kwargs=forbidden) == 0
    doc = json.loads(capsys.readouterr().out)
    assert len(doc["nodes"]) == 24 and any("NCCL_IB_HCA is unresolved" in p for p in doc["readiness_problems"])
    # without attestations and without the waiver a production launch is not ready
    assert any("no verified attestation for ['stage1', 'stage2']" in p for p in doc["readiness_problems"])
    assert doc["stage_attestations"] == {"stage1": "missing", "stage2": "missing"}
    assert doc["stage_attestation_waiver"] is None

    (tmp_path / "unsafe.json").write_text(json.dumps(_plan_with(checkpoint_interval=5, sparse_grad=False)))
    unsafe = ["dry-run", "--plan", str(tmp_path / "unsafe.json"), "--wave", "1", *preflight]
    assert nl.main(unsafe, launcher_kwargs=forbidden) == 2
    err = capsys.readouterr().err
    assert "--checkpoint-interval 5 < 50" in err and "--sparse-grad is not set" in err


def _no_call(*args, **kwargs):
    raise AssertionError(f"dry-run must not run anything: {args}")


# ---- unsafe production defaults: trainer side ------------------------------------------------------------------

try:
    from miles.backends.megatron_utils import prm_cpt_trainer
except ImportError:  # torch-less host: the launcher tests above still run
    prm_cpt_trainer = None
needs_trainer = pytest.mark.skipif(prm_cpt_trainer is None, reason="needs the trainer (torch)")

TRAINER_PROD_ARGV = _golden_trainer_argv(1, "cpt")
TRAINER_PROD_ENV = {"WORLD_SIZE": "192", "LOCAL_WORLD_SIZE": "8", "MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL": "1"}


def _drop(argv: list[str], flag: str, has_value: bool = True) -> list[str]:
    i = argv.index(flag)
    return argv[:i] + argv[i + (2 if has_value else 1) :]


def _set(argv: list[str], flag: str, value: str) -> list[str]:
    i = argv.index(flag)
    return argv[: i + 1] + [value] + argv[i + 2 :]


def _trainer_args(argv):
    return prm_cpt_trainer.build_arg_parser().parse_args(argv)


TRAINER_CASES = [
    ("no checkpoint interval", _drop(TRAINER_PROD_ARGV, "--checkpoint-interval"), {}, "--checkpoint-interval 5 < 50"),
    ("interval 49", _set(TRAINER_PROD_ARGV, "--checkpoint-interval", "49"), {}, "--checkpoint-interval 49 < 50"),
    (
        "default export dir",
        _drop(TRAINER_PROD_ARGV, "--export-dir"),
        {},
        "--export-dir /tmp/prm_export is on node-local",
    ),
    ("no sealed digest", _drop(TRAINER_PROD_ARGV, "--sealed-sha256-path"), {}, "--sealed-sha256-path is not set"),
    ("no sealed state", _drop(TRAINER_PROD_ARGV, "--sealed-dense-state-path"), {}, "--sealed-dense-state-path is not"),
    ("dense grads", _drop(TRAINER_PROD_ARGV, "--sparse-grad", False), {}, "--sparse-grad is not set"),
    ("gbs", _set(TRAINER_PROD_ARGV, "--global-batch-size", "2052"), {}, "not a multiple of the dense DP 24"),
    (
        "gbs round down",
        [*_set(TRAINER_PROD_ARGV, "--global-batch-size", "2052"), "--allow-gbs-round-down"],
        {},
        "--allow-gbs-round-down is not accepted",
    ),
    ("env without flag", _drop(TRAINER_PROD_ARGV, "--require-native-blackwell-accel", False), {}, "are not paired"),
    ("flag without env", TRAINER_PROD_ARGV, {"MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL": None}, "are not paired"),
    ("kda 1", TRAINER_PROD_ARGV, {"MILES_K31_KDA_BLOCK_FP8": "1"}, "MILES_K31_KDA_BLOCK_FP8='1' is set"),
    ("kda true", TRAINER_PROD_ARGV, {"MILES_K31_KDA_BLOCK_FP8": "true"}, "MILES_K31_KDA_BLOCK_FP8='true' is set"),
]


def _env(changes):
    env = dict(TRAINER_PROD_ENV)
    for key, value in changes.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return env


@needs_trainer
@pytest.mark.parametrize("name, argv, env, message", TRAINER_CASES, ids=[c[0] for c in TRAINER_CASES])
def test_trainer_refuses_unsafe_production_defaults(name, argv, env, message):
    with pytest.raises(guards.ProductionLaunchRefused) as refused:
        guards.check_trainer_production_launch(_trainer_args(argv), _env(env))
    assert message in str(refused.value) and len(refused.value.problems) == 1, refused.value.problems
    assert isinstance(refused.value, SystemExit)


@needs_trainer
def test_trainer_production_argv_passes_and_smoke_modes_are_exempt():
    assert guards.check_trainer_production_launch(_trainer_args(TRAINER_PROD_ARGV), TRAINER_PROD_ENV) == []
    unsafe = ["--enable-prm-v6", "--global-batch-size", "7"]  # every default left in place, env unpaired
    env = {"WORLD_SIZE": "16", "LOCAL_WORLD_SIZE": "8", "MILES_K31_KDA_BLOCK_FP8": "1"}
    with pytest.raises(guards.ProductionLaunchRefused) as refused:
        guards.check_trainer_production_launch(_trainer_args(unsafe), env)
    assert len(refused.value.problems) == 7
    for smoke in (["--random-init-for-smoke"], ["--stage2-benchmark-steps", "5"], ["--synthetic-smoke"]):
        assert guards.check_trainer_production_launch(_trainer_args([*unsafe, *smoke]), env) == []
    # one node: a local export dir is fine
    single = _drop(TRAINER_PROD_ARGV, "--export-dir")
    assert guards.check_trainer_production_launch(_trainer_args(single), {**TRAINER_PROD_ENV, "WORLD_SIZE": "8"}) == []


class _ReachedEnvGuards(Exception):
    pass


@pytest.fixture
def _megatron_entry(monkeypatch):
    """``_main_megatron`` up to its env guards: CUDA reported present, the next step replaced by a sentinel."""
    monkeypatch.setattr(prm_cpt_trainer.torch.cuda, "is_available", lambda: True)

    def reached(args):
        raise _ReachedEnvGuards

    monkeypatch.setattr(prm_cpt_trainer, "_apply_prm_env_guards", reached)
    for key in ("MILES_K31_KDA_BLOCK_FP8", "MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL"):
        monkeypatch.delenv(key, raising=False)
    for key, value in TRAINER_PROD_ENV.items():
        monkeypatch.setenv(key, value)
    return monkeypatch


@needs_trainer
def test_main_megatron_refuses_before_loading_weights(_megatron_entry):
    with pytest.raises(guards.ProductionLaunchRefused, match="--sparse-grad is not set"):
        prm_cpt_trainer._main_megatron(_trainer_args(_drop(TRAINER_PROD_ARGV, "--sparse-grad", False)), [])
    _megatron_entry.setenv("MILES_K31_KDA_BLOCK_FP8", "0")
    with pytest.raises(guards.ProductionLaunchRefused, match="MILES_K31_KDA_BLOCK_FP8='0' is set"):
        prm_cpt_trainer._main_megatron(_trainer_args(TRAINER_PROD_ARGV), [])
    _megatron_entry.delenv("MILES_K31_KDA_BLOCK_FP8")
    with pytest.raises(_ReachedEnvGuards):  # the safe production argv goes on to the env guards
        prm_cpt_trainer._main_megatron(_trainer_args(TRAINER_PROD_ARGV), [])


@needs_trainer
def test_main_megatron_smoke_modes_are_not_blocked(_megatron_entry):
    unsafe_smoke = [
        "--enable-prm-v6",
        "--hf-checkpoint",
        "/x",
        "--jsonl-data",
        "/x",
        "--global-batch-size",
        "8",
        "--cpt-only",
    ]
    for smoke in (["--random-init-for-smoke"], ["--stage2-benchmark-steps", "3"]):
        with pytest.raises(_ReachedEnvGuards):
            prm_cpt_trainer._main_megatron(_trainer_args([*unsafe_smoke, *smoke]), [])


@needs_trainer
def test_guard_defaults_and_names_match_the_trainer():
    defaults = vars(prm_cpt_trainer.build_arg_parser().parse_args([]))
    assert {k: defaults[k] for k in guards.TRAINER_DEFAULTS} == guards.TRAINER_DEFAULTS
    assert vars(guards.trainer_guard_parser().parse_args([])) == guards.TRAINER_DEFAULTS
    linear_attn = pytest.importorskip("miles_plugins.models.linear_attn")
    kernels = pytest.importorskip("miles_plugins.kernels.mxfp4_transpose_mxfp8")
    assert guards.KDA_BLOCK_FP8_ENV == linear_attn.KDA_BLOCK_FP8_ENV
    assert guards.REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV == kernels.REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV


# ---- fail-fast: one node fails, the other 23 are torn down -----------------------------------------------------


class FakeSSH:
    """A local ``ssh`` client: exits with ``rc`` on its ``exit_after``-th poll, else runs until terminated."""

    def __init__(self, argv, rc=None, exit_after=2):
        self.argv, self.rc, self.exit_after, self.polls = argv, rc, exit_after, 0
        self.terminated = False
        self.pid = 40000 + len(argv)

    def poll(self):
        self.polls += 1
        if self.terminated:
            return -15
        if self.rc is not None and self.polls >= self.exit_after:
            return self.rc
        return None

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return -15

    def kill(self):
        self.terminated = True


class FakeCluster:
    def __init__(self, failing_rank=None, rc=3, exit_rcs=None):
        self.failing_rank, self.rc, self.exit_rcs = failing_rank, rc, exit_rcs
        self.clients: dict[int, FakeSSH] = {}
        self.stops: list[str] = []
        self.statuses: list[str] = []
        self.precompiles: list[str] = []

    def popen(self, argv, **kwargs):
        rank = int(re.search(r"--node_rank=(\d+)", argv[-1]).group(1))
        if self.exit_rcs is not None:
            client = FakeSSH(argv, rc=self.exit_rcs[rank], exit_after=1 + rank % 3)
        else:
            client = FakeSSH(argv, rc=self.rc if rank == self.failing_rank else None)
        self.clients[rank] = client
        return client

    def run(self, argv, **kwargs):
        host, script = argv[-2], argv[-1]
        assert "pkill" not in script and "pgrep" not in script and "killall" not in script
        if "kill -TERM" in script:
            self.stops.append(host)
            out = "STATE=stopped pid=1"
        elif "sparse_adamw" in script:
            self.precompiles.append(host)
            out = "ready"
        else:
            self.statuses.append(host)
            out = "STATE=stopped no pid"
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")


def test_one_of_24_nodes_failing_tears_down_the_other_23(tmp_path, caplog):
    cluster = FakeCluster(failing_rank=7, rc=3)
    launcher = _launcher(
        tmp_path,
        plan=_plan_with(extra_env=READY_ENV),
        popen_fn=cluster.popen,
        run_fn=cluster.run,
        sleep_fn=lambda _: None,
    )
    with caplog.at_level("ERROR", logger=nl.logger.name):
        outcome = launcher.launch(_wave(launcher), "cpt")
    assert outcome.first_failure == ("b200-8", 7, 3)
    assert "first failure: node_rank=7 host=b200-8 exit code 3" in caplog.text
    others = [h for h in HOSTS_24 if h != "b200-8"]
    assert sorted(outcome.torn_down) == sorted(others) and sorted(cluster.stops) == sorted(others)
    assert all(cluster.clients[r].terminated for r in range(24) if r != 7) and not cluster.clients[7].terminated
    assert sorted(cluster.statuses) == sorted(HOSTS_24) and sorted(cluster.precompiles) == sorted(HOSTS_24)
    assert outcome.returncodes == {"b200-8": 3}


def test_all_nodes_exiting_zero_tear_down_nothing(tmp_path):
    cluster = FakeCluster(exit_rcs=[0] * 24)
    launcher = _launcher(
        tmp_path,
        plan=_plan_with(extra_env=READY_ENV),
        popen_fn=cluster.popen,
        run_fn=cluster.run,
        sleep_fn=lambda _: None,
    )
    outcome = launcher.launch(_wave(launcher, 2), "opd")
    assert outcome.first_failure is None and outcome.returncodes == {h: 0 for h in HOSTS_24}
    assert cluster.stops == [] and outcome.torn_down == []


def test_launch_refuses_when_not_ready_or_a_previous_run_is_alive(tmp_path):
    cluster = FakeCluster()
    launcher = _launcher(tmp_path, popen_fn=cluster.popen, run_fn=cluster.run, sleep_fn=lambda _: None)
    with pytest.raises(nl.LaunchError, match="SOCKET_IFNAME.*unset"):
        launcher.launch(_wave(launcher), "cpt")
    with pytest.raises(nl.LaunchError, match="PYTHONPATH"):
        bad = _launcher(
            tmp_path,
            plan=_plan_with(extra_env={**READY_ENV, "PYTHONPATH": "/root/miles:/opt/miles"}),
            popen_fn=_no_call,
            run_fn=_no_call,
        )
        bad.launch(_wave(bad), "cpt")

    def alive(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, stdout="STATE=running pid=4242", stderr="")

    live = _launcher(tmp_path, plan=_plan_with(extra_env=READY_ENV), popen_fn=_no_call, run_fn=alive)
    with pytest.raises(nl.LaunchError, match="still run this wave/phase"):
        live.launch(_wave(live), "cpt")
    assert cluster.clients == {}


def test_cli_stop_reports_refused_nodes(tmp_path, capsys):
    (tmp_path / "plan.json").write_text(json.dumps(PLAN_24))
    seen = []

    def run(argv, **kwargs):
        script = argv[-1]
        seen.append(script)
        rank = int(re.search(r"--node_rank=(\d+)", script).group(1))
        assert f"torchrun_wave2_opd_node{rank}.pid" in script and "wave2_opd_metrics.jsonl" in script
        rc = remote.STOP_REFUSED_RC if rank == 11 else 0
        return subprocess.CompletedProcess(argv, rc, stdout="STATE=stale" if rc else "STATE=stopped", stderr="")

    argv = ["terminate", "--plan", str(tmp_path / "plan.json"), "--wave", "2", "--phase", "opd"]
    assert nl.main(argv, launcher_kwargs={"run_fn": run, "popen_fn": _no_call}) == 1
    assert "refused ['b200-12']" in capsys.readouterr().out and len(seen) == 24
    assert all('kill -TERM "$pid"' in s and "pkill" not in s and "pgrep" not in s for s in seen)


# ---- Stage 1 / Stage 2 attestations and the trainer's gate exit codes ------------------------------------------

HMAC_KEY = "unit-test-attestation-key"


def _write_attestation(path: Path, stage: str, key: str = HMAC_KEY, **fields) -> Path:
    """An attestation as yeto's gates write it: the payload plus its HMAC over the canonical JSON."""
    payload = {
        "stage": stage,
        "status": "PASS",
        "model": "Qwen3-30B-A3B",
        "hardware": "8xB200",
        "created_at_utc": "2026-12-15T00:00:00Z",
        **fields,
    }
    payload = {name: value for name, value in payload.items() if value is not None}
    path.write_text(json.dumps({**payload, "attestation_sha256": guards.attestation_signature(payload, key)}))
    return path


def _stage1(path: Path, kl_mode: str = "reverse_kl", **fields) -> Path:
    selected = {"candidate_id": "c1", "kl_mode": kl_mode, "think_length_drift": 0.01}
    return _write_attestation(path, guards.STAGE1_ATTESTATION_STAGE, selected_candidate=selected, **fields)


def test_attestation_signature_is_the_hmac_of_the_canonical_json():
    import hashlib
    import hmac

    payload = {"stage": "stage1_moe_gate", "status": "PASS", "b": [1, 2], "a": {"y": 1.5, "x": None}}
    canonical = b'{"a":{"x":null,"y":1.5},"b":[1,2],"stage":"stage1_moe_gate","status":"PASS"}'
    expected = hmac.new(HMAC_KEY.encode(), canonical, hashlib.sha256).hexdigest()
    assert guards.attestation_signature(payload, HMAC_KEY) == expected
    assert guards.ATTESTATION_HMAC_KEY_ENV == "YETO_PRM_ATTESTATION_HMAC_KEY"


def test_verified_stage_attestations_supply_the_opd_kl_mode(tmp_path, monkeypatch):
    monkeypatch.setenv(guards.ATTESTATION_HMAC_KEY_ENV, HMAC_KEY)
    stage1 = _stage1(tmp_path / "stage1.json")
    stage2 = _write_attestation(tmp_path / "stage2.json", guards.STAGE2_ATTESTATION_STAGE, config_fingerprint="abc")
    overrides = {
        "stage1_attestation_path": str(stage1),
        "stage2_attestation_path": str(stage2),
        "allow_missing_stage_attestation": False,
    }
    launcher = _launcher(tmp_path, plan=_plan_with(extra_env=READY_ENV), overrides=overrides)
    assert launcher.config.stage_attestation_status == {"stage1": "verified", "stage2": "verified"}
    assert launcher.config.opd_kl_mode == "reverse_kl"  # the Stage 1 gate's selected mode, not the default
    specs = launcher.render_all(_wave(launcher), "opd")
    argv = specs[0].trainer_argv
    assert argv[argv.index("--opd-kl-mode") + 1] == "reverse_kl"
    assert launcher.readiness_problems(specs) == [] and launcher.stage_attestation_waiver(specs) is None

    # the plan may repeat the selected mode, never contradict it
    same = {**overrides, "opd_kl_mode": "reverse_kl"}
    assert _launcher(tmp_path, overrides=same).config.opd_kl_mode == "reverse_kl"
    with pytest.raises(nl.LaunchConfigError, match="contradicts the Stage 1 attestation's selected kl_mode"):
        _launcher(tmp_path, overrides={**overrides, "opd_kl_mode": "jsd"})


def test_stage_attestations_are_refused_when_altered_unkeyed_or_not_a_pass(tmp_path, monkeypatch):
    monkeypatch.setenv(guards.ATTESTATION_HMAC_KEY_ENV, HMAC_KEY)

    def launch_with(path: Path, which: str = "stage1_attestation_path"):
        return _launcher(tmp_path, overrides={which: str(path)})

    good = _stage1(tmp_path / "good.json")
    assert launch_with(good).config.stage_attestation_status == {"stage1": "verified", "stage2": "missing"}

    tampered = json.loads(good.read_text())
    tampered["selected_candidate"]["kl_mode"] = "jsd"  # edited after signing
    (tmp_path / "tampered.json").write_text(json.dumps(tampered))
    with pytest.raises(nl.LaunchConfigError, match="HMAC signature is missing or does not match"):
        launch_with(tmp_path / "tampered.json")
    with pytest.raises(nl.LaunchConfigError, match="HMAC signature is missing or does not match"):
        launch_with(_stage1(tmp_path / "other_key.json", key="another-key"))
    with pytest.raises(nl.LaunchConfigError, match="attestation not found"):
        launch_with(tmp_path / "absent.json")
    with pytest.raises(nl.LaunchConfigError, match="is not a PASS of stage1_moe_gate"):
        launch_with(_stage1(tmp_path / "fail.json", status="FAIL"))
    with pytest.raises(nl.LaunchConfigError, match="is not a PASS of stage2_k31_calibration"):
        launch_with(good, which="stage2_attestation_path")  # a Stage 1 attestation is not a Stage 2 one
    with pytest.raises(nl.LaunchConfigError, match="field 'model' is missing or empty"):
        launch_with(_stage1(tmp_path / "no_model.json", model=None))
    with pytest.raises(nl.LaunchConfigError, match="field 'hardware' is missing or empty"):
        launch_with(_stage1(tmp_path / "no_hardware.json", hardware=" "))
    with pytest.raises(nl.LaunchConfigError, match="selected_candidate.kl_mode 'kl' is not one of"):
        launch_with(_stage1(tmp_path / "bad_mode.json", kl_mode="kl"))

    # without the key nothing is accepted: the unkeyed SHA-256 can be recomputed by whoever edits the file
    monkeypatch.delenv(guards.ATTESTATION_HMAC_KEY_ENV)
    with pytest.raises(nl.LaunchConfigError, match="no HMAC key; set YETO_PRM_ATTESTATION_HMAC_KEY"):
        launch_with(good)


def test_a_production_launch_needs_both_attestations_or_a_recorded_waiver(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(guards.ATTESTATION_HMAC_KEY_ENV, HMAC_KEY)
    ready_plan = _plan_with(extra_env=READY_ENV)

    cluster = FakeCluster(exit_rcs=[0] * 24)
    fakes = dict(popen_fn=cluster.popen, run_fn=cluster.run, sleep_fn=lambda _: None)
    gated = _launcher(tmp_path, plan=ready_plan, overrides={"allow_missing_stage_attestation": False}, **fakes)
    specs = gated.render_all(_wave(gated), "cpt")
    assert gated.readiness_problems(specs) == [
        "no verified attestation for ['stage1', 'stage2']: pass --stage1-attestation / --stage2-attestation, or "
        "waive the gate on record with --allow-missing-stage-attestation"
    ]
    with pytest.raises(nl.LaunchError, match="no verified attestation"):
        gated.launch(_wave(gated), "cpt")
    assert cluster.clients == {}  # nothing was started

    # Stage 1 alone is not enough
    stage1_only = {"allow_missing_stage_attestation": False, "stage1_attestation_path": str(_stage1(tmp_path / "s1"))}
    partial = _launcher(tmp_path, plan=ready_plan, overrides=stage1_only)
    assert "['stage2']" in partial.readiness_problems(partial.render_all(_wave(partial), "cpt"))[0]

    # the Stage 2 benchmark is how the Stage 2 attestation comes to exist: it is not gated on it
    bench_plan = _plan_with(extra_env=READY_ENV, extra_trainer_args=["--stage2-benchmark-steps", "20"])
    bench = _launcher(tmp_path, plan=bench_plan, overrides={"allow_missing_stage_attestation": False})
    bench_specs = bench.render_all(_wave(bench), "cpt")
    assert bench.readiness_problems(bench_specs) == [] and bench.stage_attestation_waiver(bench_specs) is None

    # the waiver launches, and leaves an audit record naming what was not verified
    waived = _launcher(tmp_path, plan=ready_plan, **fakes)
    with caplog.at_level("WARNING", logger=nl.logger.name):
        outcome = waived.launch(_wave(waived), "cpt")
    assert outcome.first_failure is None and len(cluster.clients) == 24
    records = [r.getMessage() for r in caplog.records if r.getMessage().startswith("PRM_STAGE_ATTESTATION_WAIVED")]
    assert len(records) == 1
    assert json.loads(records[0].split(" ", 1)[1]) == {
        "waived_by": "--allow-missing-stage-attestation",
        "unverified": ["stage1", "stage2"],
        "run_tag": "/tmp/data/yeto_prm_logs/wave1_cpt_metrics.jsonl",
        "opd_kl_mode": "forward_kl",
        "hosts": 24,
    }


@pytest.mark.parametrize(
    "trainer_rc, launcher_rc",
    [(guards.EXIT_OPD_GATE_FAILED, 5), (guards.EXIT_LONG_CONTEXT_GATE_FAILED, 6), (3, 1), (137, 1)],
)
def test_cli_launch_returns_the_trainers_gate_exit_code(tmp_path, monkeypatch, capsys, trainer_rc, launcher_rc):
    """An OPD or long-context gate failure reaches the caller as the trainer's own exit code; any other node
    failure stays a plain 1."""
    monkeypatch.setenv(guards.ATTESTATION_HMAC_KEY_ENV, HMAC_KEY)
    (tmp_path / "plan.json").write_text(json.dumps(PLAN_24))
    stage1 = _stage1(tmp_path / "stage1.json", kl_mode="jsd")
    stage2 = _write_attestation(tmp_path / "stage2.json", guards.STAGE2_ATTESTATION_STAGE)
    cluster = FakeCluster(failing_rank=7, rc=trainer_rc)
    argv = [
        "launch", "--plan", str(tmp_path / "plan.json"), "--wave", "2", "--phase", "opd",
        "--preflight-report", str(_write_preflight(tmp_path / "preflight.json")),
        "--socket-ifname", "bond0", "--pythonpath", "/opt/miles",
        "--stage1-attestation", str(stage1), "--stage2-attestation", str(stage2),
    ]  # fmt: skip
    fakes = {"popen_fn": cluster.popen, "run_fn": cluster.run, "sleep_fn": lambda _: None, "echo": lambda _: None}
    assert nl.main(argv, launcher_kwargs=fakes) == launcher_rc
    captured = capsys.readouterr()
    assert f"first failure node_rank=7 host=b200-8 rc={trainer_rc}" in captured.out
    assert ("trainer gate exit code" in captured.err) == (trainer_rc in guards.TRAINER_GATE_EXIT_CODES)
    # every node was started with the Stage 1 gate's KL mode
    assert all("--opd-kl-mode jsd" in client.argv[-1] for client in cluster.clients.values())
    assert guards.TRAINER_GATE_EXIT_CODES.keys() == {5, 6}


# ---- exact-PID stop script ---------------------------------------------------------------------------------------

TAG = "/tmp/data/yeto_prm_logs/wave1_cpt_metrics.jsonl"


def test_remote_scripts_never_match_process_names():
    for script in (
        remote.render_remote_stop_script("/x/torchrun_wave1_cpt_node0.pid", TAG, 0, 45),
        remote.render_remote_status_script("/x/torchrun_wave1_cpt_node0.pid", TAG, 0),
    ):
        for banned in ("pkill", "pgrep", "killall", "kill -9 0", "kill 0"):
            assert banned not in script
        assert "--node_rank=0" in script and TAG in script and "grep -qxF" in script


def _spawn_orphan(ignore_term: bool) -> int:
    """A detached ``sleep`` (reaped by init, so it never lingers as our zombie)."""
    trap = "trap '' TERM; " if ignore_term else ""
    out = subprocess.check_output(["bash", "-c", f"{trap}(exec sleep 120) >/dev/null 2>&1 & echo $!"])
    return int(out.decode().strip())


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _fake_proc(root: Path, pid: int, argv: list[str], start_epoch: int, pgrp: int = 999999) -> None:
    hz = os.sysconf("SC_CLK_TCK")
    btime = start_epoch - 1000
    root.mkdir(parents=True, exist_ok=True)
    (root / "stat").write_text(f"cpu 0 0 0\nbtime {btime}\n")
    (root / str(pid)).mkdir(parents=True, exist_ok=True)
    (root / str(pid) / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    fields = ["S", "1", str(pgrp)] + ["0"] * 16 + [str(1000 * hz), "0", "0"]
    (root / str(pid) / "stat").write_text(f"{pid} (pt main thread) " + " ".join(fields) + "\n")


def _run_script(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)


TORCHRUN_ARGV = ["/usr/bin/python3", "/usr/local/bin/torchrun", "--nnodes=24", "--node_rank=3", "-m", "m", TAG]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_stop_refuses_wrong_cmdline_or_reused_pid_and_kills_only_the_verified_pid(tmp_path):
    proc_root, pidfile = tmp_path / "proc", tmp_path / "torchrun_wave1_cpt_node3.pid"
    pid = _spawn_orphan(ignore_term=True)
    try:
        now = int(time.time())
        pidfile.write_text(f"{pid}\n")
        refusals = [
            (TORCHRUN_ARGV[:1] + TORCHRUN_ARGV[2:], 3, "is not torchrun"),
            (TORCHRUN_ARGV, 4, "is not --node_rank=4"),
            ([*TORCHRUN_ARGV[:-1], TAG.replace("wave1", "wave2")], 3, "is another run"),
        ]
        for argv, rank, why in refusals:
            _fake_proc(proc_root, pid, argv, now)
            result = _run_script(remote.render_remote_stop_script(str(pidfile), TAG, rank, 1, str(proc_root)))
            assert result.returncode == remote.STOP_REFUSED_RC and why in result.stdout and _alive(pid)

        _fake_proc(proc_root, pid, TORCHRUN_ARGV, now)
        for mtime in (now - 2000, now + 2000):  # process started long after / long before the pid file
            os.utime(pidfile, (mtime, mtime))
            result = _run_script(remote.render_remote_stop_script(str(pidfile), TAG, 3, 1, str(proc_root)))
            assert result.returncode == remote.STOP_REFUSED_RC and "PID reused" in result.stdout and _alive(pid)
        os.utime(pidfile, (now, now))
        status = _run_script(remote.render_remote_status_script(str(pidfile), TAG, 3, str(proc_root)))
        assert remote.parse_status_line("h", 3, status.stdout) == remote.NodeStatus(
            "h", 3, "running", f"pid={pid}", pid
        )

        result = _run_script(remote.render_remote_stop_script(str(pidfile), TAG, 3, 1, str(proc_root)))
        assert result.returncode == 0 and f"SIGTERM pid={pid}" in result.stdout  # TERM ignored -> SIGKILL after 1 s
        deadline = time.time() + 5
        while _alive(pid) and time.time() < deadline:
            time.sleep(0.05)
        assert not _alive(pid)
        gone = _run_script(remote.render_remote_stop_script(str(pidfile), TAG, 3, 1, str(proc_root)))
        assert gone.returncode == 0 and "STATE=stopped" in gone.stdout
    finally:
        if _alive(pid):
            os.kill(pid, 9)


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs a real /proc (Linux)")
def test_stop_on_real_proc_terminates_a_torchrun_shaped_process(tmp_path):
    pidfile = tmp_path / "torchrun_wave1_cpt_node3.pid"
    cmd = f"(exec {sys.executable} -c 'import time; time.sleep(120)' torchrun --node_rank=3 {TAG}) >/dev/null 2>&1 & echo $!"
    pid = int(subprocess.check_output(["bash", "-c", cmd]).decode().strip())
    try:
        time.sleep(0.2)
        pidfile.write_text(f"{pid}\n")
        refused = _run_script(remote.render_remote_stop_script(str(pidfile), TAG.replace("wave1", "wave3"), 3, 1))
        assert refused.returncode == remote.STOP_REFUSED_RC and _alive(pid)
        result = _run_script(remote.render_remote_stop_script(str(pidfile), TAG, 3, 5))
        assert result.returncode == 0, result.stdout + result.stderr
        deadline = time.time() + 5
        while _alive(pid) and time.time() < deadline:
            time.sleep(0.05)
        assert not _alive(pid)
    finally:
        if _alive(pid):
            os.kill(pid, 9)
