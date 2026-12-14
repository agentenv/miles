# tests/fast/prm_v6/test_prm_cpt_trainer_e2e.py
"""End-to-end unit tests for PRM-V6 torchrun CPT and OPD trainer.

Validates:
1. Wave 1 full lifecycle: Fill -> Polish -> int4_sym_g32 Export -> White-box OPD.
2. Pointer-swap teacher bit-exact equivalence (max |Delta_logit| == 0.0 vs standalone base model).
3. int4_sym_g32 shard exports and SHA-256 manifest verification.
4. Checkpoint interruption and seamless state resumption from NVMe checkpointer.
5. Wave 2 chained transition: pre_attn and Wave 1 bank bit-for-bit zero change across Wave 2.
6. Hard breaker fuse: tampering with 1 bit in sealed pre_attn triggers immediate RuntimeError.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any

import pytest
import torch
import torch.nn as nn

from miles.backends.megatron_utils.prm_cpt_trainer import PRMCPTConfig, PRMCPTTrainer, compute_pre_attn_sha256
from miles_plugins.models.kimi_k3.prm_v6 import IsomorphicKimiK31BlockAttnResModel, compute_param_sha256


def _make_sample(
    seq_len: int,
    dim: int,
    active_banks: list[int],
    doc_hash: int,
) -> dict[str, Any]:
    """Create synthetic CPT and OPD training sample (next-token labels over the 64-token test vocabulary)."""
    b_tensor = torch.tensor(active_banks, dtype=torch.int64).unsqueeze(0).repeat(seq_len, 1)
    mask = torch.ones(seq_len, dtype=torch.bool)
    return {
        "hidden_states": torch.randn(seq_len, dim),
        "labels": torch.randint(0, 64, (seq_len,)),
        "active_bank_ids": b_tensor,
        "prm_stage1_bank_ids": b_tensor,
        "prm_active_mask": mask,
        "doc_hash64": doc_hash,
    }


def test_wave1_full_lifecycle_and_exact_teacher(tmp_path) -> None:
    """Verify Wave 1 complete lifecycle: Fill -> Polish -> Export -> OPD -> Teacher equivalence."""
    torch.manual_seed(42)
    dim = 32
    num_layers = 4
    total_banks = 8

    ckpt_dir = str(tmp_path / "ckpt_wave1")
    export_dir = str(tmp_path / "export_wave1")
    sealed_path = str(tmp_path / "sealed_pre_attn_sha256.json")

    model = IsomorphicKimiK31BlockAttnResModel(
        hidden_size=dim,
        num_layers=num_layers,
        cutoff_layer=2,
        prm_mount_layers=(2, 3),
        total_banks=total_banks,
    )
    # Clone reference base model before any CPT updates
    base_ref_model = copy.deepcopy(model)

    lm_head = nn.Linear(dim, 64, bias=False)

    config = PRMCPTConfig(
        wave_id=1,
        total_waves=2,
        banks_per_wave=4,
        wave_banks=[0, 1, 2, 3],
        hidden_size=dim,
        fill_steps=4,
        polish_steps=2,
        opd_steps=2,
        checkpoint_dir=ckpt_dir,
        export_dir=export_dir,
        sealed_sha256_path=sealed_path,
        checkpoint_interval=2,
        checkpoint_shard_bytes=1024 * 1024,
    )

    trainer = PRMCPTTrainer(
        model=model,
        config=config,
        lm_head=lm_head,
    )

    fill_samples = [_make_sample(4, dim, [0, 1], 1000 + i) for i in range(10)]
    polish_samples = [_make_sample(4, dim, [0, 1], 1500 + i) for i in range(10)]
    opd_samples = [_make_sample(4, dim, [0, 1], 2000 + i) for i in range(10)]

    trainer.train_wave(cpt_data=fill_samples, polish_data=polish_samples, opd_data=opd_samples)

    assert trainer.phase == "completed"
    assert trainer.global_step == 8  # 4 fill + 2 polish + 2 opd

    # 1. Verify Teacher exact output match vs standalone baseline model
    test_x = torch.randn(4, dim)
    active_b = torch.tensor([[0, 1]] * 4)
    mask = torch.ones(4, dtype=torch.bool)

    with torch.no_grad():
        with trainer.whitebox_teacher.teacher_context():
            teacher_h = model(test_x, active_bank_ids=active_b, prm_active_mask=mask, use_cutoff=True)
            base_ref_h = base_ref_model(test_x, active_bank_ids=active_b, prm_active_mask=mask, use_cutoff=True)
            max_delta = (teacher_h - base_ref_h).abs().max().item()
            assert max_delta == 0.0, f"Teacher output drifted from base model: max delta {max_delta}"

    # 2. Verify int4_sym_g32 manifest and exported shards
    manifest_file = os.path.join(export_dir, "prm_manifest.json")
    assert os.path.isfile(manifest_file), "prm_manifest.json was not generated!"
    with open(manifest_file, encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["wave_id"] == 1
    assert manifest["active_bank_ids"] == [0, 1, 2, 3]
    for shard in manifest["shards"]:
        shard_path = os.path.join(export_dir, shard["file"])
        assert os.path.isfile(shard_path)
        with open(shard_path, "rb") as sf:
            assert hashlib.sha256(sf.read()).hexdigest() == shard["sha256"]

    # 3. Verify sealed pre_attn JSON
    assert os.path.isfile(sealed_path), "sealed_pre_attn_sha256.json was not created!"
    with open(sealed_path, encoding="utf-8") as f:
        sealed_data = json.load(f)
    assert sealed_data["wave_id"] == 1
    actual_pre_attn_hashes = compute_pre_attn_sha256(model, (2, 3))
    assert sealed_data["sha256"] == actual_pre_attn_hashes


def test_checkpoint_interrupt_and_resume(tmp_path) -> None:
    """Verify interrupting training midway and resuming from NVMe checkpoint seamlessly."""
    torch.manual_seed(100)
    dim = 32
    ckpt_dir = str(tmp_path / "ckpt_resume")
    export_dir = str(tmp_path / "export_resume")

    model = IsomorphicKimiK31BlockAttnResModel(
        hidden_size=dim,
        num_layers=4,
        cutoff_layer=2,
        prm_mount_layers=(2, 3),
        total_banks=8,
    )
    lm_head = nn.Linear(dim, 64, bias=False)

    config = PRMCPTConfig(
        wave_id=1,
        total_waves=2,
        banks_per_wave=4,
        wave_banks=[0, 1, 2, 3],
        hidden_size=dim,
        fill_steps=6,
        polish_steps=2,
        opd_steps=2,
        checkpoint_dir=ckpt_dir,
        export_dir=export_dir,
        checkpoint_interval=2,
        checkpoint_shard_bytes=1024 * 1024,
    )

    from miles_plugins.models.kimi_k3.prm_v6.freeze_and_cutoff import configure_prm_v6_trainable_stage

    trainer = PRMCPTTrainer(model=model, config=config, lm_head=lm_head)
    cpt_samples = [_make_sample(4, dim, [0, 1], 3000 + i) for i in range(10)]

    # Run fill phase and save checkpoint at step 2
    trainer.phase = "fill"
    configure_prm_v6_trainable_stage(model, stage="fill", active_bank_ids=config.wave_banks)
    trainer._setup_optimizers("fill")
    trainer._train_step_cpt(cpt_samples[0])
    trainer.phase_step = 1
    trainer.global_step = 1
    trainer._train_step_cpt(cpt_samples[1])
    trainer.phase_step = 2
    trainer.global_step = 2
    trainer.save_checkpoint()

    # Create fresh model and trainer to simulate restart
    fresh_model = IsomorphicKimiK31BlockAttnResModel(
        hidden_size=dim,
        num_layers=4,
        cutoff_layer=2,
        prm_mount_layers=(2, 3),
        total_banks=8,
    )
    fresh_lm_head = nn.Linear(dim, 64, bias=False)
    resumed_trainer = PRMCPTTrainer(model=fresh_model, config=config, lm_head=fresh_lm_head)

    step, phase = resumed_trainer.resume_from_checkpoint()
    assert step == 2
    assert phase == "fill"
    assert resumed_trainer.phase_step == 2
    assert resumed_trainer.seen_doc_hashes == {3000, 3001}

    # Verify duplicate document rejection on previously seen hash
    with pytest.raises(RuntimeError, match="Duplicate document hash"):
        resumed_trainer._train_step_cpt(cpt_samples[0])


def test_wave2_transition_frozen_banks_and_tamper_breaker(tmp_path) -> None:
    """Verify Wave 2 skips Polish, keeps Wave 1 weights 100% frozen, and refuses tampered pre_attn."""
    torch.manual_seed(200)
    dim = 32
    num_layers = 4
    total_banks = 8

    ckpt_dir = str(tmp_path / "ckpt_wave2")
    export_dir = str(tmp_path / "export_wave2")
    sealed_path = str(tmp_path / "sealed_pre_attn_sha256.json")

    model = IsomorphicKimiK31BlockAttnResModel(
        hidden_size=dim,
        num_layers=num_layers,
        cutoff_layer=2,
        prm_mount_layers=(2, 3),
        total_banks=total_banks,
    )
    lm_head = nn.Linear(dim, 64, bias=False)

    # 1. Complete Wave 1
    cfg_w1 = PRMCPTConfig(
        wave_id=1,
        total_waves=2,
        banks_per_wave=4,
        wave_banks=[0, 1, 2, 3],
        hidden_size=dim,
        fill_steps=2,
        polish_steps=2,
        opd_steps=2,
        checkpoint_dir=str(tmp_path / "ckpt_w1"),
        export_dir=export_dir,
        sealed_sha256_path=sealed_path,
        checkpoint_interval=2,
    )
    t1 = PRMCPTTrainer(model=model, config=cfg_w1, lm_head=lm_head)
    fill_w1 = [_make_sample(4, dim, [0, 1], 4000 + i) for i in range(5)]
    polish_w1 = [_make_sample(4, dim, [0, 1], 4500 + i) for i in range(5)]
    opd_w1 = [_make_sample(4, dim, [0, 1], 5000 + i) for i in range(5)]
    t1.train_wave(cpt_data=fill_w1, polish_data=polish_w1, opd_data=opd_w1)

    # Snapshot sealed pre_attn and Wave 1 bank weights
    sealed_pre_attn_before = compute_pre_attn_sha256(model, (2, 3))
    wave1_bank_hashes_before = {
        b: (
            compute_param_sha256(model.shared_memory_table.banks[b].u),
            compute_param_sha256(model.shared_memory_table.banks[b].v),
        )
        for b in [0, 1, 2, 3]
    }

    # 2. Enter Wave 2: active banks [4, 5, 6, 7]
    cfg_w2 = PRMCPTConfig(
        wave_id=2,
        total_waves=2,
        banks_per_wave=4,
        wave_banks=[4, 5, 6, 7],
        hidden_size=dim,
        fill_steps=3,
        polish_steps=0,  # Wave >= 2 must strictly skip Polish
        opd_steps=2,
        checkpoint_dir=ckpt_dir,
        export_dir=export_dir,
        sealed_sha256_path=sealed_path,
        checkpoint_interval=2,
    )
    t2 = PRMCPTTrainer(model=model, config=cfg_w2, lm_head=lm_head)
    fill_w2 = [_make_sample(4, dim, [4, 5], 6000 + i) for i in range(5)]
    opd_w2 = [_make_sample(4, dim, [4, 5], 7000 + i) for i in range(5)]
    t2.train_wave(cpt_data=fill_w2, opd_data=opd_w2)

    # Verify zero-drift on pre_attn and Wave 1 banks throughout Wave 2
    sealed_pre_attn_after = compute_pre_attn_sha256(model, (2, 3))
    assert sealed_pre_attn_before == sealed_pre_attn_after, "pre_attn drifted during Wave 2!"

    for b in [0, 1, 2, 3]:
        u_hash = compute_param_sha256(model.shared_memory_table.banks[b].u)
        v_hash = compute_param_sha256(model.shared_memory_table.banks[b].v)
        assert (u_hash, v_hash) == wave1_bank_hashes_before[b], f"Wave 1 bank {b} modified during Wave 2!"

    # 3. Test Hard Breaker: deliberately tamper 1 element of pre_attn
    with torch.no_grad():
        model.layers[2].self_attention.weight.data[0, 0] += 0.05

    t3 = PRMCPTTrainer(model=model, config=cfg_w2, lm_head=lm_head)
    with pytest.raises(RuntimeError, match="Mounted layer pre_attn SHA-256 drift or tampering detected"):
        t3.preflight_wave_start()
