# tests/fast/prm_v6/test_host_sparse_adamw_and_streaming.py
"""Tests for Task 3: HostSparseAdamW, NVMe Checkpointing, int4_sym_g32, and uint32 streaming."""

import json
import os
import shutil
import tempfile
import pytest
import torch
import torch.nn as nn

from miles_plugins.optim.host_sparse_adamw import (
    HostSparseAdamW,
    parse_cpulist,
    get_numa_topology,
    partition_slots_proportional,
)
from miles_plugins.optim.nvme_dual_slot_ckpt import DualSlotNVMeCheckpointer
from miles_plugins.models.kimi_k3.prm_v6.quant_int4_g32 import (
    quantize_int4_sym_g32,
    dequantize_int4_sym_g32,
    compute_sqnr,
    export_prm_manifest_and_archive,
)
from tools.preprocess_prm_uint32_shards import preprocess_jsonl, ShardWriter
from miles.data.streaming_uint32_mmap import StreamingUint32MmapDataset, RollingShardPrefetchManager


def test_sparse_adamw_weight_decay_zero_enforced():
    param = nn.Parameter(torch.randn(8, 32))
    with pytest.raises(ValueError, match="strictly requires weight_decay == 0.0"):
        HostSparseAdamW([param], weight_decay=1e-4)


def test_sparse_adamw_cold_slots_unmoved_and_active_matches_pytorch():
    num_slots = 32
    slot_dim = 64
    torch.manual_seed(1234)
    initial_w = torch.randn(num_slots, slot_dim, dtype=torch.float32)

    p_sparse = nn.Parameter(initial_w.clone())
    opt_sparse = HostSparseAdamW([p_sparse], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, sync_warmup_steps=10)

    p_ref = nn.Parameter(initial_w.clone())
    opt_ref = torch.optim.AdamW([p_ref], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    active_slots = [2, 7, 19, 28]

    for step in range(6):
        grads = torch.randn(len(active_slots), slot_dim)

        # Sparse step
        opt_sparse.step(active_slot_ids=active_slots, active_grads=grads)

        # PyTorch reference step
        full_grad = torch.zeros_like(p_ref)
        full_grad[active_slots] = grads
        p_ref.grad = full_grad
        opt_ref.step()

    # Cold slots must be bit-for-bit identical
    cold_slots = [i for i in range(num_slots) if i not in active_slots]
    assert torch.equal(p_sparse.data[cold_slots], initial_w[cold_slots]), "Unhit cold slots changed!"

    # Active slots must match PyTorch within atol <= 1e-6
    diff = (p_sparse.data[active_slots] - p_ref.data[active_slots]).abs().max().item()
    assert diff <= 1e-6, f"Active slots diff {diff} exceeds 1e-6 tolerance"


def test_sparse_adamw_asymmetric_numa_affinity():
    # Asymmetric CPU layout: Node 0 has 0..63 (64 cores), Node 1 has 64..104 (41 cores)
    node0_cpus = sorted(list(parse_cpulist("0-63")))
    node1_cpus = sorted(list(parse_cpulist("64..104")))
    assert len(node0_cpus) == 64
    assert len(node1_cpus) == 41

    mock_topo = {0: node0_cpus, 1: node1_cpus}
    partitions = partition_slots_proportional(105, mock_topo)

    assert len(partitions) == 2
    # Node 0 slice
    assert partitions[0][0] == 0
    assert partitions[0][1] == 0
    assert partitions[0][2] == 64
    assert partitions[0][3] == node0_cpus

    # Node 1 slice
    assert partitions[1][0] == 1
    assert partitions[1][1] == 64
    assert partitions[1][2] == 105
    assert partitions[1][3] == node1_cpus

    # Confirm no core > 104 is assigned
    all_assigned = partitions[0][3] + partitions[1][3]
    assert max(all_assigned) == 104
    assert len(all_assigned) == 105


def test_sparse_adamw_zero_moments_and_async():
    num_slots = 16
    slot_dim = 32
    p = nn.Parameter(torch.randn(num_slots, slot_dim))
    opt = HostSparseAdamW([p], lr=1e-3, sync_warmup_steps=2)

    active_slots = [1, 5]
    grads = torch.randn(len(active_slots), slot_dim)

    # Step 0 (sync)
    opt.step(active_slot_ids=active_slots, active_grads=grads)
    # Step 1 (sync)
    opt.step(active_slot_ids=active_slots, active_grads=grads)
    # Step 2 (async warmup exceeded, background thread)
    opt.step(active_slot_ids=active_slots, active_grads=grads)
    opt.synchronize()

    state = opt.state[p]
    assert (state["step_s"][active_slots] == 3).all()
    assert (state["exp_avg"][active_slots] != 0).any()

    # Zero moments on CPT -> OPD entry
    opt.zero_moments(reset_steps=True)
    assert (state["exp_avg"] == 0).all()
    assert (state["exp_avg_sq"] == 0).all()
    assert (state["step_s"] == 0).all()


def test_nvme_checkpoint_reject_workspace_and_space():
    with pytest.raises(ValueError, match="Shared filesystem path"):
        DualSlotNVMeCheckpointer("/workspace/my_ckpt", shard_bytes=1024, validate_fs=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        huge_bytes = 100 * 1024 * 1024 * 1024 * 1024  # 100 TB
        with pytest.raises(RuntimeError, match="Insufficient NVMe space"):
            DualSlotNVMeCheckpointer(tmpdir, shard_bytes=huge_bytes, validate_fs=False)


def test_nvme_checkpoint_dual_slot_and_fallback():
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = DualSlotNVMeCheckpointer(tmpdir, shard_bytes=1024, safety_margin_bytes=1024, validate_fs=False)

        # 1. Save step 1 -> slot_0
        state1 = {"model": torch.tensor([1.0, 2.0]), "step": 1}
        dir1 = ckpt.save_checkpoint(step=1, state_dict=state1)
        assert "slot_0" in dir1
        assert ckpt.get_latest_slot_name() == "slot_0"

        # 2. Save step 2 -> slot_1
        state2 = {"model": torch.tensor([3.0, 4.0]), "step": 2}
        dir2 = ckpt.save_checkpoint(step=2, state_dict=state2)
        assert "slot_1" in dir2
        assert ckpt.get_latest_slot_name() == "slot_1"

        # Load latest intact checkpoint
        loaded_state, step, slot = ckpt.load_checkpoint()
        assert step == 2
        assert slot == "slot_1"
        assert torch.equal(loaded_state["model"], state2["model"])

        # 3. Simulate corruption of slot_1 (interrupted write crash)
        slot1_pt = os.path.join(tmpdir, "slot_1", "checkpoint.pt")
        with open(slot1_pt, "wb") as f:
            f.write(b"corrupted truncated data")

        # Load should automatically fall back to slot_0
        fallback_state, fb_step, fb_slot = ckpt.load_checkpoint()
        assert fb_step == 1
        assert fb_slot == "slot_0"
        assert torch.equal(fallback_state["model"], state1["model"])


def test_quant_int4_g32_and_dequant():
    torch.manual_seed(999)
    hidden_size = 7168
    num_slots = 8
    # FP32 master weights [num_slots, 2 * hidden_size]
    weights = torch.randn(num_slots, 2 * hidden_size, dtype=torch.float32)

    packed, raw_bytes, stride_bytes = quantize_int4_sym_g32(weights, group_size=32)

    # Validate exact layout constants for hidden_size=7168
    assert raw_bytes == 8064
    assert stride_bytes == 8064
    assert packed.shape == (num_slots, 8064)
    assert packed.dtype == torch.uint8

    # Dequantize
    recon = dequantize_int4_sym_g32(packed, hidden_size=hidden_size, group_size=32)
    assert recon.shape == weights.shape

    # SQNR >= 19.5 dB
    sqnr = compute_sqnr(weights, recon)
    assert sqnr >= 19.5, f"SQNR {sqnr} dB is below 19.5 dB threshold"


def test_quant_int4_g32_manifest_export():
    with tempfile.TemporaryDirectory() as tmpdir:
        hidden_size = 128
        weights = {
            (27, 0): torch.randn(4, 2 * hidden_size),
            (27, 1): torch.randn(4, 2 * hidden_size),
        }

        manifest_path, manifest = export_prm_manifest_and_archive(
            output_dir=tmpdir,
            wave_id=1,
            hidden_size=hidden_size,
            bank_weights=weights,
            active_bank_ids=[0, 1],
            mount_layers=[27],
            group_size=32,
        )

        assert os.path.isfile(manifest_path)
        assert manifest["format"] == "prm_v6_int4_sym_g32"
        assert manifest["version"] == 1
        assert manifest["wave_id"] == 1
        assert len(manifest["shards"]) == 2
        for s in manifest["shards"]:
            assert os.path.isfile(os.path.join(tmpdir, s["file"]))
            assert len(s["sha256"]) == 64


def test_streaming_uint32_mmap_dataset_and_dedup():
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = os.path.join(tmpdir, "corpus.jsonl")
        shards_dir = os.path.join(tmpdir, "shards")

        # Document containing token ID > 65535 (up to 163839)
        doc1 = {"id": "d1", "tokens": [10, 65536, 120000, 163839], "system_prefix_len": 2}
        doc2 = {"id": "d2", "tokens": [70000, 80000, 90000], "system_prefix_len": 0}

        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(doc1) + "\n")
            f.write(json.dumps(doc2) + "\n")

        preprocess_jsonl(jsonl_path, shards_dir, shard_size_tokens=100)

        dataset = StreamingUint32MmapDataset(shards_dir)
        samples = list(dataset)

        assert len(samples) == 2
        # Verify no truncation on high token IDs
        assert samples[0]["input_ids"].tolist() == [10, 65536, 120000, 163839]
        assert samples[0]["prm_active_mask"].tolist() == [False, False, True, True]
        assert samples[1]["input_ids"].tolist() == [70000, 80000, 90000]
        assert samples[1]["prm_active_mask"].tolist() == [True, True, True]

        # Duplicate doc_hash64 test: must raise RuntimeError
        dup_jsonl = os.path.join(tmpdir, "dup.jsonl")
        dup_shards = os.path.join(tmpdir, "dup_shards")
        with open(dup_jsonl, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": "duplicate_id", "tokens": [1, 2, 3]}) + "\n")
            f.write(json.dumps({"id": "duplicate_id", "tokens": [4, 5, 6]}) + "\n")

        preprocess_jsonl(dup_jsonl, dup_shards, shard_size_tokens=100)
        dup_dataset = StreamingUint32MmapDataset(dup_shards)
        with pytest.raises(RuntimeError, match="Duplicate document hash"):
            list(dup_dataset)


def test_rolling_shard_eviction():
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = RollingShardPrefetchManager(local_cache_dir=tmpdir)
        s1_bin = os.path.join(tmpdir, "shard_000000.bin")
        s1_idx = os.path.join(tmpdir, "shard_000000.idx")
        s2_bin = os.path.join(tmpdir, "shard_000001.bin")
        s2_idx = os.path.join(tmpdir, "shard_000001.idx")

        for f in (s1_bin, s1_idx, s2_bin, s2_idx):
            with open(f, "wb") as fp:
                fp.write(b"data")

        # Mark only shard 0 as completed
        mgr.record_completed("shard_000000.bin")

        # Evicting shard 0 should delete it
        evicted = mgr.evict_completed(["shard_000000.bin"])
        assert len(evicted) == 2
        assert not os.path.exists(s1_bin)
        assert not os.path.exists(s1_idx)

        # Shard 1 must NOT be evicted because it was not marked completed
        mgr.evict_completed(["shard_000001.bin"])
        assert os.path.exists(s2_bin)
        assert os.path.exists(s2_idx)
