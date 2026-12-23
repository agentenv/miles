# tests/fast/prm_v6/test_host_sparse_adamw_and_streaming.py
"""Tests for Task 3: HostSparseAdamW, NVMe Checkpointing, int4_sym_g32, and uint32 streaming."""

import gc
import json
import os
import sys
import tempfile
import time

import pytest
import torch
import torch.nn as nn
from tools.preprocess_prm_uint32_shards import preprocess_jsonl

from miles.data.streaming_uint32_mmap import RollingShardPrefetchManager, StreamingUint32MmapDataset
from miles_plugins.models.kimi_k3.prm_v6.quant_int4_g32 import (
    compute_sqnr,
    dequantize_int4_sym_g32,
    export_prm_manifest_and_archive,
    quantize_int4_sym_g32,
)
from miles_plugins.optim import host_sparse_adamw
from miles_plugins.optim.host_sparse_adamw import (
    HostSparseAdamW,
    allocate_host_fp32,
    allocate_pageable_thp,
    get_sparse_adamw_lib,
    parse_cpulist,
    partition_slots_proportional,
    plan_pool_workers,
    pool_worker_cpus,
)
from miles_plugins.optim.nvme_dual_slot_ckpt import DualSlotNVMeCheckpointer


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

    for _step in range(6):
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


# ---------------------------------------------------------------------------
# Asynchronous overlap: the sync point is wherever the caller needs the weights
# ---------------------------------------------------------------------------

KERNEL_DELAY_S = 0.15


def _slow_kernel_optimizer(param: nn.Parameter) -> HostSparseAdamW:
    """An always-asynchronous optimizer whose host update takes at least ``KERNEL_DELAY_S``."""
    opt = HostSparseAdamW([param], lr=1e-3, num_threads=1, sync_warmup_steps=0)
    apply_kernel = opt._apply_kernel

    def delayed(update):
        time.sleep(KERNEL_DELAY_S)
        apply_kernel(update)

    opt._apply_kernel = delayed
    return opt


def test_async_update_overlaps_the_work_before_wait_for_weights():
    torch.manual_seed(3)
    initial = torch.randn(16, 32)
    grads = torch.randn(2, 32)
    reference_param = nn.Parameter(initial.clone())
    reference = HostSparseAdamW([reference_param], lr=1e-3, num_threads=1, sync_warmup_steps=10**6)
    reference.step(active_slot_ids=[1, 5], active_grads=grads)
    assert not reference.has_pending_async_step and reference.last_async_overlap_ms == 0.0

    # the trainer's order with the sync point at the first layer that reads the table: step, then the next
    # step's data fetch and frozen early layers, then wait_for_weights
    param = nn.Parameter(initial.clone())
    opt = _slow_kernel_optimizer(param)
    opt.step(active_slot_ids=[1, 5], active_grads=grads)
    assert opt.has_pending_async_step
    assert torch.equal(param.data, initial)  # not written yet: nothing before the sync point may read the table
    time.sleep(2 * KERNEL_DELAY_S)  # "L0..L26": longer than the host update
    opt.wait_for_weights()
    assert not opt.has_pending_async_step
    assert torch.equal(param.data, reference_param.data)
    overlapped = (opt.last_async_overlap_ms, opt.last_wait_ms)
    assert overlapped[0] >= 0.9 * KERNEL_DELAY_S * 1e3  # the whole host update ran beside the caller
    assert overlapped[1] < 0.5 * KERNEL_DELAY_S * 1e3  # so the sync point did not wait for it

    opt.wait_for_weights()  # idempotent: nothing pending, the last update's timings stay
    opt.synchronize()
    assert (opt.last_async_overlap_ms, opt.last_wait_ms) == overlapped

    # the old order, waiting right after the step: the caller pays for the whole update
    param = nn.Parameter(initial.clone())
    opt = _slow_kernel_optimizer(param)
    opt.step(active_slot_ids=[1, 5], active_grads=grads)
    opt.wait_for_weights()
    assert torch.equal(param.data, reference_param.data)
    assert opt.last_wait_ms >= 0.9 * KERNEL_DELAY_S * 1e3
    assert opt.last_async_overlap_ms < 0.5 * KERNEL_DELAY_S * 1e3


# ---------------------------------------------------------------------------
# NUMA placement, CPU affinity and the persistent kernel pool
# ---------------------------------------------------------------------------


def test_pool_workers_stay_on_this_ranks_cpus_of_an_asymmetric_node():
    # Node 0 has CPUs 0..63, node 1 has 64..104 (41 CPUs; 105..127 are offline / outside the affinity mask)
    topology = {0: sorted(parse_cpulist("0-63")), 1: sorted(parse_cpulist("64..104"))}
    plans = [plan_pool_workers(topology, num_threads=13, local_rank=rank, local_world_size=8) for rank in range(8)]
    for rank, workers in enumerate(plans):
        assert len(workers) == 13
        by_node = {node: cpus for node, cpus in workers}
        # this rank's share: every 8th CPU of each node, 8 of node 0 and 5 or 6 of node 1
        assert by_node[0] == topology[0][rank::8] and by_node[1] == topology[1][rank::8]
        assert [node for node, _ in workers] == sorted(node for node, _ in workers)  # node 0's workers first
        on_node0 = sum(node == 0 for node, _ in workers)
        # in proportion to the share: 8 CPUs of node 0 against 6 (rank 0) or 5 of node 1
        assert on_node0 == round(13 * 8 / (8 + len(by_node[1]))) and on_node0 in (7, 8)
        assert max(cpu for _, cpus in workers for cpu in cpus) <= 104  # never an offline core
    used = [frozenset(cpu for _, cpus in workers for cpu in cpus) for workers in plans]
    assert all(not (used[a] & used[b]) for a in range(8) for b in range(a + 1, 8))  # ranks never share a core

    # the environment a launcher gives each rank is the default
    assert plan_pool_workers({0: [4, 5, 6, 7]}, num_threads=2, local_rank=1, local_world_size=2) == [
        (0, [5, 7]),
        (0, [5, 7]),
    ]
    # fewer CPUs than ranks on the node: the ranks share them rather than getting none
    assert plan_pool_workers({0: [2, 3]}, num_threads=1, local_rank=5, local_world_size=8) == [(0, [2, 3])]


def _fake_two_node_sysfs(root: str) -> None:
    for node, cpulist in ((0, "0-1"), (1, "2-3")):
        os.makedirs(os.path.join(root, f"node{node}"))
        with open(os.path.join(root, f"node{node}", "cpulist"), "w", encoding="utf-8") as f:
            f.write(cpulist + "\n")


def test_kernel_tasks_follow_the_numa_parts_of_the_host_state(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    _fake_two_node_sysfs(str(tmp_path))
    num_slots, slot_dim = 256, 8
    torch.manual_seed(11)
    initial = torch.randn(num_slots, slot_dim)
    param = nn.Parameter(initial.clone())
    opt = HostSparseAdamW(
        [param], lr=1e-3, num_threads=4, sync_warmup_steps=10**6, sysfs_root=str(tmp_path), affinity_mask={0, 1, 2, 3}
    )
    assert opt.numa_topology == {0: [0, 1], 1: [2, 3]}
    assert opt.pool_workers == [(0, [0, 1]), (0, [0, 1]), (1, [2, 3]), (1, [2, 3])]
    layout = opt._host_layouts[param]
    assert layout.numa_parts == ((0, 0, 128), (1, 128, 256))  # node 0's workers own the first half of the rows

    every_row = torch.arange(num_slots)
    assert opt._kernel_tasks(every_row, layout) == [(0, 64, 0), (64, 128, 1), (128, 192, 2), (192, 256, 3)]
    # rows of node 1's half only go to node 1's workers
    assert opt._kernel_tasks(torch.arange(128, 256), layout) == [(0, 64, 2), (64, 128, 3)]
    # rows in no order cannot be cut by node: an even split over all workers
    assert [worker for _, _, worker in opt._kernel_tasks(every_row.flip(0), layout)] == [0, 1, 2, 3]
    assert opt._kernel_tasks(torch.arange(8), layout) == []  # few rows: the calling thread

    # the split never changes the result
    grads = torch.randn(num_slots, slot_dim)
    single_param = nn.Parameter(initial.clone())
    single = HostSparseAdamW([single_param], lr=1e-3, num_threads=1, sync_warmup_steps=10**6)
    for optimizer in (opt, single):
        for _ in range(3):
            optimizer.step(active_slot_ids=every_row, active_grads=grads)
    assert torch.equal(opt.state[param]["master_weight"], single.state[single_param]["master_weight"])
    assert torch.equal(param.data, single_param.data)


def test_kernel_pool_is_persistent_and_pins_only_allowed_cpus():
    lib = get_sparse_adamw_lib()
    num_slots, slot_dim = 512, 8
    param = nn.Parameter(torch.zeros(num_slots, slot_dim))
    opt = HostSparseAdamW([param], lr=1e-3, num_threads=4, sync_warmup_steps=10**6)
    assert len(opt.pool_workers) == 4 and lib.sparse_adamw_pool_size() >= 4

    if hasattr(os, "sched_getaffinity"):  # Linux: every worker is pinned inside this process's affinity mask
        allowed = set(os.sched_getaffinity(0))
        assert opt.pinned_workers == 4
        for worker, (_, planned_cpus) in enumerate(opt.pool_workers):
            pinned = pool_worker_cpus(lib, worker)
            assert pinned and set(pinned) <= allowed and set(pinned) <= set(planned_cpus)
    else:
        assert opt.pinned_workers == 0 and pool_worker_cpus(lib, 0) == []

    grads = torch.randn(num_slots, slot_dim)
    opt.step(active_slot_ids=torch.arange(num_slots), active_grads=grads)
    threads_after_first_step = lib.sparse_adamw_pool_threads_created()
    for _ in range(20):
        opt.step(active_slot_ids=torch.arange(num_slots), active_grads=grads)
    opt.zero_moments()
    assert lib.sparse_adamw_pool_threads_created() == threads_after_first_step  # no thread per call
    assert pool_worker_cpus(lib, 10**6) == []


def test_offline_or_foreign_cpus_are_never_pinned():
    """An affinity list naming CPUs this process may not use (offline cores, another cgroup's) pins nothing and
    the update still runs."""
    foreign_cpus = {100_000, 100_001}  # beyond any machine, and beyond the kernel's CPU mask
    param = nn.Parameter(torch.zeros(256, 8))
    opt = HostSparseAdamW([param], lr=1e-3, num_threads=2, sync_warmup_steps=10**6, affinity_mask=foreign_cpus)
    assert opt.pinned_workers == 0
    opt.step(active_slot_ids=torch.arange(256), active_grads=torch.ones(256, 8))
    assert (param.data != 0).all()


def test_host_state_uses_pageable_huge_page_mappings_on_linux(monkeypatch):
    rows, dim = 1024, 1024  # 4 MiB: two huge pages
    tensor = allocate_host_fp32(rows, dim, numa_parts=((0, 0, rows // 2), (0, rows // 2, rows)))
    assert tensor.shape == (rows, dim) and tensor.dtype == torch.float32 and not tensor.any()
    tensor[-1, -1] = 7.0
    gc.collect()  # the mapping lives as long as the tensor
    assert tensor[-1, -1] == 7.0 and tensor.sum() == 7.0

    region = allocate_pageable_thp(4 << 20)
    if sys.platform == "linux":
        assert region is not None and len(region) == 4 << 20
    else:
        assert region is None  # callers fall back to the regular allocator
    assert allocate_pageable_thp(0) is None
    small = allocate_host_fp32(4, 4)
    assert small.shape == (4, 4) and not small.any()

    # an optimizer whose states live in such mappings computes what a regular one does, and snapshots restore
    torch.manual_seed(5)
    initial, grads = torch.randn(64, 16), torch.randn(64, 16)
    regular_param = nn.Parameter(initial.clone())
    regular = HostSparseAdamW([regular_param], lr=1e-3, num_threads=1, sync_warmup_steps=10**6)
    monkeypatch.setattr(host_sparse_adamw, "THP_MIN_BYTES", 0)
    mapped_param = nn.Parameter(initial.clone())
    mapped = HostSparseAdamW([mapped_param], lr=1e-3, num_threads=1, sync_warmup_steps=10**6)
    assert torch.equal(mapped.state[mapped_param]["master_weight"], initial)
    for optimizer in (regular, mapped):
        optimizer.step(active_slot_ids=torch.arange(64), active_grads=grads)
    for key in ("master_weight", "exp_avg", "exp_avg_sq", "step_s"):
        assert torch.equal(mapped.state[mapped_param][key], regular.state[regular_param][key]), key
    restored_param = nn.Parameter(initial.clone())
    restored = HostSparseAdamW([restored_param], lr=1e-3, num_threads=1)
    restored.load_state_dict(mapped.state_dict())
    assert torch.equal(restored.state[restored_param]["exp_avg_sq"], regular.state[regular_param]["exp_avg_sq"])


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
