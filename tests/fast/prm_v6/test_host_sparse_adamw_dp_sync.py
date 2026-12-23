# tests/fast/prm_v6/test_host_sparse_adamw_dp_sync.py
"""Multi-process (gloo) tests for cross-DP sparse gradient sync, ordered async write-back,
per-rank dual-slot NVMe snapshots with dataloader cursors, and atomic kernel JIT."""

import ctypes
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from miles_plugins.optim import host_sparse_adamw, nvme_dual_slot_ckpt
from miles_plugins.optim.host_sparse_adamw import HostSparseAdamW, build_sparse_adamw_library
from miles_plugins.optim.nvme_dual_slot_ckpt import (
    DATA_FILE,
    LATEST_FILE,
    META_FILE,
    DataloaderCursor,
    DualSlotNVMeCheckpointer,
    ShardTopology,
    SnapshotKey,
    compute_seen_hashes_digest,
    find_common_consistent_snapshot,
    find_common_consistent_step,
    find_common_consistent_step_across_ranks,
    intact_snapshots,
    rank_dir_name,
)

NUM_SLOTS = 96
SLOT_DIM = 16
ROWS_PER_MICROBATCH = 5
STEPS = 5
LR = 1e-2
DOCS_PER_FILE = 3
DOC_BYTES = 4096
SPAWN_TIMEOUT_S = 120

SYNC_VARIANTS = ("sync", "step_async_mode", "step_async_api")


# ---------------------------------------------------------------------------
# Deterministic toy workload shared by workers and the single-process reference
# ---------------------------------------------------------------------------


def _initial_table(dtype: torch.dtype) -> torch.Tensor:
    gen = torch.Generator().manual_seed(0)
    return torch.randn(NUM_SLOTS, SLOT_DIM, generator=gen).to(dtype)


def _microbatch(rank: int, doc_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(10_000 * rank + doc_idx)
    ids = torch.randint(0, NUM_SLOTS, (ROWS_PER_MICROBATCH,), generator=gen)
    targets = torch.randn(ROWS_PER_MICROBATCH, SLOT_DIM, generator=gen)
    return ids, targets


def _loss(param: torch.Tensor, ids: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return ((param[ids].float() - targets) ** 2).mean()


def _local_grad(param: nn.Parameter, rank: int, doc_idx: int) -> tuple[torch.Tensor, float]:
    param.grad = None
    loss = _loss(param, *_microbatch(rank, doc_idx))
    loss.backward()
    return param.grad.detach().clone(), loss.item()


def _embedding_grad(param: nn.Parameter, rank: int, doc_idx: int, sparse: bool = False) -> tuple[torch.Tensor, float]:
    """PeerSwiGLU-style lookup; ``sparse=True`` yields a COO ``param.grad`` of O(hits * H).

    Slot ids within one microbatch are distinct so the COO and dense backward kernels have no
    duplicate-row accumulation whose summation order could differ.
    """
    gen = torch.Generator().manual_seed(20_000 * rank + doc_idx)
    ids = torch.randperm(NUM_SLOTS, generator=gen)[:ROWS_PER_MICROBATCH]
    targets = torch.randn(ROWS_PER_MICROBATCH, SLOT_DIM, generator=gen)
    param.grad = None
    loss = ((F.embedding(ids, param, sparse=sparse).float() - targets) ** 2).mean()
    loss.backward()
    assert param.grad.is_sparse == sparse
    return param.grad.detach().to_dense() if sparse else param.grad.detach().clone(), loss.item()


def _reference_run(world_size: int, dtype: torch.dtype, grad_fn=_local_grad) -> tuple[torch.Tensor, torch.Tensor]:
    """Single process applying the global-batch (rank-ordered FP32 mean) gradient."""
    param = nn.Parameter(_initial_table(dtype))
    opt = HostSparseAdamW([param], lr=LR, num_threads=1, sync_warmup_steps=10**6)
    for step in range(STEPS):
        total = torch.zeros(NUM_SLOTS, SLOT_DIM, dtype=torch.float32)
        for rank in range(world_size):
            grad, _ = grad_fn(param, rank, step)
            total += grad.float()
        total /= world_size
        param.grad = total.to(dtype)
        opt.step()
    opt.synchronize()
    return opt.state[param]["master_weight"].clone(), param.data.clone()


# ---------------------------------------------------------------------------
# Worker helpers
# ---------------------------------------------------------------------------


def _init_dist(rank: int, world_size: int, init_file: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=Path(init_file).as_uri(), rank=rank, world_size=world_size)


def _run_variant(variant: str, rank: int, dp_group, dtype: torch.dtype, ratio: float) -> dict:
    param = nn.Parameter(_initial_table(dtype))
    warmup = 10**6 if variant == "sync" else 0
    opt = HostSparseAdamW([param], lr=LR, num_threads=1, sync_warmup_steps=warmup, dense_fallback_ratio=ratio)
    modes = []
    for step in range(STEPS):
        opt.wait_for_weights()  # the next forward must see the previous write-back
        _local_grad(param, rank, step)
        if variant == "sync":
            modes.append(opt.sync_sparse_gradients_across_dp(dp_group, dense_fallback_ratio=ratio))
            opt.step()
        elif variant == "step_async_mode":
            opt.step(dp_group=dp_group)
        else:
            opt.step_async(dp_group=dp_group)
        param.grad = None  # freeing grads right after step must not race the async update
    opt.synchronize()
    return {
        "master": opt.state[param]["master_weight"].clone(),
        "device": param.data.clone(),
        "modes": modes,
    }


def _dp_sync_worker(rank: int, world_size: int, init_file: str, out_dir: str, dtype_name: str, ratio: float):
    _init_dist(rank, world_size, init_file)
    try:
        dp_group = dist.new_group(list(range(world_size)))
        dtype = getattr(torch, dtype_name)
        results = {variant: _run_variant(variant, rank, dp_group, dtype, ratio) for variant in SYNC_VARIANTS}
        torch.save(results, os.path.join(out_dir, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


def _spawn(fn, world_size: int, tmp_path: Path, *args) -> None:
    """mp.spawn with a deadline so a collective mismatch fails instead of hanging."""
    init_file = str(tmp_path / f"rendezvous_{fn.__name__}_{time.monotonic_ns()}")
    context = mp.spawn(fn, args=(world_size, init_file, *args), nprocs=world_size, join=False)
    deadline = time.monotonic() + SPAWN_TIMEOUT_S
    while not context.join(timeout=1.0):
        if time.monotonic() > deadline:
            for process in context.processes:
                if process.is_alive():
                    process.kill()
            pytest.fail(f"{fn.__name__} workers did not finish within {SPAWN_TIMEOUT_S}s")


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


# ---------------------------------------------------------------------------
# DP sync tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "world_size, dtype_name, ratio, expected_mode",
    [
        (2, "bfloat16", 0.35, "sparse"),
        (6, "bfloat16", 0.35, "sparse"),  # 24-node EP=32 x DP=6 layout, DP axis simulated
        (2, "float32", 0.0, "dense"),  # forced dense all_reduce fallback
        # BF16 dense fallback: an FP32 sum / world size rounded once, the same bits as the sparse path's reference
        (2, "bfloat16", 0.0, "dense"),
    ],
)
def test_dp_sparse_sync_replicas_bit_identical(tmp_path, world_size, dtype_name, ratio, expected_mode):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    _spawn(_dp_sync_worker, world_size, tmp_path, str(out_dir), dtype_name, ratio)
    results = [torch.load(out_dir / f"rank{rank}.pt") for rank in range(world_size)]

    modes = results[0]["sync"]["modes"]
    assert len(modes) == STEPS and all(step_modes == [expected_mode] for step_modes in modes), modes

    ref_master, ref_device = _reference_run(world_size, getattr(torch, dtype_name))
    for variant in SYNC_VARIANTS:
        for rank in range(world_size):
            res = results[rank][variant]
            # Every DP replica: identical FP32 master and device weights.
            assert _max_abs_diff(res["master"], results[0]["sync"]["master"]) == 0.0, (variant, rank)
            assert _max_abs_diff(res["device"], results[0]["sync"]["device"]) == 0.0, (variant, rank)
            assert torch.equal(res["master"], ref_master), (variant, rank)
            assert torch.equal(res["device"], ref_device), (variant, rank)
            # Device copy is exactly the write-back of the FP32 master.
            assert torch.equal(res["device"], res["master"].to(res["device"].dtype)), (variant, rank)

    # Cold slots (never hit by any rank) stay bit-identical with wd == 0.
    hit = torch.zeros(NUM_SLOTS, dtype=torch.bool)
    for step in range(STEPS):
        for rank in range(world_size):
            hit[_microbatch(rank, step)[0]] = True
    initial = _initial_table(getattr(torch, dtype_name))
    assert (~hit).any()
    assert torch.equal(results[0]["sync"]["device"][~hit], initial[~hit])
    assert torch.equal(results[0]["sync"]["master"][~hit], initial[~hit].float())


COO_VARIANTS = (("coo", 0.35), ("dense", 0.35), ("coo", 0.0), ("dense", 0.0))


def _coo_worker(rank: int, world_size: int, init_file: str, out_dir: str):
    _init_dist(rank, world_size, init_file)
    try:
        dp_group = dist.new_group(list(range(world_size)))
        results = {}
        for layout, ratio in COO_VARIANTS:
            param = nn.Parameter(_initial_table(torch.bfloat16))
            opt = HostSparseAdamW(
                [param], lr=LR, num_threads=1, sync_warmup_steps=1, dense_fallback_ratio=ratio
            )  # step 0 synchronous, later steps asynchronous
            post_sync_layouts = []
            for step in range(STEPS):
                opt.wait_for_weights()
                _embedding_grad(param, rank, step, sparse=layout == "coo")
                opt.step(dp_group=dp_group)
                post_sync_layouts.append(param.grad.is_sparse)
                opt.zero_grad(set_to_none=True)
                assert param.grad is None
            opt.synchronize()
            results[(layout, ratio)] = {
                "master": opt.state[param]["master_weight"].clone(),
                "device": param.data.clone(),
                "post_sync_layouts": post_sync_layouts,
            }
        torch.save(results, os.path.join(out_dir, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


def test_dp_coo_sparse_grad_matches_dense_grad(tmp_path):
    world_size = 2
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    _spawn(_coo_worker, world_size, tmp_path, str(out_dir))
    results = [torch.load(out_dir / f"rank{rank}.pt") for rank in range(world_size)]
    ref_master, ref_device = _reference_run(world_size, torch.bfloat16, grad_fn=_embedding_grad)

    for layout, ratio in COO_VARIANTS:
        key = (layout, ratio)
        for rank in range(world_size):
            res = results[rank][key]
            # COO gradients stay COO through the DP sync (sparse path and dense fallback).
            assert res["post_sync_layouts"] == [layout == "coo"] * STEPS, key
            assert _max_abs_diff(res["master"], results[0][key]["master"]) == 0.0, (key, rank)
            assert _max_abs_diff(res["device"], results[0][key]["device"]) == 0.0, (key, rank)
            assert torch.equal(res["device"], res["master"].to(torch.bfloat16)), (key, rank)
            # COO path is element-wise identical to the dense-gradient path.
            assert torch.equal(res["master"], results[rank][("dense", ratio)]["master"]), (key, rank)
            assert torch.equal(res["device"], results[rank][("dense", ratio)]["device"]), (key, rank)
        if ratio > 0:
            assert torch.equal(results[0][key]["master"], ref_master), key
            assert torch.equal(results[0][key]["device"], ref_device), key


def test_coo_grad_rows_match_dense_scan():
    param = nn.Parameter(_initial_table(torch.float32))
    coo_grad, _ = _embedding_grad(param, rank=0, doc_idx=0, sparse=True)
    coo = param.grad
    coo_ids, coo_rows = host_sparse_adamw._grad_active_rows(coo, NUM_SLOTS)
    dense_ids, dense_rows = host_sparse_adamw._grad_active_rows(coo_grad, NUM_SLOTS)
    assert torch.equal(coo_ids, dense_ids) and torch.equal(coo_rows, dense_rows)
    # Explicitly stored zero rows are not hits.
    padded = torch.sparse_coo_tensor(
        torch.cat([coo.coalesce().indices(), torch.tensor([[NUM_SLOTS - 1]])], dim=1),
        torch.cat([coo.coalesce().values(), torch.zeros(1, SLOT_DIM)]),
        size=coo.shape,
        check_invariants=True,
    )
    assert torch.equal(host_sparse_adamw._grad_active_rows(padded, NUM_SLOTS)[0], dense_ids)


def test_single_process_dp_group_is_passthrough_and_async_matches_sync():
    torch.manual_seed(7)
    grads = [torch.randn(4, SLOT_DIM) for _ in range(STEPS)]
    slots = [3, 11, 40, 77]
    outs = {}
    for warmup in (10**6, 0):
        param = nn.Parameter(_initial_table(torch.bfloat16))
        opt = HostSparseAdamW([param], lr=LR, num_threads=1, sync_warmup_steps=warmup)
        assert opt.sync_sparse_gradients_across_dp(None) == []
        for step in range(STEPS):
            opt.wait_for_weights()
            opt.step(active_slot_ids=slots, active_grads=grads[step], dp_group=None)
        opt.synchronize()
        outs[warmup] = (opt.state[param]["master_weight"].clone(), param.data.clone(), opt.state[param])
    assert torch.equal(outs[0][0], outs[10**6][0])
    assert torch.equal(outs[0][1], outs[10**6][1])
    assert torch.equal(outs[0][1], outs[0][0].to(torch.bfloat16))
    assert not torch.equal(outs[0][1][slots], _initial_table(torch.bfloat16)[slots])

    # reset_moments keeps master weights untouched and clears moments.
    state = outs[0][2]
    master_before = state["master_weight"].clone()
    opt.reset_moments()
    assert torch.equal(state["master_weight"], master_before)
    assert (state["exp_avg"] == 0).all() and (state["exp_avg_sq"] == 0).all() and (state["step_s"] == 0).all()


def test_active_row_scan_is_chunked(monkeypatch):
    grad = torch.zeros(NUM_SLOTS, SLOT_DIM)
    hot = [0, 5, 6, 47, 95]
    grad[hot, 3] = 1.0
    monkeypatch.setattr(host_sparse_adamw, "_ACTIVE_SCAN_CHUNK_ELEMENTS", 7 * SLOT_DIM)
    assert host_sparse_adamw._active_slot_ids(grad).tolist() == hot


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA stream/event write-back path")
def test_cuda_stream_event_async_matches_sync():
    device = torch.device("cuda", torch.cuda.current_device())
    outs = {}
    for warmup in (10**6, 0):
        param = nn.Parameter(_initial_table(torch.bfloat16).to(device))
        opt = HostSparseAdamW([param], lr=LR, num_threads=1, sync_warmup_steps=warmup)
        for step in range(STEPS):
            opt.wait_for_weights()
            _local_grad(param, 0, step)
            opt.step()
            param.grad = None
        opt.synchronize()
        outs[warmup] = (opt.state[param]["master_weight"].clone(), param.data.cpu())
        assert opt.update_stream is not None and opt.weights_ready_event is not None
    assert torch.equal(outs[0][0], outs[10**6][0])
    assert torch.equal(outs[0][1], outs[10**6][1])
    assert torch.equal(outs[0][1], outs[0][0].to(torch.bfloat16))


# ---------------------------------------------------------------------------
# EDP ZeRO-1: each replica holds the host state of the slot rows it owns
# ---------------------------------------------------------------------------

ZERO1_VARIANTS = ("sync", "step_async_api")


def _zero1_optimizer(param, rank: int, world_size: int, warmup: int, ratio: float) -> HostSparseAdamW:
    return HostSparseAdamW(
        [param],
        lr=LR,
        num_threads=1,
        sync_warmup_steps=warmup,
        dense_fallback_ratio=ratio,
        edp_rank=rank,
        edp_world_size=world_size,
    )


def _zero1_worker(rank: int, world_size: int, init_file: str, out_dir: str, dtype_name: str, ratio: float):
    _init_dist(rank, world_size, init_file)
    try:
        edp_group = dist.new_group(list(range(world_size)))
        dtype = getattr(torch, dtype_name)
        results = {}
        for variant in ZERO1_VARIANTS:
            param = nn.Parameter(_initial_table(dtype))
            opt = _zero1_optimizer(param, rank, world_size, 10**6 if variant == "sync" else 0, ratio)
            pending_after_step = []
            for step in range(STEPS):
                _local_grad(param, rank, step)
                if variant == "sync":
                    opt.step(dp_group=edp_group)
                else:
                    opt.step_async(dp_group=edp_group)
                pending_after_step.append(opt.has_pending_async_step)
                param.grad = None
                opt.wait_for_weights()  # the row exchange: a collective every replica enters
                opt.wait_for_weights()  # idempotent
                assert not opt.has_pending_async_step
            saved = opt.state_dict()

            # a fresh replica restores its own shard and rebuilds the whole device table from the masters
            resumed_param = nn.Parameter(torch.zeros_like(param))
            resumed = _zero1_optimizer(resumed_param, rank, world_size, 10**6, ratio)
            resumed.load_state_dict(saved)
            resumed.restore_device_weights_from_master(edp_group)
            foreign = _zero1_optimizer(
                nn.Parameter(_initial_table(dtype)), (rank + 1) % world_size, world_size, 10**6, ratio
            )
            try:
                foreign.load_state_dict(saved)
                foreign_error = ""
            except ValueError as exc:
                foreign_error = str(exc)

            results[variant] = {
                "owned_range": opt.owned_slot_range(param),
                "master": opt.state[param]["master_weight"].clone(),
                "exp_avg_sq": opt.state[param]["exp_avg_sq"].clone(),
                "step_s": opt.state[param]["step_s"].clone(),
                "device": param.data.clone(),
                "host_state_bytes": opt.host_state_bytes(),
                "pending_after_step": pending_after_step,
                "ownership_saved": saved[host_sparse_adamw._EDP_OWNERSHIP_KEY],
                "resumed_device": resumed_param.data.clone(),
                "resumed_master": resumed.state[resumed_param]["master_weight"].clone(),
                "foreign_error": foreign_error,
            }
        torch.save(results, os.path.join(out_dir, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world_size, dtype_name, ratio",
    [
        (6, "bfloat16", 0.35),  # the 24-node layout: EDP = 6
        (2, "bfloat16", 0.35),
        (2, "bfloat16", 0.0),  # dense-fallback gradient sync feeding the owners
    ],
)
def test_edp_zero1_replicas_match_the_unsharded_optimizer(tmp_path, world_size, dtype_name, ratio):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    _spawn(_zero1_worker, world_size, tmp_path, str(out_dir), dtype_name, ratio)
    results = [torch.load(out_dir / f"rank{rank}.pt") for rank in range(world_size)]
    dtype = getattr(torch, dtype_name)
    ref_master, ref_device = _reference_run(world_size, dtype)

    full_state_bytes = HostSparseAdamW([nn.Parameter(_initial_table(dtype))], num_threads=1).host_state_bytes()
    for variant in ZERO1_VARIANTS:
        ranges = [results[rank][variant]["owned_range"] for rank in range(world_size)]
        # the replicas' rows tile the table in rank order
        assert ranges[0][0] == 0 and ranges[-1][1] == NUM_SLOTS, ranges
        assert all(ranges[r][1] == ranges[r + 1][0] for r in range(world_size - 1)), ranges
        for rank in range(world_size):
            res = results[rank][variant]
            start, end = res["owned_range"]
            # the replica keeps FP32 state for its own rows only: 1 / world_size of the unsharded optimizer's
            assert res["master"].shape == (end - start, SLOT_DIM) and res["step_s"].shape == (end - start,)
            assert res["host_state_bytes"] * world_size == full_state_bytes
            # ... and those rows are the unsharded optimizer's, bit for bit
            assert torch.equal(res["master"], ref_master[start:end]), (variant, rank)
            # every replica's device table is whole and identical: owners' rows arrived by all_gather
            assert torch.equal(res["device"], ref_device), (variant, rank)
            assert res["ownership_saved"] == {"edp_rank": rank, "edp_world_size": world_size}
            assert torch.equal(res["resumed_master"], res["master"]), (variant, rank)
            assert torch.equal(res["resumed_device"], ref_device), (variant, rank)
            assert "only restores into the replica that owns the same rows" in res["foreign_error"]
            # an asynchronous step leaves the exchange pending until the next sync point; a synchronous one does not
            assert res["pending_after_step"] == [variant != "sync"] * STEPS, (variant, rank)

    # rows no replica's microbatch hit keep zero moments and zero step counts on their owner
    hit = torch.zeros(NUM_SLOTS, dtype=torch.bool)
    for step in range(STEPS):
        for rank in range(world_size):
            hit[_microbatch(rank, step)[0]] = True
    for rank in range(world_size):
        res = results[rank]["sync"]
        start, end = res["owned_range"]
        cold = ~hit[start:end]
        assert (res["step_s"][cold] == 0).all() and (res["exp_avg_sq"][cold] == 0).all()
        assert (res["step_s"][~cold] > 0).all()


def test_edp_zero1_step_needs_the_edp_group():
    param = nn.Parameter(_initial_table(torch.bfloat16))
    opt = _zero1_optimizer(param, rank=1, world_size=6, warmup=10**6, ratio=0.35)
    assert opt.uses_edp_zero1 and opt.owned_slot_range(param) == (NUM_SLOTS // 6, 2 * NUM_SLOTS // 6)
    _local_grad(param, 0, 0)
    with pytest.raises(RuntimeError, match="needs the EDP"):
        opt.step()  # without the group the rows of the other five replicas would never be updated
    with pytest.raises(ValueError, match="Invalid EDP replica"):
        HostSparseAdamW([param], edp_rank=6, edp_world_size=6)
    # an unsharded snapshot does not restore into a sharded replica
    full = HostSparseAdamW([nn.Parameter(_initial_table(torch.bfloat16))], num_threads=1)
    with pytest.raises(ValueError, match="only restores into the replica"):
        opt.load_state_dict(full.state_dict())


# ---------------------------------------------------------------------------
# 85 microbatches per step: bounded sparse gradients, FP32 accumulation
# ---------------------------------------------------------------------------

MICROBATCHES_PER_STEP = 85  # GBS 2040 / dense DP 24


def _microbatch_backward(param: nn.Parameter, microbatch: int) -> torch.Tensor:
    """One microbatch's sparse backward onto ``param.grad`` (accumulating); returns its dense gradient."""
    gen = torch.Generator().manual_seed(30_000 + microbatch)
    ids = torch.randperm(NUM_SLOTS, generator=gen)[:ROWS_PER_MICROBATCH]
    targets = torch.randn(ROWS_PER_MICROBATCH, SLOT_DIM, generator=gen)
    probe = nn.Parameter(param.detach().clone())
    ((F.embedding(ids, probe).float() - targets) ** 2).mean().backward()
    ((F.embedding(ids, param, sparse=True).float() - targets) ** 2).mean().backward()
    return probe.grad.detach()


def test_uncoalesced_sparse_grads_grow_with_the_microbatch_count():
    param = nn.Parameter(_initial_table(torch.bfloat16))
    opt = HostSparseAdamW([param], lr=LR, num_threads=1)
    for microbatch in range(MICROBATCHES_PER_STEP):
        _microbatch_backward(param, microbatch)
    # autograd adds COO gradients by joining their entries (on CUDA a plain concatenation): far more stored rows
    # than the table has
    assert opt.grad_buffer_rows() > 2 * NUM_SLOTS


@pytest.mark.parametrize("coalesce_every_n", [1, 4])
def test_coalescing_bounds_sparse_grads_over_85_microbatches(coalesce_every_n):
    param = nn.Parameter(_initial_table(torch.bfloat16))
    opt = HostSparseAdamW([param], lr=LR, num_threads=1, sync_warmup_steps=10**6)
    fp32_sum = torch.zeros(NUM_SLOTS, SLOT_DIM, dtype=torch.float32)
    peak = 0
    for microbatch in range(MICROBATCHES_PER_STEP):
        fp32_sum += _microbatch_backward(param, microbatch).float()
        peak = max(peak, opt.grad_buffer_rows())
        opt.accumulate_or_coalesce_sparse_grads(coalesce_every_n=coalesce_every_n)
        if (microbatch + 1) % coalesce_every_n == 0:
            assert param.grad.is_coalesced() and opt.grad_buffer_rows() <= NUM_SLOTS
    # never more than the table's rows plus the microbatches since the last merge, whatever the microbatch count
    assert peak <= NUM_SLOTS + coalesce_every_n * ROWS_PER_MICROBATCH < MICROBATCHES_PER_STEP * ROWS_PER_MICROBATCH
    # no microbatch is lost or counted twice; the sums are BF16 sums, so they match FP32 to BF16 rounding only
    opt.accumulate_or_coalesce_sparse_grads(coalesce_every_n=1)
    assert torch.allclose(param.grad.to_dense().float(), fp32_sum, rtol=2e-2, atol=4e-3)
    with pytest.raises(ValueError, match="coalesce_every_n"):
        opt.accumulate_or_coalesce_sparse_grads(coalesce_every_n=0)


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float32"])
def test_bounded_fp32_buffer_matches_fp32_accumulation(dtype_name):
    dtype = getattr(torch, dtype_name)
    param = nn.Parameter(_initial_table(dtype))
    opt = HostSparseAdamW([param], lr=LR, num_threads=1, sync_warmup_steps=10**6)
    fp32_sum = torch.zeros(NUM_SLOTS, SLOT_DIM, dtype=torch.float32)
    buffer_pointers = set()
    for microbatch in range(MICROBATCHES_PER_STEP):
        fp32_sum += _microbatch_backward(param, microbatch).float()
        opt.accumulate_or_coalesce_sparse_grads(use_bounded_fp32_buffer=True)
        assert param.grad is None  # folded into the buffer: nothing is left to concatenate
        accumulator = opt._grad_accumulators[param]
        buffer_pointers.add(accumulator.buffer.data_ptr())
        assert accumulator.buffer.shape == (NUM_SLOTS, SLOT_DIM) and accumulator.buffer.dtype == torch.float32
        assert opt.grad_buffer_rows() <= NUM_SLOTS
    assert len(buffer_pointers) == 1  # one preallocated buffer for the whole step

    opt.materialize_accumulated_grads()
    assert param.grad.is_sparse and param.grad.is_coalesced() and param.grad.dtype == dtype
    # the 85 microbatches are summed in FP32 and rounded to the table dtype once
    assert torch.equal(param.grad.to_dense(), fp32_sum.to(dtype))
    opt.materialize_accumulated_grads()  # nothing pending: p.grad is left alone
    assert torch.equal(param.grad.to_dense(), fp32_sum.to(dtype))
    assert not accumulator.buffer.any() and not accumulator.hit.any()

    # stepping from the buffer is stepping from that gradient
    expected_param = nn.Parameter(_initial_table(dtype))
    expected = HostSparseAdamW([expected_param], lr=LR, num_threads=1, sync_warmup_steps=10**6)
    expected_param.grad = fp32_sum.to(dtype)
    expected.step()
    opt.zero_grad()
    for microbatch in range(MICROBATCHES_PER_STEP):
        _microbatch_backward(param, microbatch)
        opt.accumulate_or_coalesce_sparse_grads(use_bounded_fp32_buffer=True)
    opt.step()  # materializes the pending sum itself
    assert torch.equal(opt.state[param]["master_weight"], expected.state[expected_param]["master_weight"])
    assert torch.equal(param.data, expected_param.data)


def test_zero_grad_discards_a_pending_fp32_sum():
    param = nn.Parameter(_initial_table(torch.bfloat16))
    opt = HostSparseAdamW([param], lr=LR, num_threads=1, sync_warmup_steps=10**6)
    _microbatch_backward(param, 0)
    opt.accumulate_or_coalesce_sparse_grads(use_bounded_fp32_buffer=True)
    assert opt.grad_buffer_rows() == ROWS_PER_MICROBATCH
    opt.zero_grad()
    assert opt.grad_buffer_rows() == 0
    opt.step()
    assert param.grad is None and torch.equal(param.data, _initial_table(torch.bfloat16))


def test_bounded_fp32_buffer_takes_dense_gradients_too():
    param = nn.Parameter(_initial_table(torch.bfloat16))
    opt = HostSparseAdamW([param], lr=LR, num_threads=1)
    fp32_sum = torch.zeros(NUM_SLOTS, SLOT_DIM, dtype=torch.float32)
    for microbatch in range(4):
        grad, _ = _local_grad(param, 0, microbatch)
        fp32_sum += grad.float()
        opt.accumulate_or_coalesce_sparse_grads(use_bounded_fp32_buffer=True)
    opt.materialize_accumulated_grads()
    assert not param.grad.is_sparse and torch.equal(param.grad, fp32_sum.to(torch.bfloat16))


# ---------------------------------------------------------------------------
# Per-rank dual-slot NVMe snapshots + dataloader cursor resume
# ---------------------------------------------------------------------------


def _cursor_after(rank: int, next_doc_idx: int) -> DataloaderCursor:
    seen = {hash((rank, doc_idx)) for doc_idx in range(next_doc_idx)}
    return DataloaderCursor(
        file_idx=next_doc_idx // DOCS_PER_FILE,
        byte_offset=(next_doc_idx % DOCS_PER_FILE) * DOC_BYTES,
        doc_idx=next_doc_idx,
        consumed_tokens=next_doc_idx * ROWS_PER_MICROBATCH,
        seen_doc_count=len(seen),
        seen_hashes_digest=compute_seen_hashes_digest(seen),
    )


def _topology(rank: int, world_size: int) -> ShardTopology:
    return ShardTopology(world_size=world_size, dp_rank=rank, dp_world_size=world_size, ep_rank=0, ep_size=1)


def _train_steps(param, opt, rank, dp_group, start_doc, stop_doc, ckpt=None, world_size=0) -> list[float]:
    losses = []
    for doc_idx in range(start_doc, stop_doc):
        opt.wait_for_weights()
        _, loss = _local_grad(param, rank, doc_idx)
        losses.append(loss)
        opt.step(dp_group=dp_group)
        param.grad = None
        if ckpt is not None:
            opt.synchronize()
            ckpt.save_checkpoint(
                step=doc_idx + 1,
                state_dict={"device": param.data.clone(), "sparse_opt": opt.state_dict()},
                trainer_state={"global_step": doc_idx + 1},
                dataloader_cursor=_cursor_after(rank, doc_idx + 1),
                topology=_topology(rank, world_size),
            )
    opt.synchronize()
    return losses


def _resume_worker(rank: int, world_size: int, init_file: str, root: str, phase: str):
    _init_dist(rank, world_size, init_file)
    try:
        dp_group = dist.new_group(list(range(world_size)))
        param = nn.Parameter(_initial_table(torch.bfloat16))
        opt = HostSparseAdamW([param], lr=LR, num_threads=1, sync_warmup_steps=1)
        ckpt_root = os.path.join(root, "nvme")
        if phase == "continuous":
            losses = _train_steps(param, opt, rank, dp_group, 0, STEPS)
        elif phase == "interrupted":
            ckpt = DualSlotNVMeCheckpointer(
                ckpt_root, shard_bytes=1 << 20, safety_margin_bytes=0, validate_fs=False, rank_id=rank
            )
            losses = _train_steps(param, opt, rank, dp_group, 0, 3, ckpt=ckpt, world_size=world_size)
            if rank == 1:  # crash while writing step 3: only rank 1's newest slot is torn
                torn = os.path.join(ckpt.slot_paths[ckpt.get_latest_slot_name()], "checkpoint.pt")
                with open(torn, "r+b") as f:
                    f.truncate(64)
        else:  # resume
            ckpt = DualSlotNVMeCheckpointer(
                ckpt_root, shard_bytes=1 << 20, safety_margin_bytes=0, validate_fs=False, rank_id=rank
            )
            common = find_common_consistent_step_across_ranks(ckpt)
            loaded = ckpt.load_resume_state(step=common, expected_topology=_topology(rank, world_size))
            param.data.copy_(loaded.state_dict["device"])
            opt.load_state_dict(loaded.state_dict["sparse_opt"])
            cursor = loaded.dataloader_cursor
            assert cursor == _cursor_after(rank, cursor.doc_idx)
            losses = _train_steps(param, opt, rank, dp_group, cursor.doc_idx, STEPS)
            torch.save({"common": common, "slot": loaded.slot_name}, os.path.join(root, f"resume_meta{rank}.pt"))
        torch.save(
            {"losses": losses, "master": opt.state[param]["master_weight"], "device": param.data},
            os.path.join(root, f"{phase}{rank}.pt"),
        )
    finally:
        dist.destroy_process_group()


def test_multi_rank_nvme_snapshot_resume_matches_continuous(tmp_path):
    world_size = 2
    for phase in ("continuous", "interrupted", "resume"):
        _spawn(_resume_worker, world_size, tmp_path, str(tmp_path), phase)

    rank_dirs = [str(tmp_path / "nvme" / rank_dir_name(rank)) for rank in range(world_size)]
    assert all(
        os.path.isdir(os.path.join(d, "slot_a")) and os.path.isdir(os.path.join(d, "slot_b")) for d in rank_dirs
    )
    # Rank 0 has steps {2, 3}; rank 1's step 3 is torn -> the cluster agrees on step 2.
    assert find_common_consistent_step(rank_dirs) == 2

    for rank in range(world_size):
        cont = torch.load(tmp_path / f"continuous{rank}.pt")
        resumed = torch.load(tmp_path / f"resume{rank}.pt")
        meta = torch.load(tmp_path / f"resume_meta{rank}.pt")
        assert meta["common"] == 2
        assert resumed["losses"] == cont["losses"][2:]
        assert torch.equal(resumed["master"], cont["master"])
        assert torch.equal(resumed["device"], cont["device"])
        assert torch.equal(resumed["device"], torch.load(tmp_path / "continuous0.pt")["device"])


def test_single_rank_layout_and_cursor_roundtrip(tmp_path):
    ckpt = DualSlotNVMeCheckpointer(str(tmp_path), shard_bytes=1024, safety_margin_bytes=0, validate_fs=False)
    assert set(ckpt.slot_paths) == {"slot_0", "slot_1"}
    cursor = _cursor_after(0, 4)
    ckpt.save_checkpoint(step=4, state_dict={"x": torch.ones(2)}, dataloader_cursor=cursor.to_dict())
    loaded = ckpt.load_resume_state()
    assert loaded.step == 4 and loaded.dataloader_cursor == cursor and loaded.topology is None
    assert find_common_consistent_step([str(tmp_path)]) == 4

    with pytest.raises(ValueError, match="missing required fields"):
        ckpt.save_checkpoint(step=5, state_dict={}, dataloader_cursor={"file_idx": 0})
    with pytest.raises(ValueError, match="Shared filesystem path"):
        DualSlotNVMeCheckpointer("/workspace/ckpt", shard_bytes=1, validate_fs=False, rank_id=3)
    with pytest.raises(RuntimeError, match="Insufficient NVMe space"):
        DualSlotNVMeCheckpointer(str(tmp_path), shard_bytes=1 << 50, validate_fs=False, rank_id=0, local_shard_count=8)


def test_tampered_trainer_state_invalidates_slot(tmp_path):
    ckpt = DualSlotNVMeCheckpointer(
        str(tmp_path), shard_bytes=1024, safety_margin_bytes=0, validate_fs=False, rank_id=5
    )
    ckpt.save_checkpoint(step=1, state_dict={"x": torch.zeros(1)}, trainer_state={"global_step": 1})
    slot_dir = ckpt.save_checkpoint(step=2, state_dict={"x": torch.ones(1)}, trainer_state={"global_step": 2})
    assert slot_dir.endswith(os.path.join(rank_dir_name(5), "slot_b"))
    with open(os.path.join(slot_dir, "trainer_state.json"), "a", encoding="utf-8") as f:
        f.write(" ")
    _, step, slot = ckpt.load_checkpoint()
    assert (step, slot) == (1, "slot_a")
    with pytest.raises(RuntimeError, match="No intact checkpoint for step 2"):
        ckpt.load_checkpoint(step=2)


# ---------------------------------------------------------------------------
# save_seq, (step, phase, save_seq) snapshots, stale slots, disk budget
# ---------------------------------------------------------------------------


def _rank_ckpt(root: Path, rank: int, **kwargs) -> DualSlotNVMeCheckpointer:
    fields = dict(shard_bytes=1024, safety_margin_bytes=0, validate_fs=False, rank_id=rank)
    fields.update(kwargs)
    return DualSlotNVMeCheckpointer(str(root), **fields)


def _save(ckpt: DualSlotNVMeCheckpointer, step: int, phase: str, value: float = 0.0) -> str:
    return ckpt.save_checkpoint(
        step=step, state_dict={"x": torch.full((4,), value)}, trainer_state={"phase": phase, "global_step": step}
    )


def _json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def test_save_seq_grows_with_every_save_and_is_recorded_with_the_phase(tmp_path):
    ckpt = _rank_ckpt(tmp_path, 0)
    seen = []
    for step, phase in ((2, "fill"), (4, "fill"), (4, "export_done"), (6, "opd")):
        slot_dir = _save(ckpt, step, phase)
        meta, latest = _json(Path(slot_dir) / META_FILE), _json(Path(ckpt.rank_dir) / LATEST_FILE)
        assert (meta["step"], meta["phase"]) == (step, phase)
        assert (latest["step"], latest["phase"], latest["save_seq"]) == (step, phase, meta["save_seq"])
        assert latest["latest_slot"] == meta["slot"] == os.path.basename(slot_dir)
        seen.append(meta["save_seq"])
    assert seen == [1, 2, 3, 4]
    assert set(intact_snapshots(ckpt.rank_dir)) == {SnapshotKey(4, "export_done", 3), SnapshotKey(6, "opd", 4)}

    # a new process on the same directory keeps counting from what the directory records
    assert _json(Path(_save(_rank_ckpt(tmp_path, 0), 8, "opd")) / META_FILE)["save_seq"] == 5


def test_ranks_agree_on_step_phase_and_save_seq_not_on_the_step_alone(tmp_path):
    """Rank 0 holds the last Fill step and the ``export_done`` snapshot of the same step; rank 1 died while
    writing the latter. Agreeing on "step 4" would restore ``export_done`` on rank 0 and ``fill`` on rank 1."""
    ckpts = [_rank_ckpt(tmp_path, rank) for rank in range(2)]
    for ckpt in ckpts:
        _save(ckpt, 2, "fill")
        _save(ckpt, 4, "fill", value=1.0)
    _save(ckpts[0], 4, "export_done", value=2.0)  # overwrites rank 0's step-2 slot
    torn_dir = _save(ckpts[1], 4, "export_done", value=2.0)
    os.remove(os.path.join(torn_dir, META_FILE))

    rank_dirs = [ckpt.rank_dir for ckpt in ckpts]
    common = find_common_consistent_snapshot(rank_dirs)
    assert common == SnapshotKey(step=4, phase="fill", save_seq=2)
    assert find_common_consistent_step(rank_dirs) == 4
    # the step alone names two different snapshots on rank 0
    assert {key.phase for key in intact_snapshots(rank_dirs[0]) if key.step == 4} == {"fill", "export_done"}

    for ckpt in ckpts:
        loaded = _rank_ckpt(tmp_path, ckpt.rank_id).load_resume_state(snapshot=common)
        assert loaded.trainer_state["phase"] == "fill" and torch.equal(loaded.state_dict["x"], torch.ones(4))
    with pytest.raises(RuntimeError, match="No intact checkpoint for snapshot"):
        ckpts[1].load_resume_state(snapshot=SnapshotKey(4, "export_done", 3))


def test_restoring_a_snapshot_repoints_latest_and_drops_what_is_newer(tmp_path):
    ckpts = [_rank_ckpt(tmp_path, rank) for rank in range(2)]
    for ckpt in ckpts:
        _save(ckpt, 2, "fill")
        _save(ckpt, 4, "fill")
    _save(ckpts[0], 6, "fill")  # rank 0 got one save further than rank 1 before the crash
    common = find_common_consistent_snapshot([ckpt.rank_dir for ckpt in ckpts])
    assert common == SnapshotKey(4, "fill", 2)

    for ckpt in ckpts:
        loaded = ckpt.load_resume_state(snapshot=common)
        latest = _json(Path(ckpt.rank_dir) / LATEST_FILE)
        assert (latest["latest_slot"], latest["step"], latest["save_seq"]) == (loaded.slot_name, 4, 2)
    # rank 0's step 6 is gone; rank 1 keeps its older step 2 as the fallback slot
    assert set(intact_snapshots(ckpts[0].rank_dir)) == {common}
    assert set(intact_snapshots(ckpts[1].rank_dir)) == {SnapshotKey(2, "fill", 1), common}

    # the run continues: both ranks number the next save alike and it never lands on the restored slot
    for ckpt in ckpts:
        slot_dir = _save(ckpt, 6, "fill")
        assert _json(Path(slot_dir) / META_FILE)["save_seq"] == 3
        assert set(intact_snapshots(ckpt.rank_dir)) == {common, SnapshotKey(6, "fill", 3)}
    assert find_common_consistent_snapshot([ckpt.rank_dir for ckpt in ckpts]) == SnapshotKey(6, "fill", 3)


def test_reset_slots_keeps_an_earlier_run_out_of_this_run(tmp_path):
    old_run = _rank_ckpt(tmp_path, 0)
    for step in (50, 100):
        _save(old_run, step, "opd")

    new_run = _rank_ckpt(tmp_path, 0)
    new_run.reset_slots()
    assert intact_snapshots(new_run.rank_dir) == {} and new_run.slot_usage_bytes() == 0
    assert not os.path.exists(new_run.latest_pointer_path)
    _save(new_run, 2, "fill")
    # without the reset the old run's step 100 (save_seq 2) would still be the newest snapshot here
    assert set(intact_snapshots(new_run.rank_dir)) == {SnapshotKey(2, "fill", 1)}
    assert new_run.load_resume_state().step == 2


def test_metas_written_before_save_seq_still_resume(tmp_path):
    ckpts = [_rank_ckpt(tmp_path, rank) for rank in range(2)]
    for ckpt in ckpts:
        for step in (2, 4):
            slot_dir = _save(ckpt, step, "fill")
            meta = _json(Path(slot_dir) / META_FILE)
            legacy = {key: value for key, value in meta.items() if key not in ("save_seq", "phase")}
            (Path(slot_dir) / META_FILE).write_text(json.dumps(legacy))
        latest = _json(Path(ckpt.rank_dir) / LATEST_FILE)
        (Path(ckpt.rank_dir) / LATEST_FILE).write_text(
            json.dumps({key: value for key, value in latest.items() if key not in ("save_seq", "phase")})
        )
    common = find_common_consistent_snapshot([ckpt.rank_dir for ckpt in ckpts])
    assert common == SnapshotKey(step=4, phase="", save_seq=0)
    assert ckpts[0].load_resume_state(snapshot=common).step == 4
    assert ckpts[1].load_resume_state(step=4).step == 4
    assert _json(Path(_save(ckpts[0], 6, "fill")) / META_FILE)["save_seq"] == 1


def test_disk_preflight_credits_this_ranks_own_slots(tmp_path, monkeypatch):
    shard = 1 << 20
    first = _rank_ckpt(tmp_path, 0, shard_bytes=shard)
    for step in (1, 2):
        first.save_checkpoint(step=step, state_dict={"x": torch.zeros(shard // 4)}, trainer_state={"phase": "fill"})
    held = first.slot_usage_bytes()
    assert held >= 2 * shard

    # a disk sized for exactly two slots, both now full: the free space alone is below what a new run asks for
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(
        nvme_dual_slot_ckpt.shutil, "disk_usage", lambda path: usage._replace(free=2 * shard + 4096 - held)
    )
    relaunched = _rank_ckpt(tmp_path, 0, shard_bytes=shard, safety_margin_bytes=4096)
    assert relaunched.slot_usage_bytes() == held
    with pytest.raises(RuntimeError, match="Insufficient NVMe space"):
        _rank_ckpt(tmp_path, 1, shard_bytes=shard, safety_margin_bytes=4096)  # another rank has no such credit


def test_a_save_never_holds_three_shards(tmp_path, monkeypatch):
    """The old data of the target slot is gone before the new ``checkpoint.pt.tmp`` is written."""
    ckpt = _rank_ckpt(tmp_path, 0)
    data_files_while_writing = []
    write_state_dict = ckpt._write_state_dict

    def recording(target_dir, state_dict):
        present = [
            os.path.join(name, entry)
            for name, slot_dir in ckpt.slot_paths.items()
            for entry in sorted(os.listdir(slot_dir))
        ]
        data_files_while_writing.append(present)
        assert not os.path.exists(os.path.join(target_dir, DATA_FILE))
        assert not os.path.exists(os.path.join(target_dir, META_FILE))
        return write_state_dict(target_dir, state_dict)

    monkeypatch.setattr(ckpt, "_write_state_dict", recording)
    for step in range(1, 5):
        _save(ckpt, step, "fill")
    # from the third save on: exactly one complete shard (the other slot) on disk while the new one is written
    for present in data_files_while_writing[2:]:
        assert [entry for entry in present if entry.endswith(DATA_FILE)] in (
            ["slot_a/checkpoint.pt"],
            ["slot_b/checkpoint.pt"],
        )
    assert set(intact_snapshots(ckpt.rank_dir)) == {SnapshotKey(3, "fill", 3), SnapshotKey(4, "fill", 4)}


def test_checkpoints_load_with_weights_only_and_older_numpy_ones_still_load(tmp_path, caplog):
    ckpt = _rank_ckpt(tmp_path, 0)
    slot_dir = ckpt.save_checkpoint(step=1, state_dict={"rows": (3, torch.ones(3, 3))}, trainer_state={})
    assert torch.equal(torch.load(os.path.join(slot_dir, DATA_FILE), weights_only=True)["rows"][1], torch.ones(3, 3))

    # what a checkpoint held before the OPD reservoirs were saved as tensors
    slot_dir = ckpt.save_checkpoint(step=2, state_dict={"rows": (3, np.ones((3, 3), dtype=np.float32))})
    with pytest.raises(Exception, match="(?i)weights_only|unsupported global|numpy"):
        torch.load(os.path.join(slot_dir, DATA_FILE), weights_only=True)
    with caplog.at_level("WARNING", logger=nvme_dual_slot_ckpt.logger.name):
        state_dict, step, _ = ckpt.load_checkpoint(step=2)
    assert step == 2 and isinstance(state_dict["rows"][1], np.ndarray)
    assert "weights_only=True" in caplog.text


# ---------------------------------------------------------------------------
# HostSparseAdamW: resume stays on the host, thread budget, AVX-512 detection
# ---------------------------------------------------------------------------


def _trained_optimizer(dtype: torch.dtype = torch.bfloat16) -> tuple[nn.Parameter, HostSparseAdamW]:
    param = nn.Parameter(_initial_table(dtype))
    opt = HostSparseAdamW([param], lr=LR, num_threads=1, sync_warmup_steps=10**6)
    for step in range(3):
        _local_grad(param, 0, step)
        opt.step()
        param.grad = None
    opt.synchronize()
    return param, opt


def test_load_state_dict_keeps_host_state_away_from_the_base_class(monkeypatch):
    """``Optimizer.load_state_dict`` moves every state tensor to the parameter's device and dtype: handed the
    host states it would put the whole FP32 table on the GPU and turn ``step_s`` into BF16."""
    _, source = _trained_optimizer()
    saved = source.state_dict()
    assert int(saved["state"][0]["step_s"].max()) >= 1  # per-slot integer step counts

    param = nn.Parameter(_initial_table(torch.bfloat16))
    opt = HostSparseAdamW([param], lr=LR * 7, num_threads=1)
    host = opt.state[param]
    buffers = {key: (tensor, tensor.data_ptr()) for key, tensor in host.items()}
    handed_to_base = []
    base_load = torch.optim.Optimizer.load_state_dict

    def spying(self, state_dict):
        handed_to_base.append(state_dict)
        return base_load(self, state_dict)

    monkeypatch.setattr(torch.optim.Optimizer, "load_state_dict", spying)
    opt.load_state_dict(saved)

    assert [set(handed) for handed in handed_to_base] == [{"param_groups", "state"}]
    assert handed_to_base[0]["state"] == {}
    assert opt.state[param] is host and opt.param_groups[0]["lr"] == LR and opt.step_count == source.step_count
    for key, (tensor, pointer) in buffers.items():
        assert host[key] is tensor and tensor.data_ptr() == pointer, f"{key} was reallocated"
        assert host[key].device.type == "cpu"
        assert torch.equal(host[key], saved["state"][0][key].reshape(host[key].shape))
    assert host["step_s"].dtype == torch.int32 and host["master_weight"].dtype == torch.float32
    assert host["exp_avg"].dtype == host["exp_avg_sq"].dtype == torch.float32


def test_resumed_optimizer_continues_bit_identically():
    param_a, continuous = _trained_optimizer()
    saved = continuous.state_dict()
    param_b = nn.Parameter(param_a.detach().clone())
    resumed = HostSparseAdamW([param_b], lr=LR, num_threads=1, sync_warmup_steps=10**6)
    resumed.load_state_dict(saved)
    for param, opt in ((param_a, continuous), (param_b, resumed)):
        for step in range(3, 6):
            _local_grad(param, 0, step)
            opt.step()
            param.grad = None
        opt.synchronize()
    for key in ("master_weight", "exp_avg", "exp_avg_sq", "step_s"):
        assert torch.equal(continuous.state[param_a][key], resumed.state[param_b][key]), key
    assert torch.equal(param_a, param_b)


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (lambda state: state.update(exp_avg=state["exp_avg"][:-1]), "saved exp_avg has shape"),
        (lambda state: state.pop("exp_avg_sq"), "has no 'exp_avg_sq'"),
        (lambda state: state.update(step_s=state["step_s"].to(torch.bfloat16)), "step_s must be an integer tensor"),
    ],
)
def test_load_state_dict_rejects_a_foreign_state_before_touching_anything(corrupt, message):
    _, source = _trained_optimizer()
    saved = source.state_dict()
    saved["state"] = {0: dict(saved["state"][0])}
    corrupt(saved["state"][0])

    param = nn.Parameter(_initial_table(torch.bfloat16))
    opt = HostSparseAdamW([param], lr=LR * 7, num_threads=1)
    before = {key: tensor.clone() for key, tensor in opt.state[param].items()}
    with pytest.raises(ValueError, match=message):
        opt.load_state_dict(saved)
    assert opt.param_groups[0]["lr"] == LR * 7
    assert all(torch.equal(opt.state[param][key], tensor) for key, tensor in before.items())


@pytest.mark.parametrize(
    "affinity_cpus, local_world_size, expected",
    [
        (128, "8", 16),  # a node's CPUs are shared by its 8 ranks
        (128, None, 64),  # capped
        (4, "8", 1),  # never below one
        (48, "not-a-number", 48),
    ],
)
def test_default_num_threads_shares_the_affinity_among_the_nodes_ranks(
    monkeypatch, affinity_cpus, local_world_size, expected
):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(affinity_cpus)), raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 512)  # the machine's count is not this process's share
    if local_world_size is None:
        monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    else:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", local_world_size)
    assert host_sparse_adamw.default_num_threads() == expected
    assert HostSparseAdamW([nn.Parameter(_initial_table(torch.float32))]).num_threads == expected
    assert HostSparseAdamW([nn.Parameter(_initial_table(torch.float32))], num_threads=3).num_threads == 3
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    assert host_sparse_adamw.default_num_threads(affinity_mask=range(12)) == 6


class _RecordingKernel:
    """The compiled kernel, recording how many threads every update call uses: the thread count of an inline
    call, the number of pool tasks of a call that goes to the persistent workers."""

    def __init__(self, lib) -> None:
        self._lib = lib
        self.update_threads: list[int] = []

    def __getattr__(self, name):
        return getattr(self._lib, name)

    def sparse_adamw_update(self, *args):
        self.update_threads.append(args[-1])
        return self._lib.sparse_adamw_update(*args)

    def sparse_adamw_update_tasks(self, *args):
        self.update_threads.append(args[-1])
        return self._lib.sparse_adamw_update_tasks(*args)


def test_a_step_with_few_active_rows_runs_on_one_thread():
    num_slots = 4 * host_sparse_adamw.SINGLE_THREAD_ACTIVE_ROWS
    outs = []
    for num_threads in (1, 8):
        param = nn.Parameter(torch.zeros(num_slots, SLOT_DIM))
        opt = HostSparseAdamW([param], lr=LR, num_threads=num_threads, sync_warmup_steps=10**6)
        opt._c_lib = kernel = _RecordingKernel(opt._c_lib)
        generator = torch.Generator().manual_seed(5)
        for active in (
            1,
            host_sparse_adamw.SINGLE_THREAD_ACTIVE_ROWS - 1,
            host_sparse_adamw.SINGLE_THREAD_ACTIVE_ROWS,
            num_slots,
        ):
            opt.step(
                active_slot_ids=list(range(active)), active_grads=torch.randn(active, SLOT_DIM, generator=generator)
            )
        opt.synchronize()
        few_rows, many_rows, all_rows = kernel.update_threads[:2], kernel.update_threads[2], kernel.update_threads[3]
        assert few_rows == [1, 1]
        # sorted rows go to the workers of the NUMA node that holds them: all workers only for the whole table
        assert 1 <= many_rows <= num_threads
        assert all_rows == num_threads
        outs.append(opt.state[param]["master_weight"].clone())
    assert torch.equal(outs[0], outs[1])  # the thread count never changes the result


def test_avx512_is_compiled_only_for_a_cpu_that_has_it(tmp_path, monkeypatch):
    with_avx = host_sparse_adamw._compile_commands("c++", "k.cpp", "k.so", avx512_supported=True)
    without = host_sparse_adamw._compile_commands("c++", "k.cpp", "k.so", avx512_supported=False)
    assert "-mavx512f" in with_avx[0] and "-mavx512f" not in with_avx[-1]  # the portable build stays the fallback
    assert len(without) == 1 and not any(flag.startswith("-mavx512") for flag in without[0])

    source = Path(__file__).resolve().parents[3] / "csrc" / "sparse_adamw_avx512.cpp"
    keys = {host_sparse_adamw._kernel_cache_key(str(source), "c++", supported) for supported in (True, False)}
    assert len(keys) == 2  # hosts with and without AVX-512 never share a cached library

    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "processor\t: 0\nflags\t\t: fpu sse2 avx2 avx512f avx512dq avx512bw\n\nprocessor\t: 1\nflags\t\t: fpu\n"
    )
    assert {"avx512f", "avx512dq", "avx512bw"} <= host_sparse_adamw._linux_cpu_flags(str(cpuinfo))
    assert host_sparse_adamw._linux_cpu_flags(str(tmp_path / "missing")) == set()

    monkeypatch.setattr(host_sparse_adamw.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(host_sparse_adamw.sys, "platform", "linux")
    monkeypatch.setattr(host_sparse_adamw, "_linux_cpu_flags", lambda: {"fpu", "avx2", "avx512f"})  # e.g. no BW/DQ
    assert host_sparse_adamw.cpu_supports_avx512() is False
    monkeypatch.setattr(host_sparse_adamw, "_linux_cpu_flags", lambda: {"avx512f", "avx512dq", "avx512bw", "avx2"})
    assert host_sparse_adamw.cpu_supports_avx512() is True
    monkeypatch.setattr(host_sparse_adamw.sys, "platform", "darwin")
    monkeypatch.setattr(host_sparse_adamw, "_macos_cpu_has", lambda feature: feature != "avx512bw")
    assert host_sparse_adamw.cpu_supports_avx512() is False
    monkeypatch.setattr(host_sparse_adamw.platform, "machine", lambda: "arm64")
    assert host_sparse_adamw.cpu_supports_avx512() is False


def test_an_x86_host_without_avx512_gets_the_portable_build(tmp_path, monkeypatch):
    """The compiler accepts ``-mavx512f`` anywhere; the library it builds dies with SIGILL on such a CPU."""
    commands = []
    monkeypatch.setattr(host_sparse_adamw, "cpu_supports_avx512", lambda: False)
    monkeypatch.setattr(host_sparse_adamw.platform, "machine", lambda: "x86_64")

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        Path(cmd[-1]).write_bytes(b"portable")

    monkeypatch.setattr(host_sparse_adamw.subprocess, "run", fake_run)
    portable = build_sparse_adamw_library(cache_dir=str(tmp_path))
    assert len(commands) == 1 and not any(flag.startswith("-mavx512") for flag in commands[0])

    monkeypatch.setattr(host_sparse_adamw, "cpu_supports_avx512", lambda: True)
    with_avx512 = build_sparse_adamw_library(cache_dir=str(tmp_path))
    assert with_avx512 != portable and "-mavx512f" in commands[1]


# ---------------------------------------------------------------------------
# Atomic kernel JIT under concurrent builders
# ---------------------------------------------------------------------------


def _build_worker(index: int, cache_dir: str, start_at: float, out_dir: str) -> None:
    while time.time() < start_at:
        time.sleep(0.001)
    lib_path = build_sparse_adamw_library(cache_dir=cache_dir)
    lib = ctypes.CDLL(lib_path)
    lib.is_avx512_compiled.restype = ctypes.c_int
    Path(out_dir, f"builder{index}.txt").write_text(f"{lib_path}\n{lib.is_avx512_compiled()}")


def test_concurrent_kernel_jit_is_atomic(tmp_path):
    cache_dir = tmp_path / "kernels"
    num_builders = 4
    mp.spawn(_build_worker, args=(str(cache_dir), time.time() + 2.0, str(tmp_path)), nprocs=num_builders, join=True)
    paths = {Path(tmp_path, f"builder{i}.txt").read_text().splitlines()[0] for i in range(num_builders)}
    assert len(paths) == 1
    (lib_path,) = paths
    libs = [p for p in cache_dir.iterdir() if not p.name.endswith(".lock")]
    assert [p.name for p in libs] == [Path(lib_path).name], "temp files leaked or duplicate builds published"

    # Content-addressed: a changed source gets a new library, the old one stays loadable.
    src = tmp_path / "sparse_adamw_avx512.cpp"
    repo_src = Path(__file__).resolve().parents[3] / "csrc" / "sparse_adamw_avx512.cpp"
    src.write_text(repo_src.read_text())
    first = build_sparse_adamw_library(cpp_src=str(src), cache_dir=str(cache_dir))
    assert first == lib_path
    src.write_text(repo_src.read_text() + "\n// revision 2\n")
    second = build_sparse_adamw_library(cpp_src=str(src), cache_dir=str(cache_dir))
    assert second != first
    for path in (first, second):
        assert ctypes.CDLL(path).is_avx512_compiled() in (0, 1)
