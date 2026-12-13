# tests/fast/prm_v6/test_host_sparse_adamw_dp_sync.py
"""Multi-process (gloo) tests for cross-DP sparse gradient sync, ordered async write-back,
per-rank dual-slot NVMe snapshots with dataloader cursors, and atomic kernel JIT."""

import ctypes
import os
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from miles_plugins.optim import host_sparse_adamw
from miles_plugins.optim.host_sparse_adamw import HostSparseAdamW, build_sparse_adamw_library
from miles_plugins.optim.nvme_dual_slot_ckpt import (
    DataloaderCursor,
    DualSlotNVMeCheckpointer,
    ShardTopology,
    compute_seen_hashes_digest,
    find_common_consistent_step,
    find_common_consistent_step_across_ranks,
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
