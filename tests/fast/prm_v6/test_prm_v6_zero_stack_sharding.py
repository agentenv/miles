import multiprocessing
import queue as queue_lib
import socket
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from miles_plugins.models.kimi_k3.prm_v6.peer_swiglu import (
    CausalMeanCenterer,
    PeerSwiGLUMemoryTable,
    PRMV6Layer,
    RankShardLayout,
)
from miles_plugins.models.kimi_k3.prm_v6.sharding import (
    IntraNodeBankSharder,
    TwoLevelShardingLayout,
    build_rank_memory_table,
)

ATOL = 1e-5
WAVE_BANKS = 64
# (num_nodes, ep_size, dp_size): 24 nodes / 192 GPUs, 8 nodes / 64 GPUs, 1 node / 8 GPUs, 2- and 4-node scale-downs.
TOPOLOGIES = [(24, 32, 6), (8, 32, 2), (1, 4, 2), (1, 8, 1), (2, 8, 2), (2, 16, 1), (4, 32, 1), (4, 16, 2)]


def _stacked_reference(
    table: PeerSwiGLUMemoryTable,
    x: torch.Tensor,
    bank_ids: torch.Tensor,
    local_slot_ids: torch.Tensor,
    slot_weights: torch.Tensor,
) -> torch.Tensor:
    """The original full-table-stack implementation, kept as the math reference."""
    k = bank_ids.shape[-1]
    flat_x = x.reshape(-1, table.hidden_size)
    stacked_u = torch.stack([bank.u for bank in table.banks], dim=0)
    stacked_v = torch.stack([bank.v for bank in table.banks], dim=0)
    u_gathered = stacked_u[bank_ids.reshape(-1, k), local_slot_ids.reshape(-1, k)]
    v_gathered = stacked_v[bank_ids.reshape(-1, k), local_slot_ids.reshape(-1, k)]
    activation = F.silu((flat_x.unsqueeze(1) * u_gathered).sum(dim=-1))
    raw = ((slot_weights.reshape(-1, k) * activation).unsqueeze(-1) * v_gathered).sum(dim=1)
    return raw.reshape(*x.shape[:-1], table.hidden_size)


def _make_table(total_banks: int, slots_per_bank: int, hidden_size: int, **kwargs) -> PeerSwiGLUMemoryTable:
    table = PeerSwiGLUMemoryTable(total_banks, slots_per_bank, hidden_size, **kwargs)
    for bank in table.banks:
        bank.v.data.normal_(0.0, 1.0)
    return table


def _make_inputs(
    shape: tuple[int, ...], k: int, total_banks: int, slots_per_bank: int, hidden_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.randn(*shape, hidden_size, requires_grad=True)
    bank_ids = torch.randint(0, total_banks, (*shape, k))
    local_slot_ids = torch.randint(0, slots_per_bank, (*shape, k))
    slot_weights = F.softmax(torch.randn(*shape, k), dim=-1).requires_grad_(True)
    return x, bank_ids, local_slot_ids, slot_weights


def _backward_and_collect(
    out: torch.Tensor, probe: torch.Tensor, leaves: list[torch.Tensor]
) -> list[torch.Tensor | None]:
    for leaf in leaves:
        leaf.grad = None
    (out * probe).sum().backward()
    return [None if leaf.grad is None else leaf.grad.clone() for leaf in leaves]


def _dense(grad: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
    if grad is None:
        return torch.zeros_like(like)
    return grad.to_dense() if grad.is_sparse else grad


class TestZeroStackEquivalence:
    @pytest.mark.parametrize("sparse_grad", [False, True])
    def test_forward_backward_match_stacked_reference(self, sparse_grad: bool) -> None:
        torch.manual_seed(0)
        total_banks, slots, hidden, k = 16, 48, 32, 24
        table = _make_table(total_banks, slots, hidden, sparse_grad=sparse_grad)
        x, bank_ids, slot_ids, weights = _make_inputs((3, 5), k, total_banks, slots, hidden)
        # Repeat one (bank, slot) inside a token so duplicate hits accumulate.
        bank_ids[..., 1] = bank_ids[..., 0]
        slot_ids[..., 1] = slot_ids[..., 0]
        probe = torch.randn(3, 5, hidden)
        bank_params = list(table.iter_sparse_bank_params())
        leaves = [x, weights, *bank_params]

        ref_out = _stacked_reference(table, x, bank_ids, slot_ids, weights)
        ref_grads = _backward_and_collect(ref_out, probe, leaves)
        new_out = table(x, bank_ids, slot_ids, weights)
        new_grads = _backward_and_collect(new_out, probe, leaves)

        assert new_out.shape == ref_out.shape
        assert torch.allclose(new_out, ref_out, atol=ATOL)
        for leaf, ref_grad, new_grad in zip(leaves, ref_grads, new_grads, strict=True):
            assert torch.allclose(_dense(new_grad, leaf), _dense(ref_grad, leaf), atol=ATOL)
        assert max(g.abs().max().item() for g in ref_grads) > 0.0

    def test_gradient_reaches_only_hit_banks_and_rows(self) -> None:
        torch.manual_seed(1)
        total_banks, slots, hidden, k = 8, 32, 16, 6
        table = _make_table(total_banks, slots, hidden)
        x, _, slot_ids, weights = _make_inputs((7,), k, total_banks, slots, hidden)
        bank_ids = torch.randint(0, 2, (7, k)) * 5  # only banks 0 and 5 are hit

        table(x, bank_ids, slot_ids, weights).sum().backward()

        for bank_id, bank in enumerate(table.banks):
            if bank_id not in (0, 5):
                assert bank.u.grad is None and bank.v.grad is None
                continue
            hit_rows = torch.zeros(slots, dtype=torch.bool)
            hit_rows[slot_ids[bank_ids == bank_id]] = True
            assert (bank.v.grad[~hit_rows] == 0.0).all() and (bank.u.grad[~hit_rows] == 0.0).all()
            assert bank.v.grad[hit_rows].abs().sum() > 0.0

    def test_sparse_grad_is_proportional_to_hits(self) -> None:
        torch.manual_seed(2)
        table = _make_table(4, 64, 16, sparse_grad=True)
        x, bank_ids, slot_ids, weights = _make_inputs((5,), 8, 4, 64, 16)

        table(x, bank_ids, slot_ids, weights).sum().backward()

        for bank_id, bank in enumerate(table.banks):
            num_hits = int((bank_ids == bank_id).sum())
            if num_hits == 0:
                assert bank.v.grad is None
            else:
                assert bank.v.grad.is_sparse and bank.v.grad._nnz() == num_hits

    def test_iter_sparse_bank_params_and_state_dict_layout(self) -> None:
        table = PeerSwiGLUMemoryTable(4, 8, 4)
        assert sorted(table.state_dict()) == sorted(f"banks.{b}.{name}" for b in range(4) for name in ("u", "v"))
        params = list(table.iter_sparse_bank_params())
        assert len(params) == 8 and params[0] is table.banks[0].u and params[1] is table.banks[0].v

        shard = PeerSwiGLUMemoryTable(
            4, 8, 4, sharding_layout=RankShardLayout((3, 1), local_world_size=4, local_rank=2)
        )
        wave = list(shard.iter_sparse_bank_params(bank_ids=[0, 1]))
        assert len(wave) == 2 and wave[0] is shard.local_bank(1).u and wave[1] is shard.local_bank(1).v
        assert shard.local_bank(3).u.shape == (2, 4)
        with pytest.raises(KeyError):
            shard.local_bank(0)


class TestNoFullTableStack:
    @pytest.mark.parametrize("sharded", [False, True])
    def test_torch_stack_never_touches_bank_weights(self, monkeypatch: pytest.MonkeyPatch, sharded: bool) -> None:
        torch.manual_seed(3)
        total_banks, slots, hidden, k = 64, 16, 8, 16
        layout = RankShardLayout(tuple(range(0, 64, 2)), local_world_size=4, local_rank=1) if sharded else None
        table = _make_table(total_banks, slots, hidden, sharding_layout=layout)
        x, bank_ids, slot_ids, weights = _make_inputs((6,), k, total_banks, slots, hidden)
        bank_param_ids = {id(param) for param in table.iter_sparse_bank_params()}
        bank_shape = tuple(table.banks[0].u.shape)
        real_stack = torch.stack

        def guarded_stack(tensors, *args, **kwargs):
            for tensor in tensors:
                assert id(tensor) not in bank_param_ids, "torch.stack called on bank weights"
                assert tuple(tensor.shape) != bank_shape, "torch.stack called on a bank-sized tensor"
            return real_stack(tensors, *args, **kwargs)

        monkeypatch.setattr(torch, "stack", guarded_stack)
        out = table(x, bank_ids, slot_ids, weights)
        out.sum().backward()

        assert x.grad is not None and x.grad.abs().sum() > 0.0
        with pytest.raises(AssertionError, match="bank weights"):
            _stacked_reference(table, x, bank_ids, slot_ids, weights)


class TestTwoLevelShardingLayout:
    @pytest.mark.parametrize(("num_nodes", "ep_size", "dp_size"), TOPOLOGIES)
    def test_every_ep_group_holds_all_64_banks_once(self, num_nodes: int, ep_size: int, dp_size: int) -> None:
        slots_per_bank = 40
        layout = TwoLevelShardingLayout(num_nodes=num_nodes, ep_size=ep_size, dp_size=dp_size)
        assert layout.world_size == num_nodes * 8
        assert layout.stripe_width == min(ep_size, 8)
        assert layout.banks_per_node * layout.nodes_per_ep_group == WAVE_BANKS

        for dp_rank in range(dp_size):
            ranks = layout.ep_group_ranks(dp_rank)
            assert len(ranks) == ep_size
            held: dict[tuple[int, int], int] = {}
            for rank in ranks:
                shard = layout.rank_shard(rank)
                assert len(shard.local_bank_ids) == layout.banks_per_node
                assert rank in layout.stripe_group_ranks(rank)
                for bank_id in shard.local_bank_ids:
                    for slot_id in range(shard.local_rank, slots_per_bank, shard.local_world_size):
                        assert (bank_id, slot_id) not in held
                        held[(bank_id, slot_id)] = rank
            assert len(held) == WAVE_BANKS * slots_per_bank
            assert all(layout.owner_rank(dp_rank, b, s) == rank for (b, s), rank in list(held.items())[::97])

    def test_production_24_node_placement(self) -> None:
        layout = TwoLevelShardingLayout(num_nodes=24, ep_size=32, dp_size=6)
        assert (layout.world_size, layout.nodes_per_ep_group, layout.banks_per_node, layout.stripe_width) == (
            192,
            4,
            16,
            8,
        )
        coords = layout.coords(32 * 5 + 8 * 3 + 6)
        assert (coords.dp_rank, coords.node_in_group, coords.stripe_rank) == (5, 3, 6)
        assert layout.stripe_group_ranks(32 * 5 + 8 * 3 + 6) == tuple(range(184, 192))
        # The same node position holds the same banks in every DP replica.
        assert layout.rank_shard(9) == layout.rank_shard(9 + 32 * 4)

    def test_rejects_inconsistent_topology(self) -> None:
        with pytest.raises(ValueError):
            TwoLevelShardingLayout(num_nodes=24, ep_size=32, dp_size=2)
        with pytest.raises(ValueError):
            TwoLevelShardingLayout(num_nodes=3, ep_size=12, dp_size=2)

    @pytest.mark.parametrize(("num_nodes", "ep_size", "dp_size"), [(24, 32, 6), (8, 32, 2), (1, 4, 2)])
    def test_single_hot_bank_is_balanced_across_gpus(self, num_nodes: int, ep_size: int, dp_size: int) -> None:
        torch.manual_seed(4)
        slots_per_bank, hidden, k, tokens = 194, 8, 64, 10
        layout = TwoLevelShardingLayout(num_nodes=num_nodes, ep_size=ep_size, dp_size=dp_size)
        hot_bank = 37
        x = torch.randn(tokens, hidden)
        bank_ids = torch.full((tokens, k), hot_bank)
        # Each token hits a window of K consecutive slots of the hot bank.
        slot_ids = torch.randint(0, slots_per_bank - k, (tokens, 1)) + torch.arange(k)
        weights = F.softmax(torch.randn(tokens, k), dim=-1)

        hot_node_ranks = layout.stripe_group_ranks(layout.owner_rank(0, hot_bank, 0))
        hits_per_gpu = []
        for rank in hot_node_ranks:
            shard = build_rank_memory_table(layout, rank, WAVE_BANKS, slots_per_bank, hidden)
            hit_entry, _, _ = shard._select_local_hits(bank_ids.reshape(-1), slot_ids.reshape(-1))
            hits_per_gpu.append(hit_entry.numel())
            shard(x, bank_ids, slot_ids, weights)

        expected = tokens * k / layout.stripe_width
        assert sum(hits_per_gpu) == tokens * k
        assert all(abs(hits - expected) <= tokens for hits in hits_per_gpu), hits_per_gpu
        if num_nodes == 1:
            # 1 node, EP=4, DP=2: the second DP replica's 4 GPUs carry the same load for the same tokens.
            other = [layout.rank_shard(rank) for rank in layout.ep_group_ranks(1)]
            assert other == [layout.rank_shard(rank) for rank in layout.ep_group_ranks(0)]
            assert len(hits_per_gpu) * dp_size == 8

    @pytest.mark.parametrize(("num_nodes", "ep_size", "dp_size"), [(1, 4, 2), (4, 32, 1)])
    def test_sharded_partial_sums_match_unsharded(self, num_nodes: int, ep_size: int, dp_size: int) -> None:
        torch.manual_seed(5)
        slots, hidden, k = 24, 8, 16
        layout = TwoLevelShardingLayout(num_nodes=num_nodes, ep_size=ep_size, dp_size=dp_size)
        full = _make_table(WAVE_BANKS, slots, hidden)
        x, bank_ids, slot_ids, weights = _make_inputs((9,), k, WAVE_BANKS, slots, hidden)
        probe = torch.randn(9, hidden)
        shards = [build_rank_memory_table(layout, r, WAVE_BANKS, slots, hidden) for r in layout.ep_group_ranks(0)]
        for shard in shards:
            shard.load_local_shard_from(full)

        ref_out = _stacked_reference(full, x, bank_ids, slot_ids, weights)
        full_params = list(full.iter_sparse_bank_params())
        ref_x_grad, ref_w_grad, *ref_param_grads = _backward_and_collect(ref_out, probe, [x, weights, *full_params])
        out = sum(shard.forward_local(x, bank_ids, slot_ids, weights) for shard in shards)
        shard_params = [param for shard in shards for param in shard.iter_sparse_bank_params()]
        x_grad, w_grad, *_ = _backward_and_collect(out, probe, [x, weights, *shard_params])

        assert torch.allclose(out, ref_out, atol=ATOL)
        assert torch.allclose(x_grad, ref_x_grad, atol=ATOL)
        assert torch.allclose(w_grad, ref_w_grad, atol=ATOL)
        ref_u_grads = {bank_id: _dense(ref_param_grads[2 * bank_id], full.banks[bank_id].u) for bank_id in range(64)}
        for shard in shards:
            for bank_id in shard.local_bank_ids:
                local_grad = _dense(shard.local_bank(bank_id).u.grad, shard.local_bank(bank_id).u)
                stripe = ref_u_grads[bank_id][shard.local_rank :: shard.local_world_size]
                assert torch.allclose(local_grad, stripe, atol=ATOL)

    def test_reduce_group_all_reduces_output_and_input_grads(self, monkeypatch: pytest.MonkeyPatch) -> None:
        torch.manual_seed(6)
        slots, hidden, k = 16, 8, 8
        group = object()
        table = _make_table(4, slots, hidden, reduce_group=group)
        x, bank_ids, slot_ids, weights = _make_inputs((5,), k, 4, slots, hidden)
        reduced_shapes = []

        def fake_all_reduce(tensor: torch.Tensor, group: object) -> None:
            assert group is table.reduce_group
            reduced_shapes.append(tuple(tensor.shape))
            tensor.mul_(2.0)  # a 2-rank group whose peer computed the same partial sum

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
        out = table(x, bank_ids, slot_ids, weights)
        local = table.forward_local(x, bank_ids, slot_ids, weights)
        assert torch.allclose(out, 2.0 * local, atol=ATOL)
        assert reduced_shapes == [(5, hidden)]

        (local_x_grad,) = torch.autograd.grad(local.sum(), x)
        out.sum().backward()
        assert sorted(reduced_shapes) == sorted([(5, hidden), (5, hidden), (5, k)])
        assert torch.allclose(x.grad, 2.0 * local_x_grad, atol=ATOL)


DIST_BANKS, DIST_SLOTS, DIST_HIDDEN, DIST_K = 8, 12, 6, 8
# name -> (num_nodes, gpus_per_node). Ranks of one node feed the same tokens; nodes feed different ones.
DIST_SCENARIOS = {
    # 1 node x 2 GPUs: only even slots are hit, so rank 1 (odd stripe) hits nothing.
    "stripe_rank_without_hits": (1, 2),
    # 2 nodes x 1 GPU: every token hits node 0's banks, so node 1 computes nothing locally.
    "node_without_hits": (2, 1),
    # 2 nodes x 2 GPUs: node 0 hits anything; node 1 hits only even slots of node 0's banks.
    "two_level": (2, 2),
}


def _dist_layout(scenario: str) -> TwoLevelShardingLayout:
    num_nodes, gpus_per_node = DIST_SCENARIOS[scenario]
    return TwoLevelShardingLayout(
        num_nodes=num_nodes,
        ep_size=num_nodes * gpus_per_node,
        dp_size=1,
        gpus_per_node=gpus_per_node,
        wave_bank_ids=tuple(range(DIST_BANKS)),
    )


def _dist_node_inputs(scenario: str, layout: TwoLevelShardingLayout, node: int) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(100 + node)
    tokens = 5 + 3 * node
    x = torch.randn(tokens, DIST_HIDDEN, generator=gen).requires_grad_(True)
    bank_ids = torch.randint(0, DIST_BANKS, (tokens, DIST_K), generator=gen)
    slot_ids = torch.randint(0, DIST_SLOTS, (tokens, DIST_K), generator=gen)
    weights = F.softmax(torch.randn(tokens, DIST_K, generator=gen), dim=-1).requires_grad_(True)
    probe = torch.randn(tokens, DIST_HIDDEN, generator=gen)
    node0_banks = torch.tensor(layout.node_banks[0])
    if scenario == "stripe_rank_without_hits" or (scenario == "two_level" and node == 1):
        slot_ids = slot_ids - slot_ids % 2
    if scenario == "node_without_hits" or (scenario == "two_level" and node == 1):
        bank_ids = node0_banks[bank_ids % len(node0_banks)]
    return x, bank_ids, slot_ids, weights, probe


def _dist_full_table() -> PeerSwiGLUMemoryTable:
    torch.manual_seed(11)
    return _make_table(DIST_BANKS, DIST_SLOTS, DIST_HIDDEN)


def _run_dist_scenario(rank: int, scenario: str) -> dict[str, float]:
    layout = _dist_layout(scenario)
    # Every process creates every group, in the same order.
    stripe_groups = {
        ranks: dist.new_group(list(ranks))
        for ranks in sorted({layout.stripe_group_ranks(r) for r in range(layout.world_size)})
    }
    bank_groups = {
        ranks: dist.new_group(list(ranks))
        for ranks in sorted({layout.bank_ep_group_ranks(r) for r in range(layout.world_size)})
    }
    full = _dist_full_table()
    shard = build_rank_memory_table(
        layout,
        rank,
        DIST_BANKS,
        DIST_SLOTS,
        DIST_HIDDEN,
        reduce_group=stripe_groups[layout.stripe_group_ranks(rank)] if layout.stripe_width > 1 else None,
        bank_ep_group=bank_groups[layout.bank_ep_group_ranks(rank)] if layout.nodes_per_ep_group > 1 else None,
    )
    shard.load_local_shard_from(full)

    # Reference: the unsharded table sees the tokens of every node.
    node_inputs = [_dist_node_inputs(scenario, layout, node) for node in range(layout.nodes_per_ep_group)]
    ref_outs = [full(x, bank_ids, slot_ids, weights) for x, bank_ids, slot_ids, weights, _ in node_inputs]
    sum((out * inputs[-1]).sum() for out, inputs in zip(ref_outs, node_inputs, strict=True)).backward()

    my_node = layout.coords(rank).node_in_group
    ref_x, bank_ids, slot_ids, ref_weights, probe = node_inputs[my_node]
    x = ref_x.detach().clone().requires_grad_(True)
    weights = ref_weights.detach().clone().requires_grad_(True)
    out = shard(x, bank_ids, slot_ids, weights)
    (out * probe).sum().backward()

    errors = {
        "out": (out - ref_outs[my_node]).abs().max().item(),
        "x_grad": (x.grad - ref_x.grad).abs().max().item(),
        "weights_grad": (weights.grad - ref_weights.grad).abs().max().item(),
        "bank_grad": 0.0,
    }
    local_grad_mass = 0.0
    for bank_id in shard.local_bank_ids:
        for name in ("u", "v"):
            local_param = getattr(shard.local_bank(bank_id), name)
            full_param = getattr(full.banks[bank_id], name)
            stripe = _dense(full_param.grad, full_param)[shard.local_rank :: shard.local_world_size]
            local_grad = _dense(local_param.grad, local_param)
            errors["bank_grad"] = max(errors["bank_grad"], (local_grad - stripe).abs().max().item())
            local_grad_mass += local_grad.abs().sum().item()
    errors["local_grad_mass"] = local_grad_mass
    errors["ref_out_mass"] = ref_outs[my_node].abs().sum().item()
    return errors


def _dist_worker(rank: int, world_size: int, port: int, scenario: str, results) -> None:
    try:
        torch.set_num_threads(1)
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
        results.put((rank, _run_dist_scenario(rank, scenario)))
        dist.destroy_process_group()
    except Exception:
        results.put((rank, traceback.format_exc()))


def _run_dist_processes(scenario: str, timeout_s: float = 120.0) -> dict[int, dict[str, float]]:
    world_size = _dist_layout(scenario).world_size
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ctx = multiprocessing.get_context("spawn")
    results = ctx.Queue()
    procs = [
        ctx.Process(target=_dist_worker, args=(rank, world_size, port, scenario, results), daemon=True)
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    collected: dict[int, dict[str, float]] = {}
    try:
        for _ in procs:
            try:
                rank, result = results.get(timeout=timeout_s)
            except queue_lib.Empty:
                pytest.fail(f"{scenario}: ranks {sorted(set(range(world_size)) - set(collected))} hung (deadlock)")
            assert isinstance(result, dict), f"rank {rank} failed:\n{result}"
            collected[rank] = result
    finally:
        for proc in procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
    return collected


class TestMultiProcessGloo:
    """Real torch.distributed processes: different tokens per node, ranks without hits, no deadlock."""

    @pytest.mark.parametrize("scenario", list(DIST_SCENARIOS))
    def test_sharded_forward_backward_matches_unsharded(self, scenario: str) -> None:
        results = _run_dist_processes(scenario)

        assert sorted(results) == list(range(_dist_layout(scenario).world_size))
        for rank, errors in results.items():
            assert errors["ref_out_mass"] > 0.0
            for name in ("out", "x_grad", "weights_grad", "bank_grad"):
                assert errors[name] <= ATOL, f"rank {rank} {name}: {errors}"
        if scenario == "two_level":
            assert all(errors["local_grad_mass"] > 0.0 for errors in results.values())
        else:
            # The starved rank really computed nothing locally, and still did not hang.
            assert results[1]["local_grad_mass"] == 0.0 and results[0]["local_grad_mass"] > 0.0


PROD_GRID = 194  # 194^2 = 37636 slots: 37636 % 8 == 4, so stripes 0-3 hold 4705 rows and stripes 4-7 hold 4704


def _reader_state(layer: PRMV6Layer) -> dict[str, torch.Tensor]:
    return {name: tensor.clone() for name, tensor in layer.reader.state_dict().items()}


class TestDeterministicShardIndependentInit:
    """PRM-V6 parameters never come from the default RNG: every rank builds the same Reader, and a sparse slot's
    ``u`` is the same bits under any stripe width / node placement, with no slot sharing another's stream."""

    def test_reader_is_identical_on_every_stripe_rank_and_default_rng_is_untouched(self) -> None:
        hidden, banks = 8, 2
        assert [RankShardLayout((0, 1), 8, r).num_local_slots(PROD_GRID**2) for r in (0, 3, 4, 7)] == [
            4705,
            4705,
            4704,
            4704,
        ]
        readers = []
        for stripe_rank in range(8):
            torch.manual_seed(0)
            rng_before = torch.get_rng_state()
            # as KimiK3TransformerLayer builds a mounted layer: this rank's table stripe first, then the PRM layer
            table = PeerSwiGLUMemoryTable(
                total_banks=banks,
                slots_per_bank=PROD_GRID**2,
                hidden_size=hidden,
                sharding_layout=RankShardLayout(local_bank_ids=(0, 1), local_world_size=8, local_rank=stripe_rank),
                layer_idx=27,
            )
            layer = PRMV6Layer(
                hidden_size=hidden,
                total_banks=banks,
                pkm_heads=2,
                pkm_grid_size=PROD_GRID,
                memory_table=table,
                layer_idx=27,
            )
            assert torch.equal(torch.get_rng_state(), rng_before)  # nothing drew from the default RNG
            readers.append(_reader_state(layer))
            assert all(float(bank.v.abs().sum()) == 0.0 for bank in table.banks)  # step-0 exact identity
            assert float(layer.reader.gamma) == 1.0
        for reader in readers[1:]:
            assert reader.keys() == readers[0].keys()
            assert all(torch.equal(reader[name], readers[0][name]) for name in reader)
        # the Reader is keyed by (seed, layer): another layer or seed draws another one
        other_layer = PRMV6Layer(
            hidden_size=hidden, total_banks=banks, pkm_heads=2, pkm_grid_size=PROD_GRID, layer_idx=31
        )
        other_seed = PRMV6Layer(
            hidden_size=hidden, total_banks=banks, pkm_heads=2, pkm_grid_size=PROD_GRID, layer_idx=27, init_seed=7
        )
        for other in (other_layer, other_seed):
            assert not torch.equal(other.reader.q_proj.weight, layer.reader.q_proj.weight)
            assert not torch.equal(other.reader.k1, layer.reader.k1)

    @pytest.mark.parametrize("stripe_width", [2, 3, 8])
    def test_slot_u_is_the_same_bits_under_any_stripe_width(self, stripe_width: int) -> None:
        hidden, banks, slots = 8, 3, PROD_GRID**2
        full = PeerSwiGLUMemoryTable(total_banks=banks, slots_per_bank=slots, hidden_size=hidden, layer_idx=27)
        for stripe_rank in range(stripe_width):
            shard = PeerSwiGLUMemoryTable(
                total_banks=banks,
                slots_per_bank=slots,
                hidden_size=hidden,
                sharding_layout=RankShardLayout((2, 0), stripe_width, stripe_rank),
                layer_idx=27,
            )
            for bank_id in (2, 0):
                expected = full.local_bank(bank_id).u.detach()[stripe_rank::stripe_width]
                assert torch.equal(shard.local_bank(bank_id).u.detach(), expected)

    def test_two_level_layout_shards_reassemble_the_full_table(self) -> None:
        hidden, slots = 4, 36
        layout = TwoLevelShardingLayout(num_nodes=2, ep_size=16, dp_size=1, wave_bank_ids=tuple(range(4)))
        full = PeerSwiGLUMemoryTable(total_banks=4, slots_per_bank=slots, hidden_size=hidden, layer_idx=5)
        rebuilt = {bank_id: torch.zeros(slots, hidden) for bank_id in range(4)}
        for rank in layout.ep_group_ranks(0):
            shard = build_rank_memory_table(layout, rank, 4, slots, hidden, layer_idx=5)
            for bank_id, bank in zip(shard.local_bank_ids, shard.banks, strict=True):
                rebuilt[bank_id][shard.local_rank :: shard.local_world_size] = bank.u.detach()
        for bank_id in range(4):
            assert torch.equal(rebuilt[bank_id], full.local_bank(bank_id).u.detach())
        # the simulated per-GPU slices of a node hold the same bits as well
        sharder = IntraNodeBankSharder(
            node_banks=[1, 3], slots_per_bank=slots, hidden_size=hidden, tp_size=8, layer_idx=5
        )
        for rank, rank_slice in enumerate(sharder.rank_slices):
            for bank_idx, bank_id in enumerate((1, 3)):
                assert torch.equal(rank_slice.u.detach()[bank_idx], full.local_bank(bank_id).u.detach()[rank::8])

    def test_no_slot_row_repeats_across_banks_stripes_or_layers(self) -> None:
        hidden, slots = 8, 37
        rows = []
        for layer_idx in (27, 31, None):  # None: the table every mounted layer shares
            for stripe_rank in range(4):
                shard = PeerSwiGLUMemoryTable(
                    total_banks=3,
                    slots_per_bank=slots,
                    hidden_size=hidden,
                    sharding_layout=RankShardLayout((0, 1, 2), 4, stripe_rank),
                    layer_idx=layer_idx,
                )
                rows.extend(bank.u.detach() for bank in shard.banks)
        all_rows = torch.cat(rows)
        assert all_rows.shape == (3 * 3 * slots, hidden)
        assert torch.unique(all_rows, dim=0).shape[0] == all_rows.shape[0]
        # Normal(0, 1 / sqrt(H)) over all slots
        assert abs(float(all_rows.mean())) < 0.05
        assert abs(float(all_rows.std()) - hidden**-0.5) < 0.05

    def test_reset_parameters_redraws_the_same_bits(self) -> None:
        table = PeerSwiGLUMemoryTable(
            total_banks=2, slots_per_bank=10, hidden_size=4, sharding_layout=RankShardLayout((1,), 3, 2), layer_idx=9
        )
        layer = PRMV6Layer(hidden_size=4, total_banks=2, pkm_heads=2, pkm_grid_size=4, memory_table=table, layer_idx=9)
        u_before, reader_before = table.banks[0].u.detach().clone(), _reader_state(layer)
        with torch.no_grad():
            table.banks[0].u.add_(1.0)
            table.banks[0].v.add_(1.0)
            layer.reader.k1.add_(1.0)
        table.reset_parameters()
        layer.reader.reset_parameters()
        assert torch.equal(table.banks[0].u, u_before) and float(table.banks[0].v.abs().sum()) == 0.0
        assert all(torch.equal(tensor, reader_before[name]) for name, tensor in _reader_state(layer).items())

    def test_128bit_pcg64_distinguishes_seeds_differing_only_above_bit_32(self) -> None:
        from miles_plugins.models.kimi_k3.prm_v6.init_rng import _generator_from_seed, fill_normal_, prm_init_seed

        seed_a = prm_init_seed(1234, 27, "bank", 0, "slot", 0)
        assert seed_a >= 0
        # Flip bit 32 and bit 64 while keeping low 32 bits identical (ATen mt19937 would collide).
        seed_b = seed_a ^ (1 << 32)
        seed_c = seed_a ^ (1 << 64)
        a, b, c = torch.empty(16), torch.empty(16), torch.empty(16)
        fill_normal_(a, 0.25, _generator_from_seed(seed_a))
        fill_normal_(b, 0.25, _generator_from_seed(seed_b))
        fill_normal_(c, 0.25, _generator_from_seed(seed_c))
        assert not torch.equal(a, b)
        assert not torch.equal(a, c)
        assert not torch.equal(b, c)


class TestCausalMeanCentererEval:
    def test_step_ema_does_not_drift_in_eval(self) -> None:
        centerer = CausalMeanCenterer(hidden_size=4)
        raw, mask = torch.ones(3, 4), torch.ones(3, dtype=torch.bool)

        centerer.eval()
        centerer.step_ema(raw, mask)
        assert (centerer.ema_mean == 0.0).all()

        centerer.train()
        centerer.step_ema(raw, mask)
        assert torch.allclose(centerer.ema_mean, torch.full((4,), 0.01))


def _allocated_bytes(fn) -> int:
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        fn()
    return sum(max(event.self_cpu_memory_usage, 0) for event in prof.key_averages())


class TestRealHiddenSizeMemory:
    def test_temporaries_scale_with_hits_not_with_bank_count(self) -> None:
        torch.manual_seed(7)
        hidden, slots, tokens, k = 7168, 24, 8, 16
        hit_banks = 4
        x = torch.randn(tokens, hidden, requires_grad=True)
        bank_ids = torch.randint(0, hit_banks, (tokens, k))
        slot_ids = torch.randint(0, slots, (tokens, k))
        weights = F.softmax(torch.randn(tokens, k), dim=-1)
        hit_bytes = tokens * k * hidden * 4
        bank_bytes = slots * hidden * 4

        def forward_backward(table: PeerSwiGLUMemoryTable, forward) -> None:
            for param in table.parameters():
                param.grad = None
            forward(table, x, bank_ids, slot_ids, weights).sum().backward()

        allocated: dict[tuple[str, int], int] = {}
        for total_banks in (8, 64):
            table = _make_table(total_banks, slots, hidden, sparse_grad=True)
            allocated[("new", total_banks)] = _allocated_bytes(
                lambda t=table: forward_backward(t, lambda m, *a: m(*a))
            )
            allocated[("ref", total_banks)] = _allocated_bytes(lambda t=table: forward_backward(t, _stacked_reference))
            dense_table = _make_table(total_banks, slots, hidden)
            allocated[("dense", total_banks)] = _allocated_bytes(
                lambda t=dense_table: forward_backward(t, lambda m, *a: m(*a))
            )
            assert all(bank.u.grad is None for bank in dense_table.banks[hit_banks:])

        # The measurement sees a full-table copy: the stacked reference grows with the bank count.
        assert allocated[("ref", 64)] - allocated[("ref", 8)] > 2 * 56 * bank_bytes
        # The in-place lookup does not: 8x the banks, same temporaries, bounded by the hit count.
        assert allocated[("new", 64)] <= 1.1 * allocated[("new", 8)]
        assert allocated[("new", 64)] <= 16 * hit_bytes < 2 * 64 * bank_bytes
        # Dense gradients add full-bank tensors for the hit banks only, never for all 64.
        assert allocated[("dense", 64)] <= 1.1 * allocated[("dense", 8)]
        assert allocated[("dense", 64)] <= 16 * hit_bytes + 2 * 2 * hit_banks * bank_bytes
