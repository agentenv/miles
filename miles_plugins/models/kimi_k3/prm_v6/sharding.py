import dataclasses
import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from miles_plugins.models.kimi_k3.prm_v6.init_rng import (
    DEFAULT_PRM_INIT_SEED,
    SHARED_TABLE_LAYER,
    fill_bank_slot_rows_,
)
from miles_plugins.models.kimi_k3.prm_v6.peer_swiglu import PeerSwiGLUMemoryTable, RankShardLayout


def snake_pair_banks(
    active_bank_ids: Sequence[int],
    bank_frequencies: Sequence[float] | None = None,
    num_nodes: int = 4,
) -> dict[int, list[int]]:
    """Level 1 Inter-Node Bank Sharding: Snake-pair active banks across nodes.

    Sorts banks descending by traffic frequency and snake-distributes them across
    num_nodes (e.g. 4 nodes in an EP=32 domain) so that each node holds an equal
    number of complete banks (e.g. 16 banks out of 64) with balanced hot+cold traffic.

    Args:
        active_bank_ids: list of active bank IDs (e.g. 64 banks).
        bank_frequencies: optional traffic frequency per bank for sorting.
        num_nodes: number of physical nodes (default 4).

    Returns:
        node_banks: dictionary mapping node_id in [0, num_nodes - 1] to list of bank IDs.
    """
    if len(active_bank_ids) % num_nodes != 0:
        raise ValueError(
            f"Number of active banks ({len(active_bank_ids)}) must be divisible by num_nodes ({num_nodes})"
        )

    # Sort descending by frequency if provided
    if bank_frequencies is not None:
        sorted_pairs = sorted(
            zip(active_bank_ids, bank_frequencies, strict=True),
            key=lambda x: x[1],
            reverse=True,
        )
        sorted_banks = [pair[0] for pair in sorted_pairs]
    else:
        sorted_banks = list(active_bank_ids)

    node_banks: dict[int, list[int]] = {n: [] for n in range(num_nodes)}
    num_rounds = len(sorted_banks) // num_nodes

    for r in range(num_rounds):
        chunk = sorted_banks[r * num_nodes : (r + 1) * num_nodes]
        if r % 2 == 0:
            # Forward round: Node 0 -> Node num_nodes - 1
            for node_idx, bank_id in enumerate(chunk):
                node_banks[node_idx].append(bank_id)
        else:
            # Reverse round: Node num_nodes - 1 -> Node 0
            for node_idx, bank_id in enumerate(reversed(chunk)):
                node_banks[node_idx].append(bank_id)

    return node_banks


def get_edp_host_ownership(
    node_id: int,
    edp_rank: int,
    node_banks: Sequence[int],
    num_edp_replicas: int = 2,
) -> list[int]:
    """EDP=2 Host SparseAdamW half-ownership partition.

    Paired nodes across the 2 EDP replicas each own half (e.g. 8 of the 16 banks) of
    the FP32 optimizer states, bounding DDR5 usage to 0.829 TB/node.

    Args:
        node_id: physical node index (0..3).
        edp_rank: EDP replica index (0..1).
        node_banks: list of banks assigned to this node (e.g. 16 banks).
        num_edp_replicas: number of EDP replicas (default 2).

    Returns:
        owned_banks: list of banks whose optimizer states are maintained by this node.
    """
    del node_id
    total_banks = len(node_banks)
    if total_banks % num_edp_replicas != 0:
        raise ValueError(f"Total node banks ({total_banks}) must be divisible by EDP replicas ({num_edp_replicas})")
    banks_per_replica = total_banks // num_edp_replicas
    start_idx = edp_rank * banks_per_replica
    end_idx = start_idx + banks_per_replica
    return list(node_banks[start_idx:end_idx])


class ShardedRankMemorySlice(nn.Module):
    """Local slot parameters for one GPU rank within a node under slot_id % tp_size striping.

    ``u`` holds the same bits as the matching rows of a ``PeerSwiGLUMemoryTable`` built with the same
    ``init_seed`` / ``layer_idx``, under any stripe width (see ``init_rng``).
    """

    def __init__(
        self,
        node_banks: Sequence[int],
        slots_per_bank: int,
        hidden_size: int,
        rank: int,
        tp_size: int = 8,
        init_seed: int = DEFAULT_PRM_INIT_SEED,
        layer_idx: int | None = None,
    ) -> None:
        super().__init__()
        self.node_banks = list(node_banks)
        self.slots_per_bank = slots_per_bank
        self.hidden_size = hidden_size
        self.rank = rank
        self.tp_size = tp_size
        self._init_seed = init_seed
        self._init_layer = SHARED_TABLE_LAYER if layer_idx is None else layer_idx

        # Number of slots mapped to this rank per bank
        self.local_slot_indices = [s for s in range(slots_per_bank) if s % tp_size == rank]
        self.num_local_slots = len(self.local_slot_indices)

        # Mapping from global local_slot_id to index in local tensor
        self.global_to_local_slot = {s: idx for idx, s in enumerate(self.local_slot_indices)}

        # Parameters for this rank: [len(node_banks), num_local_slots, hidden_size]
        self.u = nn.Parameter(torch.empty(len(self.node_banks), self.num_local_slots, hidden_size))
        self.v = nn.Parameter(torch.empty(len(self.node_banks), self.num_local_slots, hidden_size))
        self.bank_to_idx = {b: idx for idx, b in enumerate(self.node_banks)}

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for bank_idx, bank_id in enumerate(self.node_banks):
            fill_bank_slot_rows_(
                self.u.data[bank_idx],
                std=1.0 / math.sqrt(self.hidden_size),
                base_seed=self._init_seed,
                layer=self._init_layer,
                bank_id=bank_id,
                stripe_rank=self.rank,
                stripe_width=self.tp_size,
            )
        self.v.data.zero_()

    def load_from_unsharded(self, unsharded_table: PeerSwiGLUMemoryTable) -> None:
        """Copy matching slot weights from unsharded reference table."""
        with torch.no_grad():
            for bank_idx, bank_id in enumerate(self.node_banks):
                full_bank = unsharded_table.banks[bank_id]
                for local_idx, slot_id in enumerate(self.local_slot_indices):
                    self.u.data[bank_idx, local_idx].copy_(full_bank.u.data[slot_id])
                    self.v.data[bank_idx, local_idx].copy_(full_bank.v.data[slot_id])

    def forward_partial(
        self,
        x: torch.Tensor,
        bank_ids: torch.Tensor,
        local_slot_ids: torch.Tensor,
        slot_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Compute local partial sum contribution and return local active slot count.

        Args:
            x: [..., hidden_size]
            bank_ids: [..., K] (K = 64)
            local_slot_ids: [..., K]
            slot_weights: [..., K]

        Returns:
            partial_raw: [..., hidden_size]
            active_slot_count: total slots processed by this rank across the batch.
        """
        orig_shape = x.shape[:-1]
        k = bank_ids.shape[-1]
        flat_x = x.reshape(-1, self.hidden_size)
        flat_bank = bank_ids.reshape(-1, k)
        flat_slot = local_slot_ids.reshape(-1, k)
        flat_weights = slot_weights.reshape(-1, k)

        # Identify slots that reside on this rank
        # Condition: slot % tp_size == self.rank and bank in self.node_banks
        owned_banks_tensor = torch.tensor(self.node_banks, dtype=flat_bank.dtype, device=flat_bank.device)
        bank_in_node = torch.isin(flat_bank, owned_banks_tensor)
        slot_mask = bank_in_node & (flat_slot % self.tp_size == self.rank)
        active_count = int(slot_mask.sum().item())

        partial_raw = torch.zeros_like(flat_x)
        if active_count == 0:
            return partial_raw.reshape(*orig_shape, self.hidden_size), 0

        # Vectorized gather over active tokens/slots
        batch_indices, k_indices = torch.where(slot_mask)
        active_banks = flat_bank[batch_indices, k_indices]
        active_slots = flat_slot[batch_indices, k_indices]
        active_weights = flat_weights[batch_indices, k_indices]
        active_x = flat_x[batch_indices]

        # Convert to local tensor indices
        bank_local_idx = torch.tensor(
            [self.bank_to_idx[b.item()] for b in active_banks],
            dtype=torch.long,
            device=x.device,
        )
        slot_local_idx = torch.tensor(
            [self.global_to_local_slot[s.item()] for s in active_slots],
            dtype=torch.long,
            device=x.device,
        )

        u_vecs = self.u[bank_local_idx, slot_local_idx]  # [N_act, H]
        v_vecs = self.v[bank_local_idx, slot_local_idx]  # [N_act, H]

        dot = (active_x * u_vecs).sum(dim=-1)
        act = F.silu(dot)
        term = (active_weights * act).unsqueeze(-1) * v_vecs  # [N_act, H]

        partial_raw.index_add_(0, batch_indices, term)
        return partial_raw.reshape(*orig_shape, self.hidden_size), active_count


class IntraNodeBankSharder(nn.Module):
    """Level 2 Intra-Node Sharder: Stripes all slots across 8 GPUs over NV18.

    Manages all tp_size GPU slices for a single node's banks, providing simulated
    multi-rank execution on CPU to prove exact numerical equivalence and zero
    workload skew across ranks.
    """

    def __init__(
        self,
        node_banks: Sequence[int],
        slots_per_bank: int,
        hidden_size: int,
        tp_size: int = 8,
        init_seed: int = DEFAULT_PRM_INIT_SEED,
        layer_idx: int | None = None,
    ) -> None:
        super().__init__()
        self.node_banks = list(node_banks)
        self.slots_per_bank = slots_per_bank
        self.hidden_size = hidden_size
        self.tp_size = tp_size

        self.rank_slices = nn.ModuleList(
            [
                ShardedRankMemorySlice(
                    node_banks=node_banks,
                    slots_per_bank=slots_per_bank,
                    hidden_size=hidden_size,
                    rank=r,
                    tp_size=tp_size,
                    init_seed=init_seed,
                    layer_idx=layer_idx,
                )
                for r in range(tp_size)
            ]
        )

    def load_from_unsharded(self, unsharded_table: PeerSwiGLUMemoryTable) -> None:
        for slice_mod in self.rank_slices:
            slice_mod.load_from_unsharded(unsharded_table)

    def forward_all_reduce(
        self,
        x: torch.Tensor,
        bank_ids: torch.Tensor,
        local_slot_ids: torch.Tensor,
        slot_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, list[int]]:
        """Compute sharded forward with simulated all-reduce across all tp_size ranks.

        Returns:
            all_reduced_raw: combined output equal to unsharded reference.
            slot_counts: count of active slots processed by each of the tp_size ranks.
        """
        partial_sums: list[torch.Tensor] = []
        slot_counts: list[int] = []

        for r in range(self.tp_size):
            partial_raw, count = self.rank_slices[r].forward_partial(
                x=x,
                bank_ids=bank_ids,
                local_slot_ids=local_slot_ids,
                slot_weights=slot_weights,
            )
            partial_sums.append(partial_raw)
            slot_counts.append(count)

        all_reduced_raw = torch.stack(partial_sums, dim=0).sum(dim=0)
        return all_reduced_raw, slot_counts


class ShardCoords(NamedTuple):
    """Where a global rank sits in a TwoLevelShardingLayout."""

    dp_rank: int
    ep_rank: int
    node_in_group: int
    stripe_rank: int


@dataclasses.dataclass(frozen=True)
class TwoLevelShardingLayout:
    """Two-level placement of one wave's banks on ``num_nodes`` x ``gpus_per_node`` GPUs.

    Ranks are numbered node by node, and each DP replica is one EP group of
    ``ep_size`` consecutive ranks. Within an EP group:

    - Level 1: whole banks are snake-paired across the group's nodes.
    - Level 2: on each node, a bank's slots are striped over the group's GPUs of
      that node by ``slot_id % stripe_width``.

    An EP group smaller than a node (e.g. 1 node, ``EP=4, DP=2``) keeps all the
    banks on its ``ep_size`` GPUs. Supported shapes include 24 nodes
    (``EP=32, DP=6``), 8 nodes (``EP=32, DP=2``) and 1/2/4-node scale-downs.
    """

    num_nodes: int
    ep_size: int
    dp_size: int
    gpus_per_node: int = 8
    wave_bank_ids: tuple[int, ...] = tuple(range(64))
    bank_frequencies: tuple[float, ...] | None = None
    node_banks: tuple[tuple[int, ...], ...] = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        if self.num_nodes * self.gpus_per_node != self.ep_size * self.dp_size:
            raise ValueError(
                f"num_nodes * gpus_per_node ({self.num_nodes} * {self.gpus_per_node}) must equal "
                f"ep_size * dp_size ({self.ep_size} * {self.dp_size})"
            )
        large, small = max(self.ep_size, self.gpus_per_node), min(self.ep_size, self.gpus_per_node)
        if large % small != 0:
            raise ValueError(
                f"ep_size ({self.ep_size}) must be a multiple or a divisor of gpus_per_node ({self.gpus_per_node})"
            )
        placement = snake_pair_banks(
            self.wave_bank_ids,
            bank_frequencies=self.bank_frequencies,
            num_nodes=self.nodes_per_ep_group,
        )
        object.__setattr__(self, "node_banks", tuple(tuple(placement[n]) for n in range(self.nodes_per_ep_group)))

    @property
    def world_size(self) -> int:
        return self.num_nodes * self.gpus_per_node

    @property
    def nodes_per_ep_group(self) -> int:
        return max(1, self.ep_size // self.gpus_per_node)

    @property
    def stripe_width(self) -> int:
        """Number of GPUs one bank's slots are striped over."""
        return min(self.ep_size, self.gpus_per_node)

    @property
    def banks_per_node(self) -> int:
        return len(self.wave_bank_ids) // self.nodes_per_ep_group

    def coords(self, global_rank: int) -> ShardCoords:
        if not 0 <= global_rank < self.world_size:
            raise ValueError(f"global_rank {global_rank} outside [0, {self.world_size})")
        dp_rank, ep_rank = divmod(global_rank, self.ep_size)
        node_in_group, stripe_rank = divmod(ep_rank, self.stripe_width)
        return ShardCoords(dp_rank=dp_rank, ep_rank=ep_rank, node_in_group=node_in_group, stripe_rank=stripe_rank)

    def rank_shard(self, global_rank: int) -> RankShardLayout:
        """Banks and slot stripe held by ``global_rank``."""
        coords = self.coords(global_rank)
        return RankShardLayout(
            local_bank_ids=self.node_banks[coords.node_in_group],
            local_world_size=self.stripe_width,
            local_rank=coords.stripe_rank,
            node_banks=self.node_banks,
            node_in_group=coords.node_in_group,
        )

    def ep_group_ranks(self, dp_rank: int) -> tuple[int, ...]:
        """Global ranks of one EP group; together they hold every wave bank once."""
        return tuple(range(dp_rank * self.ep_size, (dp_rank + 1) * self.ep_size))

    def stripe_group_ranks(self, global_rank: int) -> tuple[int, ...]:
        """Global ranks that stripe the same banks as ``global_rank`` (its tp_slot_group)."""
        first = global_rank - self.coords(global_rank).stripe_rank
        return tuple(range(first, first + self.stripe_width))

    def bank_ep_group_ranks(self, global_rank: int) -> tuple[int, ...]:
        """Global ranks, one per node of the EP group in node order, with ``global_rank``'s slot stripe."""
        coords = self.coords(global_rank)
        first = coords.dp_rank * self.ep_size + coords.stripe_rank
        return tuple(first + node * self.stripe_width for node in range(self.nodes_per_ep_group))

    def owner_rank(self, dp_rank: int, bank_id: int, slot_id: int) -> int:
        """Global rank in EP group ``dp_rank`` that holds ``(bank_id, slot_id)``."""
        for node_in_group, banks in enumerate(self.node_banks):
            if bank_id in banks:
                ep_rank = node_in_group * self.stripe_width + slot_id % self.stripe_width
                return dp_rank * self.ep_size + ep_rank
        raise KeyError(f"Bank {bank_id} is not in this wave: {self.wave_bank_ids}")


def build_rank_memory_table(
    layout: TwoLevelShardingLayout,
    global_rank: int,
    total_banks: int,
    slots_per_bank: int,
    hidden_size: int,
    reduce_group: object | None = None,
    sparse_grad: bool = False,
    bank_ep_group: object | None = None,
    init_seed: int = DEFAULT_PRM_INIT_SEED,
    layer_idx: int | None = None,
) -> PeerSwiGLUMemoryTable:
    """Build the PeerSwiGLUMemoryTable shard that ``global_rank`` holds under ``layout``.

    ``reduce_group`` is the process group of ``layout.stripe_group_ranks(global_rank)`` and
    ``bank_ep_group`` that of ``layout.bank_ep_group_ranks(global_rank)``. Every slot of the shard is
    initialized as the same slot of the unsharded table with the same ``init_seed`` / ``layer_idx``.
    """
    return PeerSwiGLUMemoryTable(
        total_banks=total_banks,
        slots_per_bank=slots_per_bank,
        hidden_size=hidden_size,
        sharding_layout=layout.rank_shard(global_rank),
        reduce_group=reduce_group,
        sparse_grad=sparse_grad,
        bank_ep_group=bank_ep_group,
        init_seed=init_seed,
        layer_idx=layer_idx,
    )
