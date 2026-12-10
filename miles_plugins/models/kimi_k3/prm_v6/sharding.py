import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .peer_swiglu import PeerSwiGLUMemoryTable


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
        raise ValueError(
            f"Total node banks ({total_banks}) must be divisible by EDP replicas ({num_edp_replicas})"
        )
    banks_per_replica = total_banks // num_edp_replicas
    start_idx = edp_rank * banks_per_replica
    end_idx = start_idx + banks_per_replica
    return list(node_banks[start_idx:end_idx])


class ShardedRankMemorySlice(nn.Module):
    """Local slot parameters for one GPU rank within a node under slot_id % tp_size striping."""

    def __init__(
        self,
        node_banks: Sequence[int],
        slots_per_bank: int,
        hidden_size: int,
        rank: int,
        tp_size: int = 8,
    ) -> None:
        super().__init__()
        self.node_banks = list(node_banks)
        self.slots_per_bank = slots_per_bank
        self.hidden_size = hidden_size
        self.rank = rank
        self.tp_size = tp_size

        # Number of slots mapped to this rank per bank
        self.local_slot_indices = [
            s for s in range(slots_per_bank) if s % tp_size == rank
        ]
        self.num_local_slots = len(self.local_slot_indices)

        # Mapping from global local_slot_id to index in local tensor
        self.global_to_local_slot = {
            s: idx for idx, s in enumerate(self.local_slot_indices)
        }

        # Parameters for this rank: [len(node_banks), num_local_slots, hidden_size]
        self.u = nn.Parameter(torch.empty(len(self.node_banks), self.num_local_slots, hidden_size))
        self.v = nn.Parameter(torch.empty(len(self.node_banks), self.num_local_slots, hidden_size))
        self.bank_to_idx = {b: idx for idx, b in enumerate(self.node_banks)}

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.u, mean=0.0, std=1.0 / math.sqrt(self.hidden_size))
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
