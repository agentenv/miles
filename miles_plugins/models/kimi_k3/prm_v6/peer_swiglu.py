import dataclasses
import math
from collections.abc import Iterable, Iterator

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from miles_plugins.models.kimi_k3.prm_v6.init_rng import (
    DEFAULT_PRM_INIT_SEED,
    SHARED_TABLE_LAYER,
    fill_bank_slot_rows_,
)
from miles_plugins.models.kimi_k3.prm_v6.pkm_lookahead import PKMLookaheadReader


def rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Root-mean-square along the last dimension."""
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)


class BankSlotTable(nn.Module):
    """Holds slot parameters [u_s || v_s] for a single memory bank, or one rank's slot stripe of it.

    ``slots_per_bank`` is the number of rows held here: global slots ``stripe_rank + r * stripe_width``. Row ``r``
    of ``u`` is drawn from the generator of ``(base_seed, layer, bank_id, global slot)`` (see ``init_rng``), so a
    global slot gets the same bits under any stripe width and no two slots share a stream; the default RNG is not
    used. ``v`` is zero.
    """

    def __init__(
        self,
        slots_per_bank: int,
        hidden_size: int,
        *,
        bank_id: int = 0,
        layer: object = SHARED_TABLE_LAYER,
        base_seed: int = DEFAULT_PRM_INIT_SEED,
        stripe_rank: int = 0,
        stripe_width: int = 1,
    ) -> None:
        super().__init__()
        self.slots_per_bank = slots_per_bank
        self.hidden_size = hidden_size
        self._init_key = dict(
            base_seed=base_seed, layer=layer, bank_id=bank_id, stripe_rank=stripe_rank, stripe_width=stripe_width
        )
        self.u = nn.Parameter(torch.empty(slots_per_bank, hidden_size))
        self.v = nn.Parameter(torch.empty(slots_per_bank, hidden_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        fill_bank_slot_rows_(self.u.data, std=1.0 / math.sqrt(self.hidden_size), **self._init_key)
        # Critical zero-initialization for v
        self.v.data.zero_()


@dataclasses.dataclass(frozen=True)
class RankShardLayout:
    """The part of the sparse table one rank holds: whole banks, striped by slot.

    The rank holds every slot with ``slot_id % local_world_size == local_rank`` of
    each bank in ``local_bank_ids``; a held slot lives at local row
    ``slot_id // local_world_size``.

    ``node_banks`` lists the banks of every node of the EP group, and
    ``node_in_group`` is this rank's node. They are only needed to dispatch hits to
    the node that owns the bank (``bank_ep_group``).
    """

    local_bank_ids: tuple[int, ...]
    local_world_size: int = 1
    local_rank: int = 0
    node_banks: tuple[tuple[int, ...], ...] = ()
    node_in_group: int = 0

    def __post_init__(self) -> None:
        if self.local_world_size < 1 or not 0 <= self.local_rank < self.local_world_size:
            raise ValueError(
                f"Invalid slot stripe: local_rank={self.local_rank}, local_world_size={self.local_world_size}"
            )
        if len(set(self.local_bank_ids)) != len(self.local_bank_ids):
            raise ValueError(f"Duplicate local bank ids: {self.local_bank_ids}")
        if self.node_banks and tuple(self.node_banks[self.node_in_group]) != tuple(self.local_bank_ids):
            raise ValueError(
                f"local_bank_ids {self.local_bank_ids} must be the banks of node {self.node_in_group}: "
                f"{self.node_banks[self.node_in_group]}"
            )

    def num_local_slots(self, slots_per_bank: int) -> int:
        return len(range(self.local_rank, slots_per_bank, self.local_world_size))


def _all_reduce_sum(tensor: torch.Tensor, group: object) -> torch.Tensor:
    reduced = tensor.clone()
    dist.all_reduce(reduced, group=group)
    return reduced


def _exchange_rows(rows: torch.Tensor, counts: torch.Tensor, group: object) -> torch.Tensor:
    """Send dim-0 row chunks to the other ranks of ``group`` and return the rows received.

    ``counts[src, dst]`` rows go from group rank ``src`` to ``dst``. ``rows`` holds this
    rank's chunks ordered by destination; the result holds the received chunks ordered
    by source.
    """
    me = dist.get_rank(group)
    send_counts = counts[me].tolist()
    recv_counts = counts[:, me].tolist()
    if dist.get_backend(group) == "gloo":
        # Gloo has no all_to_all: every rank publishes its padded rows, readers slice their chunk.
        return _exchange_rows_by_all_gather(rows, counts, me, group)
    received = rows.new_empty((sum(recv_counts), *rows.shape[1:]))
    dist.all_to_all_single(
        received,
        rows.contiguous(),
        output_split_sizes=recv_counts,
        input_split_sizes=send_counts,
        group=group,
    )
    return received


def _exchange_rows_by_all_gather(rows: torch.Tensor, counts: torch.Tensor, me: int, group: object) -> torch.Tensor:
    max_rows = int(counts.sum(dim=1).max())
    if max_rows == 0:
        return rows.new_empty((0, *rows.shape[1:]))
    padded = rows.new_zeros((max_rows, *rows.shape[1:]))
    padded[: rows.shape[0]] = rows
    published = [torch.empty_like(padded) for _ in range(counts.shape[0])]
    dist.all_gather(published, padded, group=group)
    chunks = []
    for src, src_rows in enumerate(published):
        first = int(counts[src, :me].sum())
        chunks.append(src_rows[first : first + int(counts[src, me])])
    return torch.cat(chunks, dim=0)


# Every rank of a group must enter each backward collective below, whatever it hit
# locally. The functions therefore communicate unconditionally, and the functions that
# end a region take the region's inputs as ``anchors`` so their backward always reaches
# the function that opened it.


class _CopyToShardGroup(torch.autograd.Function):
    """Identity forward; backward sums the gradient pieces each rank computed locally."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, slot_weights: torch.Tensor, group: object):
        ctx.group = group
        return x.view_as(x), slot_weights.view_as(slot_weights)

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor, grad_weights: torch.Tensor):
        return _all_reduce_sum(grad_x, ctx.group), _all_reduce_sum(grad_weights, ctx.group), None


class _ReduceFromShardGroup(torch.autograd.Function):
    """Forward sums the per-rank partial outputs; backward is identity."""

    @staticmethod
    def forward(ctx, partial_raw: torch.Tensor, group: object, *anchors: torch.Tensor) -> torch.Tensor:
        ctx.num_anchors = len(anchors)
        return _all_reduce_sum(partial_raw, group)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, *([None] * ctx.num_anchors)


class _DispatchToBankOwners(torch.autograd.Function):
    """Forward sends token rows and hit weights to the bank owners; backward returns their gradients."""

    @staticmethod
    def forward(ctx, x_rows, hit_weights, token_counts, hit_counts, group):
        ctx.token_counts, ctx.hit_counts, ctx.group = token_counts, hit_counts, group
        return _exchange_rows(x_rows, token_counts, group), _exchange_rows(hit_weights, hit_counts, group)

    @staticmethod
    def backward(ctx, grad_x_rows: torch.Tensor, grad_hit_weights: torch.Tensor):
        grad_x_rows = _exchange_rows(grad_x_rows, ctx.token_counts.T, ctx.group)
        grad_hit_weights = _exchange_rows(grad_hit_weights, ctx.hit_counts.T, ctx.group)
        return grad_x_rows, grad_hit_weights, None, None, None


class _CombineFromBankOwners(torch.autograd.Function):
    """Forward returns the owners' partial sums to the token's rank; backward sends the output gradient out."""

    @staticmethod
    def forward(ctx, partial_rows, token_counts, group, *anchors: torch.Tensor) -> torch.Tensor:
        ctx.token_counts, ctx.group, ctx.num_anchors = token_counts, group, len(anchors)
        return _exchange_rows(partial_rows, token_counts.T, group)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return _exchange_rows(grad_output, ctx.token_counts, ctx.group), None, None, *([None] * ctx.num_anchors)


class PeerSwiGLUMemoryTable(nn.Module):
    """Rank-1 PeerSwiGLU sparse memory table holding [u_s || v_s] slots.

    CRITICAL INITIALIZATION CONTRACT:
        v_s is strictly zero-initialized (0.0).
        u_s is initialized from Normal(0, 1 / sqrt(H)), one deterministic stream per
        ``(init_seed, layer_idx, global bank, global slot)``.
    This ensures step-0 exact identity (max |Delta_logit| == 0.0) while guaranteeing
    non-zero gradients for v_s at step 1. A slot's ``u_s`` is the same on every rank
    and under every sharding layout, and the default RNG is never consumed.
    ``layer_idx=None`` keys a table that several mounted layers share.

    The lookup indexes the per-bank parameters in place, one group of hit rows per
    hit bank, so temporaries scale with the hit count (tokens * K), never with the
    table size.

    Sharding: with ``sharding_layout`` the table holds only this rank's banks and
    slot stripe; ``self.banks[i]`` is then bank ``local_bank_ids[i]`` (use
    ``local_bank``). ``forward_local`` returns this rank's partial sum. ``forward``
    completes it with up to two levels of communication:

    - ``bank_ep_group`` (one rank per node of the EP group, all with this slot
      stripe, group rank == ``node_in_group``): ranks may feed different tokens.
      Each rank sends the token rows that hit its stripe of a bank to the node
      holding that bank and gets the partial sums back (all-to-all both ways).
    - ``reduce_group`` (the ranks striping the same banks): the ranks must feed the
      same ``(x, bank_ids, local_slot_ids, slot_weights)``; their per-stripe sums
      are all-reduced, as are the gradients of ``x`` / ``slot_weights``.
    """

    def __init__(
        self,
        total_banks: int,
        slots_per_bank: int,
        hidden_size: int,
        sharding_layout: RankShardLayout | None = None,
        reduce_group: object | None = None,
        sparse_grad: bool = False,
        bank_ep_group: object | None = None,
        init_seed: int = DEFAULT_PRM_INIT_SEED,
        layer_idx: int | None = None,
    ) -> None:
        super().__init__()
        self.total_banks = total_banks
        self.slots_per_bank = slots_per_bank
        self.hidden_size = hidden_size
        if sharding_layout is None:
            sharding_layout = RankShardLayout(local_bank_ids=tuple(range(total_banks)))
        if any(not 0 <= bank_id < total_banks for bank_id in sharding_layout.local_bank_ids):
            raise ValueError(f"local_bank_ids {sharding_layout.local_bank_ids} outside [0, {total_banks})")
        if bank_ep_group is not None and not sharding_layout.node_banks:
            raise ValueError("bank_ep_group needs sharding_layout.node_banks to locate each bank's node")
        self.sharding_layout = sharding_layout
        self.reduce_group = reduce_group
        self.bank_ep_group = bank_ep_group
        # sparse_grad=True makes bank gradients sparse COO tensors (O(hits * H)); the
        # default dense gradient is a full-bank tensor for every hit bank.
        self.sparse_grad = sparse_grad

        self.local_bank_ids = sharding_layout.local_bank_ids
        self.local_world_size = sharding_layout.local_world_size
        self.local_rank = sharding_layout.local_rank
        self._holds_every_slot = self.local_world_size == 1 and len(self.local_bank_ids) == total_banks

        num_local_slots = sharding_layout.num_local_slots(slots_per_bank)
        self.banks = nn.ModuleList(
            [
                BankSlotTable(
                    num_local_slots,
                    hidden_size,
                    bank_id=bank_id,
                    layer=SHARED_TABLE_LAYER if layer_idx is None else layer_idx,
                    base_seed=init_seed,
                    stripe_rank=self.local_rank,
                    stripe_width=self.local_world_size,
                )
                for bank_id in self.local_bank_ids
            ]
        )

        bank_to_local = torch.full((total_banks,), -1, dtype=torch.long)
        bank_to_local[list(self.local_bank_ids)] = torch.arange(len(self.local_bank_ids))
        self.register_buffer("_bank_to_local", bank_to_local, persistent=False)
        bank_to_node = torch.full((total_banks,), -1, dtype=torch.long)
        for node_in_group, node_bank_ids in enumerate(sharding_layout.node_banks):
            bank_to_node[list(node_bank_ids)] = node_in_group
        self.register_buffer("_bank_to_node", bank_to_node, persistent=False)

    def reset_parameters(self) -> None:
        for bank in self.banks:
            bank.reset_parameters()

    def local_bank(self, bank_id: int) -> BankSlotTable:
        """Return the locally held bank with global id ``bank_id``."""
        local_idx = int(self._bank_to_local[bank_id])
        if local_idx < 0:
            raise KeyError(f"Bank {bank_id} is not held by this rank (local banks: {self.local_bank_ids})")
        return self.banks[local_idx]

    def iter_sparse_bank_params(self, bank_ids: Iterable[int] | None = None) -> Iterator[nn.Parameter]:
        """Yield the local ``u`` and ``v`` of each bank, e.g. to register with HostSparseAdamW.

        ``bank_ids`` restricts to those global bank ids (such as the active wave);
        ids this rank does not hold are skipped.
        """
        wanted = None if bank_ids is None else set(bank_ids)
        for bank_id, bank in zip(self.local_bank_ids, self.banks, strict=True):
            if wanted is None or bank_id in wanted:
                yield bank.u
                yield bank.v

    def load_local_shard_from(self, full_table: "PeerSwiGLUMemoryTable") -> None:
        """Copy this rank's banks and slot stripe out of an unsharded table."""
        with torch.no_grad():
            for bank_id, bank in zip(self.local_bank_ids, self.banks, strict=True):
                full_bank = full_table.local_bank(bank_id)
                bank.u.copy_(full_bank.u[self.local_rank :: self.local_world_size])
                bank.v.copy_(full_bank.v[self.local_rank :: self.local_world_size])

    def forward(
        self,
        x: torch.Tensor,
        bank_ids: torch.Tensor,
        local_slot_ids: torch.Tensor,
        slot_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Rank-1 PeerSwiGLU memory output: raw = sum_s w_s * SiLU(x . u_s) * v_s.

        Args:
            x: [..., hidden_size] residual stream input (mlp_input).
            bank_ids: [..., K] bank index for each slot (K = 64).
            local_slot_ids: [..., K] slot index within each bank.
            slot_weights: [..., K] softmax routing weights w_s.

        Returns:
            raw: [..., hidden_size] combined sparse memory output.
        """
        if self.reduce_group is None and self.bank_ep_group is None:
            return self.forward_local(x, bank_ids, local_slot_ids, slot_weights)

        # Makes every rank's output require grad even when it hit nothing locally.
        grad_anchor = torch.zeros((), device=x.device, requires_grad=torch.is_grad_enabled())
        if self.reduce_group is not None:
            x, slot_weights = _CopyToShardGroup.apply(x, slot_weights, self.reduce_group)
        if self.bank_ep_group is None:
            stripe_raw = self.forward_local(x, bank_ids, local_slot_ids, slot_weights)
        else:
            stripe_raw = self._forward_via_bank_owners(x, bank_ids, local_slot_ids, slot_weights, grad_anchor)
        if self.reduce_group is None:
            return stripe_raw
        return _ReduceFromShardGroup.apply(stripe_raw, self.reduce_group, x, slot_weights, grad_anchor)

    def forward_local(
        self,
        x: torch.Tensor,
        bank_ids: torch.Tensor,
        local_slot_ids: torch.Tensor,
        slot_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Sum over the hit slots this rank holds; same shapes as ``forward``."""
        k = bank_ids.shape[-1]
        flat_x = x.reshape(-1, self.hidden_size)  # [B, H]
        hit_entry, hit_bank, hit_slot = self._select_local_hits(bank_ids.reshape(-1), local_slot_ids.reshape(-1))
        hit_weights = slot_weights.reshape(-1).index_select(0, hit_entry)
        raw_flat = self._accumulate_hits(flat_x, hit_weights, hit_entry // k, hit_bank, hit_slot)
        return raw_flat.reshape(*x.shape[:-1], self.hidden_size)

    def _accumulate_hits(
        self,
        token_rows: torch.Tensor,
        hit_weights: torch.Tensor,
        hit_token: torch.Tensor,
        hit_bank: torch.Tensor,
        hit_slot: torch.Tensor,
    ) -> torch.Tensor:
        """Return [num_tokens, H]: for each token row, sum_hits w * SiLU(x . u) * v over local rows.

        Hit ``i`` belongs to ``token_rows[hit_token[i]]`` and reads local row
        ``hit_slot[i]`` of local bank ``hit_bank[i]``.
        """
        out_dtype = torch.promote_types(token_rows.dtype, hit_weights.dtype)
        if len(self.banks) > 0:
            out_dtype = torch.promote_types(out_dtype, self.banks[0].v.dtype)
        raw = torch.zeros(token_rows.shape, dtype=out_dtype, device=token_rows.device)

        # Group the hits by bank so each bank parameter is indexed in place.
        order = torch.argsort(hit_bank, stable=True)
        hits_per_bank = torch.bincount(hit_bank, minlength=len(self.banks)).tolist()
        start = 0
        for bank, num_hits in zip(self.banks, hits_per_bank, strict=True):
            if num_hits == 0:
                continue
            sel = order[start : start + num_hits]
            start += num_hits
            slots = hit_slot.index_select(0, sel)
            tokens = hit_token.index_select(0, sel)

            u_rows = F.embedding(slots, bank.u, sparse=self.sparse_grad)  # [n, H]
            v_rows = F.embedding(slots, bank.v, sparse=self.sparse_grad)  # [n, H]
            activation = F.silu((token_rows.index_select(0, tokens) * u_rows).sum(dim=-1))  # [n]
            weighted_act = hit_weights.index_select(0, sel) * activation
            raw.index_add_(0, tokens, (weighted_act.unsqueeze(-1) * v_rows).to(out_dtype))
        return raw

    def _select_local_hits(
        self, flat_bank: torch.Tensor, flat_slot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (flat entry index, local bank index, local slot row) of the hits held here."""
        local_bank = self._bank_to_local[flat_bank]
        if self._holds_every_slot:
            return torch.arange(flat_bank.numel(), device=flat_bank.device), local_bank, flat_slot

        held = (local_bank >= 0) & (flat_slot % self.local_world_size == self.local_rank)
        hit_entry = held.nonzero(as_tuple=False).squeeze(-1)
        hit_slot = torch.div(flat_slot.index_select(0, hit_entry), self.local_world_size, rounding_mode="floor")
        return hit_entry, local_bank.index_select(0, hit_entry), hit_slot

    def _forward_via_bank_owners(
        self,
        x: torch.Tensor,
        bank_ids: torch.Tensor,
        local_slot_ids: torch.Tensor,
        slot_weights: torch.Tensor,
        grad_anchor: torch.Tensor,
    ) -> torch.Tensor:
        """Sum over this rank's slot stripe of every bank of the EP group, for this rank's tokens.

        Hits are computed on the same-stripe rank of the node that holds the bank.
        """
        group = self.bank_ep_group
        if dist.get_rank(group) != self.sharding_layout.node_in_group:
            raise ValueError(
                f"Rank {dist.get_rank(group)} in bank_ep_group must equal node_in_group "
                f"{self.sharding_layout.node_in_group}"
            )
        flat_x = x.reshape(-1, self.hidden_size)
        send_token, send_hits, hit_entry, token_counts, hit_counts = self._plan_bank_dispatch(
            bank_ids.reshape(-1), local_slot_ids.reshape(-1), k=bank_ids.shape[-1]
        )

        recv_x, recv_weights = _DispatchToBankOwners.apply(
            flat_x.index_select(0, send_token),
            slot_weights.reshape(-1).index_select(0, hit_entry),
            token_counts,
            hit_counts,
            group,
        )
        recv_hits = _exchange_rows(send_hits, hit_counts, group)  # [n, 3]: token row in source chunk, bank, slot

        me = self.sharding_layout.node_in_group
        chunk_start = torch.cumsum(token_counts[:, me], dim=0) - token_counts[:, me]
        hit_token = recv_hits[:, 0] + torch.repeat_interleave(chunk_start, hit_counts[:, me]).to(x.device)
        hit_bank = self._bank_to_local[recv_hits[:, 1]]
        hit_slot = torch.div(recv_hits[:, 2], self.local_world_size, rounding_mode="floor")
        owner_raw = self._accumulate_hits(recv_x, recv_weights, hit_token, hit_bank, hit_slot)

        returned = _CombineFromBankOwners.apply(owner_raw, token_counts, group, recv_x, recv_weights, grad_anchor)
        raw_flat = torch.zeros(flat_x.shape, dtype=returned.dtype, device=x.device).index_add(0, send_token, returned)
        return raw_flat.reshape(*x.shape[:-1], self.hidden_size)

    def _plan_bank_dispatch(
        self, flat_bank: torch.Tensor, flat_slot: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Plan which token rows and hits of this rank's stripe go to which node.

        Returns:
            send_token: token index of each row to send, ordered by destination node.
            send_hits: [n, 3] (row within its destination chunk, bank id, slot id) per hit.
            hit_entry: flat entry index of each hit, ordered like ``send_hits``.
            token_counts, hit_counts: [G, G] CPU counts, ``[src, dst]``, for the whole group.
        """
        num_nodes = len(self.sharding_layout.node_banks)
        num_tokens = flat_bank.numel() // k
        hit_node = self._bank_to_node[flat_bank]
        if bool((hit_node < 0).any()):
            raise ValueError(f"bank_ids hit a bank outside this EP group's banks {self.sharding_layout.node_banks}")

        stripe_entry = (flat_slot % self.local_world_size == self.local_rank).nonzero(as_tuple=False).squeeze(-1)
        by_node = torch.argsort(hit_node.index_select(0, stripe_entry), stable=True)
        hit_entry = stripe_entry.index_select(0, by_node)
        hit_dst = hit_node.index_select(0, hit_entry)

        # One row per distinct (destination node, token); hits arrive sorted by that pair.
        pair, hit_row = torch.unique_consecutive(hit_dst * num_tokens + hit_entry // k, return_inverse=True)
        send_token = pair % num_tokens
        tokens_to_node = torch.bincount(pair // num_tokens, minlength=num_nodes)
        hits_to_node = torch.bincount(hit_dst, minlength=num_nodes)
        chunk_start = torch.cumsum(tokens_to_node, dim=0) - tokens_to_node

        send_hits = torch.empty((hit_entry.numel(), 3), dtype=torch.long, device=flat_bank.device)
        send_hits[:, 0] = hit_row - chunk_start.index_select(0, hit_dst)
        send_hits[:, 1] = flat_bank.index_select(0, hit_entry)
        send_hits[:, 2] = flat_slot.index_select(0, hit_entry)

        my_counts = torch.cat([tokens_to_node, hits_to_node])
        all_counts = [torch.empty_like(my_counts) for _ in range(num_nodes)]
        dist.all_gather(all_counts, my_counts, group=self.bank_ep_group)
        counts = torch.cat([row.unsqueeze(0) for row in all_counts], dim=0).cpu()  # [G, 2G]
        return send_token, send_hits, hit_entry, counts[:, :num_nodes], counts[:, num_nodes:]


class CausalMeanCenterer(nn.Module):
    """Step-level causal EMA mean centering.

    Uses pre-step ema_mean during forward (strictly causal).
    Inactive tokens [System + Tools] are masked to exact 0.0.

    The EMA moves once per optimizer step: every microbatch forward adds its active tokens' raw sum and count
    with record_raw_stats(), and commit_pending_ema() after the step folds their mean in. step_ema() is the
    one-call form for a single local microbatch.

    ema_mean stays float32 whatever dtype the model is cast to: at decay 0.99 a BF16 mean could not move.
    """

    def __init__(self, hidden_size: int, decay: float = 0.99) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.decay = decay
        self.freeze_ema = False

        self.register_buffer("ema_mean", torch.zeros(hidden_size, dtype=torch.float32))
        # active-token raw sum and count since the last commit; not part of the checkpoint
        self._pending_sum: torch.Tensor | None = None
        self._pending_count = 0

    def _apply(self, fn, recurse=True):
        ema_mean = self.ema_mean
        super()._apply(fn, recurse)
        if self.ema_mean.dtype != torch.float32:
            # a dtype cast (.bfloat16(), Float16Module): keep the float32 values, follow the device only
            self.ema_mean = ema_mean.to(device=self.ema_mean.device)
        if self._pending_sum is not None:
            self._pending_sum = self._pending_sum.to(device=self.ema_mean.device)
        return self

    def forward(self, raw: torch.Tensor, prm_active_mask: torch.Tensor) -> torch.Tensor:
        """Center raw PRM output using pre-step ema_mean. Inactive tokens produce exact 0.0."""
        centered = raw - self.ema_mean.to(dtype=raw.dtype, device=raw.device)
        mask = prm_active_mask.unsqueeze(-1)
        return torch.where(mask, centered, torch.zeros_like(centered))

    def step_ema(self, raw: torch.Tensor, prm_active_mask: torch.Tensor) -> None:
        """Update EMA mean from detached active tokens."""
        if self.freeze_ema or not self.training:
            return

        with torch.no_grad():
            active_tokens = raw[prm_active_mask]
            if active_tokens.numel() > 0:
                batch_mean = active_tokens.detach().to(torch.float32).mean(dim=0)
                self.ema_mean.mul_(self.decay).add_(batch_mean, alpha=1.0 - self.decay)

    def record_raw_stats(self, raw: torch.Tensor, prm_active_mask: torch.Tensor) -> None:
        """Add this microbatch's active raw tokens to the pending statistics. ema_mean does not move, so the
        other microbatches of the step are centered with the same pre-step mean."""
        if self.freeze_ema or not self.training:
            return
        with torch.no_grad():
            active_tokens = raw.detach()[prm_active_mask].to(torch.float32)
            if active_tokens.shape[0] == 0:
                return
            token_sum = active_tokens.sum(dim=0)
            self._pending_sum = token_sum if self._pending_sum is None else self._pending_sum + token_sum
            self._pending_count += active_tokens.shape[0]

    def commit_pending_ema(self, reduce_group: object | None = None) -> bool:
        """Fold the mean of the pending active tokens into ema_mean and clear them; True if ema_mean moved.

        With ``reduce_group`` the sum and count are summed over its ranks first, so every rank applies the same
        global mean. Every rank of the group must call this, whether or not it recorded a token.
        """
        stats = torch.zeros(self.hidden_size + 1, dtype=torch.float64, device=self.ema_mean.device)
        if self._pending_sum is not None:
            stats[:-1] = self._pending_sum.to(stats.device)
            stats[-1] = self._pending_count
        self._pending_sum, self._pending_count = None, 0
        if reduce_group is not None and reduce_group.size() > 1:
            dist.all_reduce(stats, group=reduce_group)
        if self.freeze_ema or not self.training or stats[-1] <= 0:
            return False
        global_mean = (stats[:-1] / stats[-1]).to(torch.float32)
        with torch.no_grad():
            self.ema_mean.mul_(self.decay).add_(global_mean, alpha=1.0 - self.decay)
        return True

    def reset(self) -> None:
        self.ema_mean.zero_()
        self._pending_sum, self._pending_count = None, 0


def apply_single_layer_softcap(
    centered: torch.Tensor,
    gamma: torch.Tensor,
    y_mlp: torch.Tensor,
    prm_active_mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Softly bounds gamma * centered so RMS(delta_layer) <= 0.50 * RMS(y_mlp)."""
    z = gamma * centered
    r_z = rms(z, eps=eps)
    cap = 0.50 * rms(y_mlp, eps=eps)

    ratio = r_z / cap
    scale = torch.where(ratio < 1e-4, torch.ones_like(ratio), torch.tanh(ratio) / ratio)
    capped = z * scale

    mask = prm_active_mask.unsqueeze(-1)
    return torch.where(mask, capped, torch.zeros_like(capped))


class BlockAttnResCumulativeCap(nn.Module):
    """Tracks and caps cumulative PRM delta vs cumulative backbone output within a 12-layer block cycle.

    Resets whenever layer_idx // block_size changes or a new forward pass begins.
    Guarantees cumulative block PRM RMS <= 0.50 * RMS(cum_backbone_block).
    """

    def __init__(self, hidden_size: int, block_size: int = 12, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.block_size = block_size
        self.eps = eps

        self.cum_prm: torch.Tensor | None = None
        self.cum_backbone: torch.Tensor | None = None
        self.current_block_id: int | None = None
        self.last_layer_idx: int | None = None

    def reset(self) -> None:
        self.cum_prm = None
        self.cum_backbone = None
        self.current_block_id = None
        self.last_layer_idx = None

    def apply(
        self,
        delta_layer: torch.Tensor,
        backbone_output: torch.Tensor,
        layer_idx: int,
        prm_active_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply cumulative 0.50 * RMS soft-capping across the 12-layer block cycle."""
        block_id = layer_idx // self.block_size
        new_pass = self.last_layer_idx is not None and layer_idx <= self.last_layer_idx
        if (
            self.cum_prm is None
            or new_pass
            or self.current_block_id != block_id
            or self.cum_prm.shape != delta_layer.shape
        ):
            self.cum_prm = torch.zeros_like(delta_layer)
            self.cum_backbone = torch.zeros_like(backbone_output)
            self.current_block_id = block_id
        self.last_layer_idx = layer_idx

        self.cum_backbone = self.cum_backbone + backbone_output

        # Budget is 0.50 * RMS(cum_backbone)
        cap_cum = 0.50 * rms(self.cum_backbone, eps=self.eps)
        cum_new = self.cum_prm + delta_layer
        r_cum = rms(cum_new, eps=self.eps)

        ratio_cum = r_cum / cap_cum
        scale_cum = torch.where(ratio_cum < 1e-4, torch.ones_like(ratio_cum), torch.tanh(ratio_cum) / ratio_cum)
        cum_new_capped = cum_new * scale_cum

        delta_eff = cum_new_capped - self.cum_prm
        mask = prm_active_mask.unsqueeze(-1)
        delta_eff = torch.where(mask, delta_eff, torch.zeros_like(delta_eff))

        self.cum_prm = torch.where(mask, cum_new_capped, self.cum_prm)
        return delta_eff


# Share of a window's live slots counted as "the hottest" by SlotUtilizationTracker.
HOT_SLOT_FRACTION = 0.01


class SlotUtilizationTracker:
    """Counts which slots of one memory table shard the Stage-2 PKM addressing hits, to detect slot collapse.

    A hit is one ``(bank, slot)`` address of a PRM-active token that this rank's table shard holds. Counts are
    kept per held slot for the current window and for the whole run, for the banks hit so far only: a bank gets
    its row of counters on its first hit, so the memory follows the banks in use (one wave), not the table.
    Recording runs without autograd on integer ids only, and its temporaries scale with the hits of one forward.

    Ratios are taken over the slots of *live* banks, the held banks hit at least once in the window: a bank
    Stage-1 never routes to says nothing about Stage-2. A warning needs evidence: with fewer than
    ``min_mean_hits_per_slot`` hits per live slot on average, a healthy uniform reader leaves many slots unhit
    by chance (a fraction ``exp(-mean)``), so the window is reported with ``sufficient_evidence=False`` and no
    warning.

    This is a plain object, not a module: its counts are not parameters, buffers or checkpoint state.
    """

    def __init__(
        self,
        dead_slot_warn_threshold: float = 0.5,
        concentration_warn_threshold: float = 0.5,
        min_mean_hits_per_slot: float = 4.0,
    ) -> None:
        self.dead_slot_warn_threshold = dead_slot_warn_threshold
        self.concentration_warn_threshold = concentration_warn_threshold
        self.min_mean_hits_per_slot = min_mean_hits_per_slot
        self.window_forward_calls = 0
        # local bank -> its row of counters, -1 until the bank is first hit
        self._bank_row: torch.Tensor | None = None
        # [banks hit so far, held slots per bank] int64: this window, and the windows before it
        self._window_hits: torch.Tensor | None = None
        self._earlier_hits: torch.Tensor | None = None

    def record(self, hit_bank: torch.Tensor, hit_slot: torch.Tensor, num_banks: int, slots_per_bank: int) -> None:
        """Count hits of local row ``hit_slot[i]`` of local bank ``hit_bank[i]`` in a shard of
        ``num_banks`` x ``slots_per_bank`` held slots."""
        with torch.no_grad():
            device = hit_bank.device
            bank_row = self._bank_row
            if (
                bank_row is None
                or bank_row.numel() != num_banks
                or bank_row.device != device
                or self._window_hits.size(1) != slots_per_bank
            ):
                bank_row = self._bank_row = torch.full((num_banks,), -1, dtype=torch.long, device=device)
                self._window_hits = torch.zeros((0, slots_per_bank), dtype=torch.int64, device=device)
                self._earlier_hits = torch.zeros((0, slots_per_bank), dtype=torch.int64, device=device)
            new_banks = torch.unique(hit_bank[bank_row[hit_bank] < 0])
            if new_banks.numel() > 0:
                first_row = self._window_hits.size(0)
                bank_row[new_banks] = torch.arange(first_row, first_row + new_banks.numel(), device=device)
                new_rows = torch.zeros((new_banks.numel(), slots_per_bank), dtype=torch.int64, device=device)
                self._window_hits = torch.cat([self._window_hits, new_rows])
                self._earlier_hits = torch.cat([self._earlier_hits, new_rows.clone()])
            flat = bank_row[hit_bank] * slots_per_bank + hit_slot
            self._window_hits.view(-1).index_add_(0, flat, torch.ones_like(flat))
            self.window_forward_calls += 1

    def stats(self, reset: bool = False) -> dict:
        """Utilization of the current window; ``reset`` starts a new window (the run totals keep counting)."""
        window = self._window_hits
        if window is None:
            stats = self._stats_of(torch.zeros((0, 1), dtype=torch.int64), torch.zeros((0, 1), dtype=torch.int64))
        else:
            stats = self._stats_of(window, self._earlier_hits + window)
        stats["window_forward_calls"] = self.window_forward_calls
        if reset:
            self.window_forward_calls = 0
            if window is not None:
                self._earlier_hits += window
                window.zero_()
        return stats

    def _stats_of(self, window: torch.Tensor, cumulative: torch.Tensor) -> dict:
        live = window[(window > 0).any(dim=1)]  # [live banks, slots]
        tracked_slots = live.numel()
        total_hits = int(live.sum())
        active_slots = int((live > 0).sum())
        active_ratio = active_slots / tracked_slots if tracked_slots else 0.0
        dead_ratio = 1.0 - active_ratio if tracked_slots else 0.0
        if total_hits:
            hottest = max(1, math.ceil(HOT_SLOT_FRACTION * tracked_slots))
            top_share = float(torch.topk(live.reshape(-1), hottest).values.sum()) / total_hits
        else:
            top_share = 0.0
        sufficient = tracked_slots > 0 and total_hits >= self.min_mean_hits_per_slot * tracked_slots
        collapsed = dead_ratio > self.dead_slot_warn_threshold or top_share > self.concentration_warn_threshold

        ever_live = cumulative[(cumulative > 0).any(dim=1)]
        ever_active_ratio = float((ever_live > 0).sum()) / ever_live.numel() if ever_live.numel() else 0.0
        return {
            "live_banks": live.shape[0],
            "tracked_slots": tracked_slots,
            "active_slots": active_slots,
            "total_hits": total_hits,
            "active_slot_ratio": active_ratio,
            "dead_slot_ratio": dead_ratio,
            "top1pct_hit_share": top_share,
            "sufficient_evidence": sufficient,
            "collapse_warning": bool(sufficient and collapsed),
            "dead_slot_warn_threshold": self.dead_slot_warn_threshold,
            "concentration_warn_threshold": self.concentration_warn_threshold,
            "cumulative_hits": int(ever_live.sum()),
            "cumulative_active_slot_ratio": ever_active_ratio,
        }


class PRMV6Layer(nn.Module):
    """Complete deep MLA mounted PRM-V6 module.

    Integrates:
    - PKMLookaheadReader (Stage-2 Lookahead Delta_L = 2 addressing)
    - PeerSwiGLUMemoryTable (Rank-1 PeerSwiGLU sparse memory)
    - CausalMeanCenterer (causal EMA mean centering)
    - Single-layer 0.50 * RMS soft-capping
    - 12-layer BlockAttnRes cumulative 0.50 * RMS soft-capping
    """

    def __init__(
        self,
        hidden_size: int,
        total_banks: int = 256,
        pkm_heads: int = 8,
        pkm_grid_size: int = 194,
        subkey_dim: int = 32,
        memory_table: PeerSwiGLUMemoryTable | None = None,
        block_cap: BlockAttnResCumulativeCap | None = None,
        block_size: int = 12,
        eps: float = 1e-6,
        init_seed: int = DEFAULT_PRM_INIT_SEED,
        layer_idx: int | None = None,
        track_slot_utilization: bool = True,
        dead_slot_warn_threshold: float = 0.5,
        concentration_warn_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.total_banks = total_banks
        self.pkm_heads = pkm_heads
        self.track_slot_utilization = track_slot_utilization
        self.slot_utilization = SlotUtilizationTracker(
            dead_slot_warn_threshold=dead_slot_warn_threshold,
            concentration_warn_threshold=concentration_warn_threshold,
        )
        self.pkm_grid_size = pkm_grid_size
        self.slots_per_bank = pkm_grid_size * pkm_grid_size

        self.reader = PKMLookaheadReader(
            hidden_size=hidden_size,
            pkm_heads=pkm_heads,
            pkm_grid_size=pkm_grid_size,
            subkey_dim=subkey_dim,
            eps=eps,
            init_seed=init_seed,
            layer_idx=layer_idx,
        )

        if memory_table is None:
            self.memory_table = PeerSwiGLUMemoryTable(
                total_banks=total_banks,
                slots_per_bank=self.slots_per_bank,
                hidden_size=hidden_size,
                init_seed=init_seed,
                layer_idx=layer_idx,
            )
        else:
            self.memory_table = memory_table

        self.centerer = CausalMeanCenterer(hidden_size=hidden_size)
        self.block_cap = (
            block_cap
            if block_cap is not None
            else BlockAttnResCumulativeCap(hidden_size=hidden_size, block_size=block_size)
        )

    def _apply(self, fn, recurse=True):
        gamma_data = self.reader.gamma.data
        super()._apply(fn, recurse)
        gamma = self.reader.gamma
        if gamma.dtype != torch.float32:
            # a dtype cast (.bfloat16(), Float16Module): BF16 has ulp 0.008 at gamma = 1.0, so the gate could not
            # train; keep the float32 values and follow the device only
            gamma.data = gamma_data.to(device=gamma.device)
            if gamma.grad is not None:
                gamma.grad = gamma.grad.to(dtype=torch.float32)
        return self

    def _record_slot_hits(
        self, bank_ids: torch.Tensor, local_slot_ids: torch.Tensor, prm_active_mask: torch.Tensor
    ) -> None:
        """Count the addresses ``[..., K]`` of the PRM-active tokens that this rank's table shard holds.

        A rank sees its own tokens only, and of their addresses the ones in its banks and slot stripe: under
        sharding every rank counts a disjoint sample of the hits, and the per-rank counts add up.
        """
        table = self.memory_table
        with torch.no_grad():
            k = bank_ids.shape[-1]
            active = prm_active_mask.reshape(-1)
            flat_bank = bank_ids.reshape(-1, k)[active].reshape(-1)
            flat_slot = local_slot_ids.reshape(-1, k)[active].reshape(-1)
            _, hit_bank, hit_slot = table._select_local_hits(flat_bank, flat_slot)
            self.slot_utilization.record(
                hit_bank,
                hit_slot,
                num_banks=len(table.local_bank_ids),
                slots_per_bank=table.sharding_layout.num_local_slots(table.slots_per_bank),
            )

    def get_slot_utilization_stats(self, reset: bool = False) -> dict:
        """Stage-2 PKM slot utilization of this layer on this rank since the last reset.

        Keys: ``active_slot_ratio`` (share of the live banks' slots hit at least once), ``dead_slot_ratio``
        (the rest), ``top1pct_hit_share`` (share of all hits taken by the hottest 1% of those slots) and
        ``collapse_warning`` (``dead_slot_ratio > dead_slot_warn_threshold`` or ``top1pct_hit_share >
        concentration_warn_threshold``, once the window holds enough hits to tell; see
        ``SlotUtilizationTracker``), plus the raw counts (``tracked_slots``, ``active_slots``, ``total_hits``,
        ``live_banks``) to add up over ranks, and run totals. ``reset=True`` starts a new window.
        """
        return self.slot_utilization.stats(reset=reset)

    def forward(
        self,
        mlp_input: torch.Tensor,
        h_prev2: torch.Tensor,
        y_mlp: torch.Tensor,
        active_bank_ids: torch.Tensor,
        prm_active_mask: torch.Tensor,
        layer_idx: int,
    ) -> torch.Tensor:
        """Execute forward pass of PRM-V6 layer.

        Args:
            mlp_input: [..., hidden_size] input residual stream to MLP/MoE.
            h_prev2: [..., hidden_size] hidden state from layer l - 2.
            y_mlp: [..., hidden_size] output of MLP/MoE.
            active_bank_ids: [..., 4] Stage-1 active bank IDs.
            prm_active_mask: [...] boolean active mask.
            layer_idx: 0-based layer index.

        Returns:
            delta_prm: [..., hidden_size] PRM-V6 injection delta.
        """
        # 1. Stage-2 PKM addressing from h_{l-2}.detach()
        _, slot_weights, bank_ids_64, local_slot_ids_64 = self.reader(h_prev2=h_prev2, active_bank_ids=active_bank_ids)
        if self.track_slot_utilization and self.training:
            self._record_slot_hits(bank_ids_64, local_slot_ids_64, prm_active_mask)

        # 2. Rank-1 PeerSwiGLU evaluation
        raw = self.memory_table(
            x=mlp_input,
            bank_ids=bank_ids_64,
            local_slot_ids=local_slot_ids_64,
            slot_weights=slot_weights,
        )

        # Steps 3-5 run in float32: in BF16 the cumulative cap's cum_new_capped - cum_prm cancels to a staircase.
        raw = raw.to(torch.float32)
        y_mlp_f32 = y_mlp.to(torch.float32)

        # 3. Causal EMA mean centering with the pre-step mean; this microbatch only adds to the pending statistics
        self.centerer.record_raw_stats(raw, prm_active_mask)
        centered = self.centerer(raw, prm_active_mask)

        # 4. Single-layer 0.50 * RMS soft-capping
        delta_layer = apply_single_layer_softcap(
            centered=centered,
            gamma=self.reader.gamma.to(torch.float32),
            y_mlp=y_mlp_f32,
            prm_active_mask=prm_active_mask,
        )

        # 5. 12-layer BlockAttnRes cumulative soft-capping
        delta_prm = self.block_cap.apply(
            delta_layer=delta_layer,
            backbone_output=y_mlp_f32,
            layer_idx=layer_idx,
            prm_active_mask=prm_active_mask,
        )

        # back to the residual stream's dtype; an exact 0.0 (step 0, inactive tokens) stays 0.0
        return delta_prm.to(dtype=y_mlp.dtype)
