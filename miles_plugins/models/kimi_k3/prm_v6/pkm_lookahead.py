import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from miles_plugins.models.kimi_k3.prm_v6.init_rng import (
    DEFAULT_PRM_INIT_SEED,
    SHARED_TABLE_LAYER,
    fill_normal_,
    fill_xavier_uniform_,
    prm_init_generator,
)


def unit_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize input tensor along the last dimension by its root-mean-square."""
    return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)


class PKMLookaheadReader(nn.Module):
    """Stage-2 Lookahead Delta_L = 2 addressing module.

    Extracts addressing queries from h_{l-2}.detach() (strictly detached so zero
    gradients flow back into earlier layers) and performs 8-head Product-Key Memory (PKM)
    search over a 2D product key grid, activating top-2 product keys per head within
    each of the 4 active banks (total K = 64 slots per token per layer).

    The parameters are drawn from the generator of ``(init_seed, layer_idx, "reader")``, never from the default
    RNG: every TP / DP / EP rank builds the same Reader for a mounted layer, whatever else it built before it (a
    sparse table stripe of another size, say).
    """

    def __init__(
        self,
        hidden_size: int,
        pkm_heads: int = 8,
        pkm_grid_size: int = 194,
        subkey_dim: int = 32,
        eps: float = 1e-6,
        init_seed: int = DEFAULT_PRM_INIT_SEED,
        layer_idx: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.pkm_heads = pkm_heads
        self.pkm_grid_size = pkm_grid_size
        self.slots_per_bank = pkm_grid_size * pkm_grid_size
        self.subkey_dim = subkey_dim
        self.eps = eps
        self._init_key = (init_seed, SHARED_TABLE_LAYER if layer_idx is None else layer_idx, "reader")

        query_dim = pkm_heads * 2 * subkey_dim
        # skip_init: nn.Linear's own kaiming init would draw from the default RNG
        self.q_proj = torch.nn.utils.skip_init(
            nn.Linear, hidden_size, query_dim, bias=False, device=torch.empty(0).device
        )
        self.q_ln = nn.RMSNorm(query_dim, eps=eps)

        # 2D Product keys [pkm_heads, pkm_grid_size, subkey_dim]
        self.k1 = nn.Parameter(torch.empty(pkm_heads, pkm_grid_size, subkey_dim))
        self.k2 = nn.Parameter(torch.empty(pkm_heads, pkm_grid_size, subkey_dim))

        # Scalar layer gate initialized to 1.0
        self.gamma = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        generator = prm_init_generator(*self._init_key)
        fill_xavier_uniform_(self.q_proj.weight, generator)
        fill_normal_(self.k1, std=1.0 / math.sqrt(self.subkey_dim), generator=generator)
        fill_normal_(self.k2, std=1.0 / math.sqrt(self.subkey_dim), generator=generator)
        self.q_ln.reset_parameters()
        self.gamma.data.fill_(1.0)

    def forward(
        self,
        h_prev2: torch.Tensor,
        active_bank_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute top-2 product keys per head across the 4 active banks.

        Args:
            h_prev2: [..., hidden_size] hidden state from 2 layers prior.
            active_bank_ids: [..., 4] top-4 active bank indices for each token.

        Returns:
            global_slot_ids: [..., 64] global slot index in [0, total_banks * slots_per_bank).
            slot_weights: [..., 64] softmax-normalized routing weights.
            bank_ids_64: [..., 64] bank index for each of the 64 slots.
            local_slot_ids_64: [..., 64] local slot index within each bank.
        """
        # Strictly detach h_prev2 so zero addressing gradients flow back
        h_detached = h_prev2.detach()
        h_norm = unit_rms(h_detached, eps=self.eps)

        q = self.q_proj(h_norm)
        q = self.q_ln(q)

        # Reshape to [..., pkm_heads, 2, subkey_dim]
        orig_shape = q.shape[:-1]
        q = q.view(*orig_shape, self.pkm_heads, 2, self.subkey_dim)
        q1 = q[..., 0, :]  # [..., pkm_heads, subkey_dim]
        q2 = q[..., 1, :]  # [..., pkm_heads, subkey_dim]

        # Dot product with product subkeys: [..., pkm_heads, pkm_grid_size]
        scores1 = torch.einsum("...hd,hgd->...hg", q1, self.k1)
        scores2 = torch.einsum("...hd,hgd->...hg", q2, self.k2)

        # Top subkeys for Cartesian product
        top_sub = min(8, self.pkm_grid_size)
        top1_vals, top1_idx = torch.topk(scores1, k=top_sub, dim=-1)
        top2_vals, top2_idx = torch.topk(scores2, k=top_sub, dim=-1)

        # Sum grid of shape [..., pkm_heads, top_sub, top_sub]
        grid_scores = top1_vals.unsqueeze(-1) + top2_vals.unsqueeze(-2)
        grid_flat = grid_scores.flatten(-2)

        # Select top-2 product keys per head: [..., pkm_heads, 2]
        top2_scores, top2_flat = torch.topk(grid_flat, k=2, dim=-1)

        row_idx = torch.div(top2_flat, top_sub, rounding_mode="floor")
        col_idx = top2_flat % top_sub

        i = top1_idx.gather(-1, row_idx)
        j = top2_idx.gather(-1, col_idx)

        local_slot_ids = i * self.pkm_grid_size + j  # [..., pkm_heads, 2]
        local_slot_ids = local_slot_ids.flatten(-2)  # [..., 16]
        local_scores = top2_scores.flatten(-2)  # [..., 16]

        # Expand across the active banks: num_banks * slots_per_head_pass (default 4 * 16 = 64 slots)
        num_banks = active_bank_ids.shape[-1]
        num_slots_per_head_pass = local_slot_ids.shape[-1]
        bank_expanded = active_bank_ids.unsqueeze(-1).expand(*orig_shape, num_banks, num_slots_per_head_pass)
        slot_expanded = local_slot_ids.unsqueeze(-2).expand(*orig_shape, num_banks, num_slots_per_head_pass)
        scores_expanded = local_scores.unsqueeze(-2).expand(*orig_shape, num_banks, num_slots_per_head_pass)

        total_active_slots = num_banks * num_slots_per_head_pass
        bank_ids_k = bank_expanded.reshape(*orig_shape, total_active_slots)
        local_slot_ids_k = slot_expanded.reshape(*orig_shape, total_active_slots)
        scores_k = scores_expanded.reshape(*orig_shape, total_active_slots)

        # Normalize across all active slots using softmax
        slot_weights = F.softmax(scores_k, dim=-1)

        global_slot_ids = bank_ids_k * self.slots_per_bank + local_slot_ids_k
        return global_slot_ids, slot_weights, bank_ids_k, local_slot_ids_k
