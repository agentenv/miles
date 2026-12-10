import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pkm_lookahead import PKMLookaheadReader


def rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Root-mean-square along the last dimension."""
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)


class BankSlotTable(nn.Module):
    """Holds slot parameters [u_s || v_s] for a single memory bank."""

    def __init__(self, slots_per_bank: int, hidden_size: int) -> None:
        super().__init__()
        self.slots_per_bank = slots_per_bank
        self.hidden_size = hidden_size
        self.u = nn.Parameter(torch.empty(slots_per_bank, hidden_size))
        self.v = nn.Parameter(torch.empty(slots_per_bank, hidden_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.u, mean=0.0, std=1.0 / math.sqrt(self.hidden_size))
        # Critical zero-initialization for v
        self.v.data.zero_()


class PeerSwiGLUMemoryTable(nn.Module):
    """Rank-1 PeerSwiGLU sparse memory table holding [u_s || v_s] slots across all banks.

    CRITICAL INITIALIZATION CONTRACT:
        v_s is strictly zero-initialized (0.0).
        u_s is initialized from Normal(0, 1 / sqrt(H)).
    This ensures step-0 exact identity (max |Delta_logit| == 0.0) while guaranteeing
    non-zero gradients for v_s at step 1.
    """

    def __init__(
        self,
        total_banks: int,
        slots_per_bank: int,
        hidden_size: int,
    ) -> None:
        super().__init__()
        self.total_banks = total_banks
        self.slots_per_bank = slots_per_bank
        self.hidden_size = hidden_size

        self.banks = nn.ModuleList(
            [BankSlotTable(slots_per_bank, hidden_size) for _ in range(total_banks)]
        )

    def reset_parameters(self) -> None:
        for bank in self.banks:
            bank.reset_parameters()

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
        orig_shape = x.shape[:-1]
        k = bank_ids.shape[-1]

        flat_bank = bank_ids.reshape(-1, k)  # [B, K]
        flat_slot = local_slot_ids.reshape(-1, k)  # [B, K]
        flat_x = x.reshape(-1, self.hidden_size)  # [B, H]
        flat_weights = slot_weights.reshape(-1, k)  # [B, K]

        # Stack bank parameters to enable clean vector gathering while preserving
        # per-bank requires_grad state
        stacked_u = torch.stack([bank.u for bank in self.banks], dim=0)  # [M, S, H]
        stacked_v = torch.stack([bank.v for bank in self.banks], dim=0)  # [M, S, H]

        u_gathered = stacked_u[flat_bank, flat_slot]  # [B, K, H]
        v_gathered = stacked_v[flat_bank, flat_slot]  # [B, K, H]

        # Dot product (x . u_s): [B, K]
        dot_product = (flat_x.unsqueeze(1) * u_gathered).sum(dim=-1)
        activation = F.silu(dot_product)  # [B, K]

        # Weighted combination: sum_s w_s * SiLU(x . u_s) * v_s
        weighted_act = flat_weights * activation  # [B, K]
        raw_flat = (weighted_act.unsqueeze(-1) * v_gathered).sum(dim=1)  # [B, H]

        return raw_flat.reshape(*orig_shape, self.hidden_size)


class CausalMeanCenterer(nn.Module):
    """Step-level causal EMA mean centering.

    Uses pre-step ema_mean during forward (strictly causal).
    Updates ema_mean from detached active tokens post-forward via step_ema().
    Inactive tokens [System + Tools] are masked to exact 0.0.
    """

    def __init__(self, hidden_size: int, decay: float = 0.99) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.decay = decay
        self.freeze_ema = False

        self.register_buffer("ema_mean", torch.zeros(hidden_size, dtype=torch.float32))

    def forward(self, raw: torch.Tensor, prm_active_mask: torch.Tensor) -> torch.Tensor:
        """Center raw PRM output using pre-step ema_mean. Inactive tokens produce exact 0.0."""
        centered = raw - self.ema_mean.to(dtype=raw.dtype, device=raw.device)
        mask = prm_active_mask.unsqueeze(-1)
        return torch.where(mask, centered, torch.zeros_like(centered))

    def step_ema(self, raw: torch.Tensor, prm_active_mask: torch.Tensor) -> None:
        """Update EMA mean from detached active tokens."""
        if self.freeze_ema:
            return

        with torch.no_grad():
            active_tokens = raw[prm_active_mask]
            if active_tokens.numel() > 0:
                batch_mean = active_tokens.detach().to(torch.float32).mean(dim=0)
                self.ema_mean.mul_(self.decay).add_(batch_mean, alpha=1.0 - self.decay)

    def reset(self) -> None:
        self.ema_mean.zero_()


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
        scale_cum = torch.where(
            ratio_cum < 1e-4, torch.ones_like(ratio_cum), torch.tanh(ratio_cum) / ratio_cum
        )
        cum_new_capped = cum_new * scale_cum

        delta_eff = cum_new_capped - self.cum_prm
        mask = prm_active_mask.unsqueeze(-1)
        delta_eff = torch.where(mask, delta_eff, torch.zeros_like(delta_eff))

        self.cum_prm = torch.where(mask, cum_new_capped, self.cum_prm)
        return delta_eff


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
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.total_banks = total_banks
        self.pkm_heads = pkm_heads
        self.pkm_grid_size = pkm_grid_size
        self.slots_per_bank = pkm_grid_size * pkm_grid_size

        self.reader = PKMLookaheadReader(
            hidden_size=hidden_size,
            pkm_heads=pkm_heads,
            pkm_grid_size=pkm_grid_size,
            subkey_dim=subkey_dim,
            eps=eps,
        )

        if memory_table is None:
            self.memory_table = PeerSwiGLUMemoryTable(
                total_banks=total_banks,
                slots_per_bank=self.slots_per_bank,
                hidden_size=hidden_size,
            )
        else:
            self.memory_table = memory_table

        self.centerer = CausalMeanCenterer(hidden_size=hidden_size)
        self.block_cap = (
            block_cap
            if block_cap is not None
            else BlockAttnResCumulativeCap(hidden_size=hidden_size, block_size=block_size)
        )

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
        _, slot_weights, bank_ids_64, local_slot_ids_64 = self.reader(
            h_prev2=h_prev2, active_bank_ids=active_bank_ids
        )

        # 2. Rank-1 PeerSwiGLU evaluation
        raw = self.memory_table(
            x=mlp_input,
            bank_ids=bank_ids_64,
            local_slot_ids=local_slot_ids_64,
            slot_weights=slot_weights,
        )

        # 3. Causal EMA mean centering
        centered = self.centerer(raw, prm_active_mask)

        # 4. Single-layer 0.50 * RMS soft-capping
        delta_layer = apply_single_layer_softcap(
            centered=centered,
            gamma=self.reader.gamma,
            y_mlp=y_mlp,
            prm_active_mask=prm_active_mask,
        )

        # 5. 12-layer BlockAttnRes cumulative soft-capping
        delta_prm = self.block_cap.apply(
            delta_layer=delta_layer,
            backbone_output=y_mlp,
            layer_idx=layer_idx,
            prm_active_mask=prm_active_mask,
        )

        return delta_prm
