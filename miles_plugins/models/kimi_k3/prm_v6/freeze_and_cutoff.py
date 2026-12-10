import hashlib
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .peer_swiglu import BlockAttnResCumulativeCap, PeerSwiGLUMemoryTable, PRMV6Layer
from .pkm_lookahead import PKMLookaheadReader


def compute_param_sha256(param: torch.Tensor) -> str:
    """Compute deterministic SHA-256 hex digest of a tensor's data bytes."""
    data = param.detach().cpu().contiguous()
    return hashlib.sha256(data.numpy().tobytes()).hexdigest()


def compute_model_frozen_params_sha256(model: nn.Module) -> dict[str, str]:
    """Compute SHA-256 hex digests for all currently frozen parameters."""
    hashes: dict[str, str] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            hashes[name] = compute_param_sha256(param)
    return hashes


def configure_prm_v6_trainable_stage(
    model: nn.Module,
    stage: str,
    active_bank_ids: Sequence[int] | torch.Tensor | None = None,
    freeze_mem_dense_opd: bool = False,
) -> None:
    """Configure trainable parameter subsets for PRM-V6 training stages.

    Supported stages:
        'fill':
            Only active wave banks + dense PRM Reader trainable.
            100% of backbone frozen.
        'wave1_polish':
            Active wave banks + dense PRM Reader trainable.
            pre_attn (attention + input layernorm) unfreezes ONLY on mounted PRM layers.
            All other MoE, KDA, other MLA, BlockAttnRes projections, and head frozen.
        'wave2_4_cpt':
            Permanently freezes pre_attn and non-wave banks.
            Only active wave banks + dense PRM Reader trainable.
        'wave1_opd':
            Mounted PRM pre_attn trainable, active wave banks trainable.
            Dense reader trainable unless freeze_mem_dense_opd is True.
        'wave2_4_opd':
            pre_attn frozen, active wave banks trainable.
            Dense reader trainable unless freeze_mem_dense_opd is True.
    """
    valid_stages = {"fill", "wave1_polish", "wave2_4_cpt", "wave1_opd", "wave2_4_opd"}
    if stage not in valid_stages:
        raise ValueError(f"Unknown PRM-V6 training stage '{stage}'. Expected one of {valid_stages}")

    # 1. Start by freezing 100% of parameters
    for param in model.parameters():
        param.requires_grad = False

    # Convert active_bank_ids to set of ints if given
    active_set: set[int] | None = None
    if active_bank_ids is not None:
        if isinstance(active_bank_ids, torch.Tensor):
            active_set = set(active_bank_ids.detach().cpu().view(-1).tolist())
        else:
            active_set = set(active_bank_ids)

    # 2. Configure PRM-V6 modules
    dense_reader_trainable = stage in {"fill", "wave1_polish", "wave2_4_cpt"} or (
        (stage in {"wave1_opd", "wave2_4_opd"}) and not freeze_mem_dense_opd
    )

    for module in model.modules():
        if isinstance(module, PKMLookaheadReader) and dense_reader_trainable:
            for param in module.parameters():
                param.requires_grad = True

        elif isinstance(module, PeerSwiGLUMemoryTable):
            for bank_idx, bank_table in enumerate(module.banks):
                is_active = active_set is None or (bank_idx in active_set)
                bank_table.u.requires_grad = is_active
                bank_table.v.requires_grad = is_active

    # 3. Configure pre_attn unfreezing for wave1_polish and wave1_opd
    unfreeze_pre_attn = stage in {"wave1_polish", "wave1_opd"}
    if unfreeze_pre_attn:
        # Unfreeze ONLY on mounted PRM layers
        # Check layers that have an active PRMV6Layer attached
        for module in model.modules():
            # In IsomorphicKimiK31BlockAttnResModel or Megatron TransformerLayer
            if (
                getattr(module, "prm_module", None) is not None
            ):  # config-access-exempt: generic nn.Module traversal inspects optional mounted prm_module
                self_attn = getattr(
                    module, "self_attention", None
                )  # config-access-exempt: layer implementations expose optional self_attention submodule
                if self_attn is not None:
                    for param in self_attn.parameters():
                        param.requires_grad = True
                in_ln = getattr(
                    module, "input_layernorm", None
                )  # config-access-exempt: layer implementations expose optional input_layernorm submodule
                if in_ln is not None:
                    for param in in_ln.parameters():
                        param.requires_grad = True


class IsomorphicLayer(nn.Module):
    """A single isomorphic K3.1 layer featuring BlockAttnRes and optional PRM-V6 mounting."""

    def __init__(
        self,
        layer_idx: int,
        hidden_size: int,
        is_prm_mounted: bool,
        total_banks: int = 8,
        pkm_heads: int = 2,
        pkm_grid_size: int = 8,
        block_size: int = 2,
        shared_memory_table: PeerSwiGLUMemoryTable | None = None,
        shared_block_cap: BlockAttnResCumulativeCap | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.is_prm_mounted = is_prm_mounted
        self.block_size = block_size

        self.input_layernorm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.self_attention = nn.Linear(hidden_size, hidden_size, bias=False)
        self.self_attention_res_norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.self_attention_res_proj = nn.Linear(hidden_size, 1, bias=False)

        self.pre_mlp_layernorm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size * 2, hidden_size, bias=False),
        )
        self.mlp_res_norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.mlp_res_proj = nn.Linear(hidden_size, 1, bias=False)

        if is_prm_mounted:
            self.prm_module: PRMV6Layer | None = PRMV6Layer(
                hidden_size=hidden_size,
                total_banks=total_banks,
                pkm_heads=pkm_heads,
                pkm_grid_size=pkm_grid_size,
                memory_table=shared_memory_table,
                block_cap=shared_block_cap,
                block_size=block_size,
            )
        else:
            self.prm_module = None
        self.prm_enabled = True

    def _aggregate(
        self,
        prefix_sum: torch.Tensor,
        block_residual: torch.Tensor,
        norm_mod: nn.Module,
        proj_mod: nn.Module,
    ) -> torch.Tensor:
        """Attention-residual aggregation."""
        if block_residual.shape[-2] == 0:
            return prefix_sum

        # Concatenate prefix_sum with historical block snapshots
        candidates = torch.cat([prefix_sum.unsqueeze(-2), block_residual], dim=-2)
        scores = proj_mod(norm_mod(candidates)).squeeze(-1)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        return (candidates * weights).sum(dim=-2)

    def forward(
        self,
        prefix_sum: torch.Tensor,
        block_residual: torch.Tensor,
        h_prev2: torch.Tensor,
        active_bank_ids: torch.Tensor,
        prm_active_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        is_block_write = self.layer_idx % self.block_size == 0

        # 1. Attention input aggregation
        attn_in = self._aggregate(
            prefix_sum, block_residual, self.self_attention_res_norm, self.self_attention_res_proj
        )
        attn_in = self.input_layernorm(attn_in)

        if is_block_write:
            block_residual = torch.cat([block_residual, prefix_sum.unsqueeze(-2)], dim=-2)

        # 2. Self-attention
        attn_out = self.self_attention(attn_in)
        prefix_sum = attn_out if is_block_write else prefix_sum + attn_out

        # 3. MLP input aggregation
        mlp_in = self._aggregate(prefix_sum, block_residual, self.mlp_res_norm, self.mlp_res_proj)
        mlp_in = self.pre_mlp_layernorm(mlp_in)
        y_mlp = self.mlp(mlp_in)

        # 4. Optional PRM-V6 injection right after mlp_output and right before prefix_sum
        if self.prm_module is not None and self.prm_enabled:
            delta_prm = self.prm_module(
                mlp_input=mlp_in,
                h_prev2=h_prev2,
                y_mlp=y_mlp,
                active_bank_ids=active_bank_ids,
                prm_active_mask=prm_active_mask,
                layer_idx=self.layer_idx,
            )
            prefix_sum = prefix_sum + y_mlp + delta_prm
        else:
            prefix_sum = prefix_sum + y_mlp

        return prefix_sum, block_residual


class IsomorphicKimiK31BlockAttnResModel(nn.Module):
    """Pure-PyTorch isomorphic K3.1 model helper for fast CPU unit testing.

    Shares the exact BlockAttnRes residual mechanics, PRM-V6 deep MLA mounting, and
    L0..cutoff-1 torch.no_grad() zero-activation boundary cutoff.
    """

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 4,
        cutoff_layer: int = 2,
        prm_mount_layers: Sequence[int] = (2, 3),
        attn_res_block_size: int = 2,
        total_banks: int = 8,
        pkm_heads: int = 2,
        pkm_grid_size: int = 8,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cutoff_layer = cutoff_layer
        self.prm_mount_layers = tuple(prm_mount_layers)
        self.attn_res_block_size = attn_res_block_size
        self.total_banks = total_banks

        # Shared sparse memory bank table and 12-layer cumulative cap across mounted layers
        self.shared_memory_table = PeerSwiGLUMemoryTable(
            total_banks=total_banks,
            slots_per_bank=pkm_grid_size * pkm_grid_size,
            hidden_size=hidden_size,
        )
        self.shared_block_cap = BlockAttnResCumulativeCap(
            hidden_size=hidden_size,
            block_size=attn_res_block_size,
        )

        self.layers = nn.ModuleList(
            [
                IsomorphicLayer(
                    layer_idx=layer_idx,
                    hidden_size=hidden_size,
                    is_prm_mounted=(layer_idx in self.prm_mount_layers),
                    total_banks=total_banks,
                    pkm_heads=pkm_heads,
                    pkm_grid_size=pkm_grid_size,
                    block_size=attn_res_block_size,
                    shared_memory_table=self.shared_memory_table,
                    shared_block_cap=self.shared_block_cap,
                )
                for layer_idx in range(num_layers)
            ]
        )
        self._prm_enabled = True

    @property
    def prm_enabled(self) -> bool:
        return self._prm_enabled

    @prm_enabled.setter
    def prm_enabled(self, val: bool) -> None:
        self._prm_enabled = bool(val)
        for layer in self.layers:
            layer.prm_enabled = bool(val)

    def set_prm_enabled(self, enabled: bool) -> None:
        self.prm_enabled = bool(enabled)

    def forward(
        self,
        hidden_states: torch.Tensor,
        active_bank_ids: torch.Tensor,
        prm_active_mask: torch.Tensor,
        use_cutoff: bool = True,
    ) -> torch.Tensor:
        """Forward pass with opt-in L0..cutoff-1 zero-activation cutoff.

        When use_cutoff is True:
            Layers 0..cutoff_layer-1 execute under torch.no_grad() storing zero activations.
            Only 4 tensors pass across the boundary:
                1) prefix_sum_cutoff.detach().requires_grad_(True)
                2) block_residual_cutoff.detach()
                3) h_{cutoff-2}.detach()
                4) stage1_bank_ids and prm_active_mask
            Layers cutoff_layer..num_layers-1 execute under normal autograd.
        """
        prefix_sum = hidden_states
        block_residual = hidden_states.new_empty(*hidden_states.shape[:-1], 0, hidden_states.shape[-1])

        h_history: list[torch.Tensor] = []

        if use_cutoff and self.cutoff_layer > 0:
            # 1. Early layers under torch.no_grad()
            with torch.no_grad():
                for layer_idx in range(self.cutoff_layer):
                    h_prev2 = h_history[layer_idx - 2].detach() if layer_idx >= 2 else torch.zeros_like(hidden_states)
                    prefix_sum, block_residual = self.layers[layer_idx](
                        prefix_sum=prefix_sum,
                        block_residual=block_residual,
                        h_prev2=h_prev2,
                        active_bank_ids=active_bank_ids,
                        prm_active_mask=prm_active_mask,
                    )
                    h_history.append(prefix_sum)

            # 2. Boundary cutoff: Detach prefix_sum and require grad if autograd enabled
            if torch.is_grad_enabled():
                prefix_sum = prefix_sum.detach().requires_grad_(True)
            else:
                prefix_sum = prefix_sum.detach()
            block_residual = block_residual.detach()

            # 3. Deep layers under active autograd
            for layer_idx in range(self.cutoff_layer, self.num_layers):
                h_prev2 = h_history[layer_idx - 2].detach() if layer_idx >= 2 else torch.zeros_like(hidden_states)
                prefix_sum, block_residual = self.layers[layer_idx](
                    prefix_sum=prefix_sum,
                    block_residual=block_residual,
                    h_prev2=h_prev2,
                    active_bank_ids=active_bank_ids,
                    prm_active_mask=prm_active_mask,
                )
                h_history.append(prefix_sum)

        else:
            # Full graph without cutoff
            for layer_idx in range(self.num_layers):
                h_prev2 = h_history[layer_idx - 2].detach() if layer_idx >= 2 else torch.zeros_like(hidden_states)
                prefix_sum, block_residual = self.layers[layer_idx](
                    prefix_sum=prefix_sum,
                    block_residual=block_residual,
                    h_prev2=h_prev2,
                    active_bank_ids=active_bank_ids,
                    prm_active_mask=prm_active_mask,
                )
                h_history.append(prefix_sum)

        return prefix_sum
