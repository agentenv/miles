import hashlib
import re
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .peer_swiglu import BlockAttnResCumulativeCap, CausalMeanCenterer, PeerSwiGLUMemoryTable, PRMV6Layer
from .pkm_lookahead import PKMLookaheadReader
from .quant_int4_g32 import normalize_sealed_dense_sha256  # noqa: F401  (re-exported: the seal's one normalizer)

OPD_STAGES = frozenset({"wave1_opd", "wave2_4_opd"})
PRE_ATTN_UNFROZEN_STAGES = frozenset({"wave1_polish", "wave1_opd"})
# The dense Reader (q_proj / q_ln / k1 / k2 / gamma) trains and the CausalMeanCenterer EMA moves only while
# Wave 1 fills and polishes. Wave 1 OPD and every later wave run on the sealed Reader and EMA.
READER_EMA_TRAINABLE_STAGES = frozenset({"fill", "wave1_polish"})
VALID_STAGES = frozenset({"fill", "wave1_polish", "wave2_4_cpt"}) | OPD_STAGES

# Transformer layer module path: real Megatron GPTModel ("decoder.layers.{l}") under any number of
# wrappers (DDP: "module.decoder.layers.{l}", DDP + Float16Module: "module.module.decoder.layers.{l}")
# or the isomorphic test model ("layers.{l}"). Anchored on both ends so nested "...layers.N" lists
# inside a layer (e.g. expert stacks) never match.
_LAYER_MODULE_RE = re.compile(r"^(?:module\.)*(?:decoder\.)?layers\.(\d+)$")
# Leading wrapper prefixes; stripped from pre_attn digest keys so a seal does not depend on the wrapping.
_WRAPPER_PREFIX_RE = re.compile(r"^(?:module\.)+")
# Direct children of a layer that make up pre_attn. "self_attention_res_*" (BlockAttnRes) is not pre_attn.
_PRE_ATTN_CHILDREN = ("self_attention", "input_layernorm", "pre_attn")
# The DSA Indexer lives under self_attention ("self_attention.indexer.*") but is not pre_attn: it is never
# unfrozen, never given to an optimizer and never part of a seal.
_DSA_INDEXER_NAME_FRAGMENT = "indexer"


def compute_param_sha256(param: torch.Tensor) -> str:
    """Compute deterministic SHA-256 hex digest of a tensor's data bytes."""
    data = param.detach().cpu().contiguous()
    # Hash the raw storage bytes: numpy has no bfloat16, which is what real Megatron params use.
    return hashlib.sha256(data.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def compute_model_frozen_params_sha256(model: nn.Module) -> dict[str, str]:
    """Compute SHA-256 hex digests for all currently frozen parameters."""
    hashes: dict[str, str] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            hashes[name] = compute_param_sha256(param)
    return hashes


def iter_transformer_layers(model: nn.Module) -> list[tuple[int, str, nn.Module]]:
    """List (global_layer_idx, module_path, layer) for every transformer layer of the model.

    Megatron layers carry a 1-based global ``layer_number`` (the ModuleList position is only the
    stage-local index when PP > 1); layers without it use their ModuleList position.
    """
    layers: list[tuple[int, str, nn.Module]] = []
    for path, module in model.named_modules():
        match = _LAYER_MODULE_RE.match(path)
        if match is None:
            continue
        layer_number = getattr(
            module, "layer_number", None
        )  # config-access-exempt: Megatron TransformerLayer has layer_number, the isomorphic test layer does not
        layer_idx = int(match.group(1)) if layer_number is None else int(layer_number) - 1
        layers.append((layer_idx, path, module))
    return layers


def _has_prm_module(layer: nn.Module) -> bool:
    return (
        getattr(layer, "prm_module", None) is not None
    )  # config-access-exempt: generic nn.Module traversal inspects optional mounted prm_module


def resolve_prm_mounted_layers(
    model: nn.Module,
    mount_layers: Sequence[int] | None = None,
) -> list[tuple[int, str, nn.Module]]:
    """Resolve the mounted PRM layers of this model (on this rank).

    With ``mount_layers`` None, every layer that carries a ``prm_module`` is mounted. An explicit
    ``mount_layers`` (93L / 16L / 4L layouts) selects exactly those global layer indices; a listed
    layer that is present but has no ``prm_module`` is a configuration error. Listed layers absent
    from the model are tolerated only when the model holds a strict subset of the layers (PP > 1).
    """
    layers = iter_transformer_layers(model)
    if mount_layers is None:
        return [entry for entry in layers if _has_prm_module(entry[2])]

    wanted = {int(layer_idx) for layer_idx in mount_layers}
    selected = [entry for entry in layers if entry[0] in wanted]
    unmounted = sorted(entry[0] for entry in selected if not _has_prm_module(entry[2]))
    if unmounted:
        raise ValueError(f"mount_layers {unmounted} have no prm_module mounted in the model")
    if not selected:
        raise ValueError(f"None of mount_layers {sorted(wanted)} exist in the model")
    return selected


def _resolve_required_prm_mounted_layers(
    model: nn.Module,
    mount_layers: Sequence[int] | None,
) -> list[tuple[int, str, nn.Module]]:
    """:func:`resolve_prm_mounted_layers`, but auto-discovery that finds no mounted layer is an error.

    Freezing or sealing over an empty layer list would be a silent no-op (no pre_attn unfrozen, an
    empty digest map that every later seal check passes), so it is rejected here.
    """
    mounted = resolve_prm_mounted_layers(model, mount_layers)
    if not mounted:
        raise ValueError(
            "No PRM-mounted transformer layer found in the model (mount_layers=None): no module path matches "
            "'[module.]*[decoder.]layers.N' with a prm_module"
        )
    return mounted


def is_dsa_indexer_param_name(name: str) -> bool:
    """Whether a dotted parameter name has a path segment that names the DSA Indexer."""
    return any(_DSA_INDEXER_NAME_FRAGMENT in segment.lower() for segment in name.split("."))


def _pre_attn_named_parameters(layer_path: str, layer: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """The pre_attn parameters of one layer, without the DSA Indexer.

    This is the one owner of "which parameters are pre_attn": the stage freeze, the optimizer groups and the
    seals all read it, so the Indexer is excluded from all of them at once.
    """
    named: list[tuple[str, nn.Parameter]] = []
    for child_name in _PRE_ATTN_CHILDREN:
        child = getattr(
            layer, child_name, None
        )  # config-access-exempt: layer implementations expose optional pre_attn submodules
        if isinstance(child, nn.Module):
            named.extend(
                (f"{layer_path}.{child_name}.{name}", param)
                for name, param in child.named_parameters()
                if not is_dsa_indexer_param_name(f"{child_name}.{name}")
            )
    return named


def _reader_and_ema_named_tensors(layer_path: str, layer: nn.Module) -> list[tuple[str, torch.Tensor]]:
    """The dense Reader parameters and the CausalMeanCenterer ``ema_mean`` buffer of one mounted layer."""
    prm_module = layer.prm_module
    named: list[tuple[str, torch.Tensor]] = []
    has_reader = has_centerer = False
    for sub_path, module in prm_module.named_modules():
        module_path = f"{layer_path}.prm_module.{sub_path}" if sub_path else f"{layer_path}.prm_module"
        if isinstance(module, PKMLookaheadReader):
            has_reader = True
            named.extend((f"{module_path}.{name}", param) for name, param in module.named_parameters())
        elif isinstance(module, CausalMeanCenterer):
            has_centerer = True
            named.append((f"{module_path}.ema_mean", module.ema_mean))
    if not (has_reader and has_centerer):
        raise ValueError(
            f"Mounted layer '{layer_path}' has no PKMLookaheadReader or no CausalMeanCenterer under prm_module: "
            "its dense state cannot be sealed"
        )
    return named


def _add_canonical_digests(hashes: dict[str, str], named: list[tuple[str, torch.Tensor]]) -> None:
    for name, tensor in named:
        canonical_name = _WRAPPER_PREFIX_RE.sub("", name)
        if canonical_name in hashes:
            raise ValueError(f"sealed parameter '{canonical_name}' is reachable through two wrapper paths")
        hashes[canonical_name] = compute_param_sha256(tensor)


def compute_pre_attn_sha256(model: nn.Module, mount_layers: Sequence[int] | None = None) -> dict[str, str]:
    """SHA-256 digests of the pre_attn (self_attention + input_layernorm) parameters on mounted layers.

    The DSA Indexer (``self_attention.indexer.*``) is not pre_attn and is left out. This is the pre_attn part
    of :func:`compute_sealed_dense_sha256`, which is the seal Waves 2-4 and the Stage 5 merge check.

    Keys are the ``named_parameters`` paths without leading ``module.`` wrapper prefixes, e.g.
    ``decoder.layers.27.self_attention.q_a_proj.weight`` on a real Megatron GPTModel (bare, DDP-wrapped
    or DDP + Float16Module-wrapped alike) or ``layers.2.self_attention.weight`` on the isomorphic test
    model, so the same underlying model seals to the same map however it is wrapped.

    Raises ValueError when ``mount_layers`` is None and the model has no mounted layer: an empty seal
    would pass every later verification.
    """
    hashes: dict[str, str] = {}
    for _, layer_path, layer in _resolve_required_prm_mounted_layers(model, mount_layers):
        _add_canonical_digests(hashes, _pre_attn_named_parameters(layer_path, layer))
    return hashes


def compute_sealed_dense_sha256(model: nn.Module, mount_layers: Sequence[int] | None = None) -> dict[str, str]:
    """Per-parameter SHA-256 digests of the whole dense state Wave 1 seals, sorted by canonical name.

    Covers, on every mounted layer: pre_attn (without the DSA Indexer), every PKMLookaheadReader parameter
    (``q_proj`` / ``q_ln`` / ``k1`` / ``k2`` / ``gamma``) and the CausalMeanCenterer ``ema_mean`` buffer. Keys
    follow :func:`compute_pre_attn_sha256` (no leading ``module.`` wrapper prefixes), e.g.
    ``decoder.layers.27.prm_module.reader.k1`` and ``decoder.layers.27.prm_module.centerer.ema_mean``.
    ``normalize_sealed_dense_sha256`` turns the map into the one digest a manifest comparison uses.

    Raises ValueError when no layer is mounted or a mounted layer has no Reader or no centerer.
    """
    hashes: dict[str, str] = {}
    for _, layer_path, layer in _resolve_required_prm_mounted_layers(model, mount_layers):
        _add_canonical_digests(hashes, _pre_attn_named_parameters(layer_path, layer))
        _add_canonical_digests(hashes, _reader_and_ema_named_tensors(layer_path, layer))
    return dict(sorted(hashes.items()))


def _to_bank_set(active_banks: Sequence[int] | torch.Tensor | None) -> set[int] | None:
    if active_banks is None:
        return None
    if isinstance(active_banks, torch.Tensor):
        return {int(bank_id) for bank_id in active_banks.detach().cpu().view(-1).tolist()}
    return {int(bank_id) for bank_id in active_banks}


def apply_prm_stage_freeze(
    model: nn.Module,
    stage: str,
    mount_layers: Sequence[int] | None = None,
    active_banks: Sequence[int] | torch.Tensor | None = None,
    freeze_mem_dense_opd: bool = False,
) -> None:
    """Configure trainable parameter subsets for PRM-V6 training stages.

    Supported stages (the active wave banks are trainable in all of them; everything not listed is frozen):
        'fill' (Wave 1 Fill):
            + dense PRM Reader, CausalMeanCenterer EMA moves. pre_attn and 100% of the backbone frozen.
        'wave1_polish':
            + dense PRM Reader, EMA moves, pre_attn (attention + input layernorm) on mounted PRM layers only.
            All other MoE, KDA, other MLA, BlockAttnRes projections, and head frozen.
        'wave1_opd':
            + pre_attn on mounted PRM layers. Dense Reader and EMA frozen.
        'wave2_4_cpt', 'wave2_4_opd':
            Nothing else: pre_attn, the dense Reader (q_proj / q_ln / k1 / k2 / gamma) and the EMA are the
            sealed Wave-1 state (see compute_sealed_dense_sha256) and stay frozen for good.

    The DSA Indexer (``self_attention.indexer.*``) is not pre_attn and is frozen in every stage.
    ``freeze_ema`` is set on every CausalMeanCenterer in every stage: False where the EMA moves, True elsewhere.

    Args:
        mount_layers: global 0-based mounted layer indices; None means every layer with a prm_module
            (ValueError when there is none, checked before any requires_grad is touched).
        active_banks: bank IDs trained in the current wave; None means all banks.
        freeze_mem_dense_opd: no effect, kept for existing callers: the Reader is frozen in both OPD stages.
    """
    if stage not in VALID_STAGES:
        raise ValueError(f"Unknown PRM-V6 training stage '{stage}'. Expected one of {sorted(VALID_STAGES)}")

    active_set = _to_bank_set(active_banks)
    mounted = _resolve_required_prm_mounted_layers(model, mount_layers)

    # 1. Start by freezing 100% of parameters
    for param in model.parameters():
        param.requires_grad = False

    # 2. Configure PRM-V6 modules
    reader_ema_trainable = stage in READER_EMA_TRAINABLE_STAGES

    for module in model.modules():
        if isinstance(module, PKMLookaheadReader):
            if reader_ema_trainable:
                for param in module.parameters():
                    param.requires_grad = True
        elif isinstance(module, PeerSwiGLUMemoryTable):
            if active_set is not None:
                unknown = sorted(bank_id for bank_id in active_set if not 0 <= bank_id < module.total_banks)
                if unknown:
                    raise ValueError(f"active_banks {unknown} out of range for a {module.total_banks}-bank table")
            # A rank-sharded table holds only some banks: banks[i] is then global bank local_bank_ids[i].
            held_bank_ids = getattr(
                module, "local_bank_ids", range(len(module.banks))
            )  # config-access-exempt: only rank-sharded tables declare local_bank_ids
            for bank_id, bank_table in zip(held_bank_ids, module.banks, strict=True):
                is_active = active_set is None or (bank_id in active_set)
                bank_table.u.requires_grad = is_active
                bank_table.v.requires_grad = is_active
        elif isinstance(module, CausalMeanCenterer):
            module.freeze_ema = not reader_ema_trainable

    # 3. Unfreeze pre_attn ONLY on mounted PRM layers for wave1_polish and wave1_opd
    if stage in PRE_ATTN_UNFROZEN_STAGES:
        for _, layer_path, layer in mounted:
            for _, param in _pre_attn_named_parameters(layer_path, layer):
                param.requires_grad = True


def configure_prm_v6_trainable_stage(
    model: nn.Module,
    stage: str,
    active_bank_ids: Sequence[int] | torch.Tensor | None = None,
    freeze_mem_dense_opd: bool = False,
    mount_layers: Sequence[int] | None = None,
) -> None:
    """Established entry point of :func:`apply_prm_stage_freeze` (same stages and semantics)."""
    apply_prm_stage_freeze(
        model,
        stage=stage,
        mount_layers=mount_layers,
        active_banks=active_bank_ids,
        freeze_mem_dense_opd=freeze_mem_dense_opd,
    )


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
                layer_idx=layer_idx,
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
