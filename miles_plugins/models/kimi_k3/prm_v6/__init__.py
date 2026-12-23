"""PreRouteMem-V6 (PRM-V6) sparse memory layer package for Kimi K3.1."""

from .freeze_and_cutoff import (
    IsomorphicKimiK31BlockAttnResModel,
    compute_model_frozen_params_sha256,
    compute_param_sha256,
    compute_pre_attn_sha256,
    compute_sealed_dense_sha256,
    configure_prm_v6_trainable_stage,
)
from .peer_swiglu import (
    BankSlotTable,
    BlockAttnResCumulativeCap,
    CausalMeanCenterer,
    PeerSwiGLUMemoryTable,
    PRMV6Layer,
    apply_single_layer_softcap,
)
from .pkm_lookahead import PKMLookaheadReader, unit_rms
from .quant_int4_g32 import (
    compute_sqnr,
    dequantize_int4_sym_g32,
    export_prm_manifest_and_archive,
    merge_wave_int4_archives,
    normalize_sealed_dense_sha256,
    quantize_int4_sym_g32,
)
from .router_hyb13 import Hyb13Router
from .runtime_context import (
    DEFAULT_PRM_MOUNT_LAYERS,
    PRMMicrobatchContext,
    get_active_prm_context,
    prm_microbatch_context,
    resolve_prm_mount_layers,
)
from .sharding import IntraNodeBankSharder, ShardedRankMemorySlice, get_edp_host_ownership, snake_pair_banks

__all__ = [
    "BankSlotTable",
    "BlockAttnResCumulativeCap",
    "DEFAULT_PRM_MOUNT_LAYERS",
    "CausalMeanCenterer",
    "Hyb13Router",
    "IntraNodeBankSharder",
    "IsomorphicKimiK31BlockAttnResModel",
    "PKMLookaheadReader",
    "PRMMicrobatchContext",
    "PRMV6Layer",
    "PeerSwiGLUMemoryTable",
    "ShardedRankMemorySlice",
    "apply_single_layer_softcap",
    "compute_model_frozen_params_sha256",
    "compute_param_sha256",
    "compute_pre_attn_sha256",
    "compute_sealed_dense_sha256",
    "compute_sqnr",
    "configure_prm_v6_trainable_stage",
    "dequantize_int4_sym_g32",
    "export_prm_manifest_and_archive",
    "get_active_prm_context",
    "get_edp_host_ownership",
    "merge_wave_int4_archives",
    "normalize_sealed_dense_sha256",
    "prm_microbatch_context",
    "quantize_int4_sym_g32",
    "resolve_prm_mount_layers",
    "snake_pair_banks",
    "unit_rms",
]
