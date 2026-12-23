import copy
import logging
import os

import torch
import torch.distributed as dist
import torch.nn as nn
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TEDotProductAttention,
    TELinear,
    TERowParallelLinear,
)
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_layer import TransformerLayer, get_transformer_layer_offset

from miles.backends.megatron_utils.megatron_to_hf.linear_attn_layout import LinearAttnHeads
from miles_plugins.models.kimi_k3.ops import KimiRMSNorm, attn_res_aggregate
from miles_plugins.models.kimi_k3.pipeline import bank_num_rows, pack_stage_boundary, unpack_stage_boundary
from miles_plugins.models.kimi_k3.prm_v6.init_rng import DEFAULT_PRM_INIT_SEED
from miles_plugins.models.kimi_k3.prm_v6.runtime_context import (
    PRMMicrobatchContext,
    all_gather_sequence,
    get_active_prm_context,
    is_prm_bypass_disabled,
    resolve_prm_mount_layers,
    sequence_parallel_size,
)
from miles_plugins.models.linear_attn import KimiDeltaAttention, LinearAttentionLayer

logger = logging.getLogger(__name__)


def _mark_tp_replicated(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.sum_gradients_across_tp_domain = True


def _linear(module: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    output, bias = module(inputs)
    assert bias is None
    return output


class KimiK3Attention(MegatronModule):
    """K3's MLA layers; the KDA layers are :class:`KimiK3KDAAttention`."""

    is_kda = False

    def __init__(
        self,
        config,
        layer_number: int,
        cp_comm_type: str | None = None,
        pg_collection=None,
        name: str | None = None,
    ) -> None:
        super().__init__(config=config)
        del name  # build_module forwards the module path; K3 constructs its submodules directly
        self.cp_comm_type = cp_comm_type

        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "cp"])
        else:
            assert hasattr(pg_collection, "tp") and hasattr(
                pg_collection, "cp"
            )  # config-access-exempt: process group collections differ across Megatron versions
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp
        self.tp_size = self.tp_group.size()
        self.cp_group = pg_collection.cp
        self.cp_size = self.cp_group.size()
        self.sequence_parallel = config.sequence_parallel
        self.linear_config = copy.copy(config)
        self.linear_config.sequence_parallel = False

        self.layer_idx = layer_number - 1
        assert layer_number not in config.kimi_kda_layers, "K3's KDA layers are KimiK3KDAAttention"
        self._init_mla(config)

    def _duplicated_linear(self, input_size: int, output_size: int) -> TELinear:
        return TELinear(
            input_size,
            output_size,
            config=self.linear_config,
            init_method=self.config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )

    def _column_linear(self, input_size: int, output_size: int) -> TEColumnParallelLinear:
        return TEColumnParallelLinear(
            input_size,
            output_size,
            config=self.linear_config,
            init_method=self.config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )

    def _row_linear(self, input_size: int, output_size: int) -> TERowParallelLinear:
        return TERowParallelLinear(
            input_size,
            output_size,
            config=self.linear_config,
            init_method=self.config.init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )

    def _init_mla(self, config) -> None:
        hidden_size = config.hidden_size
        device = torch.cuda.current_device()
        dtype = config.params_dtype
        self.num_heads = config.num_attention_heads
        assert self.num_heads % self.tp_size == 0
        self.local_num_heads = self.num_heads // self.tp_size
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_head_dim
        self.qk_extra_head_dim = config.qk_pos_emb_head_dim
        self.v_head_dim = config.v_head_dim
        self.q_head_dim = self.qk_nope_head_dim + self.qk_extra_head_dim

        self.q_a_proj = self._duplicated_linear(hidden_size, self.q_lora_rank)
        self.q_a_layernorm = KimiRMSNorm(self.q_lora_rank, config.layernorm_epsilon, device=device, dtype=dtype)
        self.q_b_proj = self._column_linear(self.q_lora_rank, self.num_heads * self.q_head_dim)
        self.kv_a_proj_with_mqa = self._duplicated_linear(hidden_size, self.kv_lora_rank + self.qk_extra_head_dim)
        self.kv_a_layernorm = KimiRMSNorm(self.kv_lora_rank, config.layernorm_epsilon, device=device, dtype=dtype)
        self.kv_b_proj = self._column_linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
        )
        self.g_proj = self._column_linear(hidden_size, self.num_heads * self.v_head_dim)
        self.o_proj = self._row_linear(self.num_heads * self.v_head_dim, hidden_size)

        # Megatron's MLA core carries CP and varlen; only its module assumes the rotated 64-wide field K3 lacks
        self.core_attention = TEDotProductAttention(
            config=self.config,
            layer_number=self.layer_idx + 1,
            attn_mask_type=AttnMaskType.causal,
            attention_type="self",
            softmax_scale=self.q_head_dim**-0.5,
            k_channels=self.q_head_dim,
            v_channels=self.v_head_dim,
            cp_comm_type=self.cp_comm_type,
            pg_collection=self.pg_collection,
        )

    def _forward_mla(
        self,
        hidden_states: torch.Tensor,
        packed_seq_params: PackedSeqParams | None,
    ) -> torch.Tensor:
        # stay in TE's sbhd [s, b, ...] layout so q/k/v need no transpose; the KDA kernels want [b, s, ...]
        x = hidden_states
        query = _linear(
            self.q_b_proj,
            self.q_a_layernorm(_linear(self.q_a_proj, x)),
        )
        query = query.view(*query.shape[:-1], self.local_num_heads, self.q_head_dim)

        compressed_kv = _linear(self.kv_a_proj_with_mqa, x)
        kv_latent, key_extra = torch.split(
            compressed_kv,
            [self.kv_lora_rank, self.qk_extra_head_dim],
            dim=-1,
        )
        key_value = _linear(self.kv_b_proj, self.kv_a_layernorm(kv_latent))
        key_value = key_value.view(
            *key_value.shape[:-1],
            self.local_num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        key_nope, value = torch.split(
            key_value,
            [self.qk_nope_head_dim, self.v_head_dim],
            dim=-1,
        )
        # TE classifies the qkv layout from strides, so the sliced value needs canonical ones too
        value = value.contiguous()
        key_extra = copy_to_tensor_model_parallel_region(key_extra, group=self.tp_group)
        key_extra = key_extra.unsqueeze(-2).expand(*key_nope.shape[:-1], -1)
        key = torch.cat((key_nope, key_extra), dim=-1)

        # thd packing wants 3D [t, h, d]; mirror Megatron's Attention.forward squeeze/reshape
        is_thd = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        if is_thd:
            query = query.squeeze(1)
            key = key.squeeze(1)
            value = value.squeeze(1)
        # TE returns the head dims already fused, so there is no flatten here.
        output = self.core_attention(
            query,
            key,
            value,
            None,
            packed_seq_params=packed_seq_params,
            attn_mask_type=AttnMaskType.causal,
        )
        if is_thd:
            output = output.reshape(output.size(0), 1, -1)
        output = output * torch.sigmoid(_linear(self.g_proj, x))
        return _linear(self.o_proj, output)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        key_value_states: torch.Tensor | None = None,
        inference_context: BaseInferenceContext | None = None,
        rotary_pos_emb: torch.Tensor | None = None,
        rotary_pos_cos: torch.Tensor | None = None,
        rotary_pos_sin: torch.Tensor | None = None,
        rotary_pos_cos_sin: torch.Tensor | None = None,
        attention_bias: torch.Tensor | None = None,
        packed_seq_params: PackedSeqParams | None = None,
        sequence_len_offset: int | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, None]:
        del (
            attention_mask,
            key_value_states,
            inference_context,
            rotary_pos_emb,
            rotary_pos_cos,
            rotary_pos_sin,
            rotary_pos_cos_sin,
            attention_bias,
            sequence_len_offset,
            kwargs,
        )
        if self.sequence_parallel:
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states,
                tensor_parallel_output_grad=False,
                group=self.tp_group,
            )
        output = self._forward_mla(hidden_states, packed_seq_params)
        if self.sequence_parallel:
            output = scatter_to_sequence_parallel_region(output, group=self.tp_group)
        return output, None


class KimiK3KDAAttention(LinearAttentionLayer):
    """K3's KDA layers on the shared head-sharded linear-attention layer. The ``self_attention`` constructor
    signature K3's layer spec builds with; the input norm is the transformer layer's, so none here."""

    is_kda = True

    def __init__(
        self,
        config,
        layer_number: int,
        cp_comm_type: str | None = None,
        pg_collection=None,
        name: str | None = None,
    ) -> None:
        del cp_comm_type, name
        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "cp"])
        assert layer_number in config.kimi_kda_layers
        heads = LinearAttnHeads(
            num_k_heads=config.kimi_linear_num_heads,
            num_v_heads=config.kimi_linear_num_heads,
            head_k_dim=config.kimi_linear_head_dim,
            head_v_dim=config.kimi_linear_head_dim,
        )
        core = KimiDeltaAttention(
            config,
            heads,
            config.kimi_linear_conv_kernel_size,
            config.layernorm_epsilon,
            pg_collection.tp,
            gate_lower_bound=config.kimi_kda_gate_lower_bound,
        )
        super().__init__(config, core, nn.Identity(), pg_collection, allgather_cp=False)


def attn_res_bank_pad_rows() -> int:
    """MILES_K3_ATTN_RES_BANK_PAD_ROWS (test only, default 0): zero rows the first layer adds to the snapshot
    bank after its own reads, so every later layer carries them. Not inert: a zero row scores 0 in the bank
    softmax and takes probability mass from the real rows (it adds nothing to the mix), so the loss differs
    from the unpadded model's; use it to match memory and bandwidth, not numerics."""
    rows = int(os.environ.get("MILES_K3_ATTN_RES_BANK_PAD_ROWS", "0"))
    assert rows >= 0, rows
    return rows


class KimiK3TransformerLayer(TransformerLayer):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        assert self.config.hidden_dropout == 0.0, "Kimi K3 requires hidden dropout 0"

        hidden_size = self.config.hidden_size
        eps = self.config.layernorm_epsilon
        device = torch.cuda.current_device() if torch.cuda.is_available() else torch.device("cpu")
        dtype = self.config.params_dtype
        self.attn_res_block_size = self.config.kimi_attn_res_block_size
        # test-only: zero snapshot rows prepended to the bank, so a model cut from late layers (fewer blocks
        # behind it) carries the bank rows, memory and traffic of the full model's layers it stands for
        self.attn_res_bank_pad_rows = attn_res_bank_pad_rows()
        self.self_attention_res_norm = KimiRMSNorm(hidden_size, eps, device=device, dtype=dtype)
        self.self_attention_res_proj = nn.Linear(hidden_size, 1, bias=False, device=device, dtype=dtype)
        self.mlp_res_norm = KimiRMSNorm(hidden_size, eps, device=device, dtype=dtype)
        self.mlp_res_proj = nn.Linear(hidden_size, 1, bias=False, device=device, dtype=dtype)
        _mark_tp_replicated(self.self_attention_res_norm)
        _mark_tp_replicated(self.self_attention_res_proj)
        _mark_tp_replicated(self.mlp_res_norm)
        _mark_tp_replicated(self.mlp_res_proj)

        if self.layer_number == self.config.num_layers:
            self.output_attn_res_norm = KimiRMSNorm(hidden_size, eps, device=device, dtype=dtype)
            self.output_attn_res_proj = nn.Linear(hidden_size, 1, bias=False, device=device, dtype=dtype)
            _mark_tp_replicated(self.output_attn_res_norm)
            _mark_tp_replicated(self.output_attn_res_proj)

        # stage entry/exit layers from the per-rank offsets; VPP is rejected, so vp_stage is None
        pp_size = self.config.pipeline_model_parallel_size
        stage_starts = {get_transformer_layer_offset(self.config, None, r) for r in range(pp_size)}
        layer_idx = self.layer_number - 1
        self.is_stage_entry = layer_idx in stage_starts and layer_idx > 0
        self.is_stage_exit = (layer_idx + 1) in stage_starts and layer_idx + 1 < self.config.num_layers

        # Opt-in PRM-V6 sparse memory layer mount hook
        self.prm_module = None
        self.prm_v6_enabled = bool(
            getattr(self.config, "enable_prm_v6", False)
        )  # config-access-exempt: Megatron TransformerConfig carries dynamic PRM-V6 plugin fields
        self._prm_bypass_warned = False
        # the TP group when this layer's hidden states are [S / tp, B, H] sequence shards
        self._prm_sp_group = None
        # sequence shards are gathered around the PRM bypass when the TP ranks stripe one sparse table
        self._prm_gathers_sequence = False
        if self.prm_v6_enabled:
            if self.config.sequence_parallel and sequence_parallel_size(self.tp_group) > 1:
                self._prm_sp_group = self.tp_group
            self._init_prm_v6(layer_idx, hidden_size)
            if self.is_moe_layer:
                self._bind_prm_v6_experts(layer_idx)

    def _bind_prm_v6_experts(self, layer_idx: int) -> None:
        """Put this MoE layer's frozen experts in PRM-V6 mode with the layer's global index, which is what
        ``MILES_PRM_BF16_DX_LAYERS`` names. The walk reaches ``experts.linear_fc1`` / ``linear_fc2`` under any
        MoE wrapper (a2a overlap, partial experts); modules without the mode are left alone."""
        for module in self.mlp.modules():
            set_mode = getattr(
                module, "set_prm_v6_mode", None
            )  # config-access-exempt: only the frozen MXFP4 grouped linears define the PRM-V6 mode
            if callable(set_mode):
                set_mode(True, layer_idx=layer_idx)

    def _prm_init_seed(self) -> int:
        """The base seed of the PRM-V6 parameters: the run's ``--seed``, which ``get_kimi_k3_spec`` records."""
        return getattr(
            self.config, "prm_init_seed", DEFAULT_PRM_INIT_SEED
        )  # config-access-exempt: Megatron TransformerConfig carries dynamic PRM-V6 plugin fields

    def _build_prm_memory_table(
        self, total_banks: int, slots_per_bank: int, hidden_size: int, layer_idx: int
    ) -> nn.Module:
        """This rank's sparse table under ``config.prm_sharding_layout``: a ``RankShardLayout``, a
        ``TwoLevelShardingLayout`` (this rank's shard of it), or ``None`` for the whole table. Its ``u`` rows are
        keyed by ``(seed, layer_idx, global bank, global slot)``, so they do not depend on the layout."""
        from miles_plugins.models.kimi_k3.prm_v6.peer_swiglu import PeerSwiGLUMemoryTable, RankShardLayout
        from miles_plugins.models.kimi_k3.prm_v6.sharding import TwoLevelShardingLayout

        layout = getattr(
            self.config, "prm_sharding_layout", None
        )  # config-access-exempt: Megatron TransformerConfig carries dynamic PRM-V6 plugin fields
        if isinstance(layout, TwoLevelShardingLayout):
            layout = layout.rank_shard(torch.distributed.get_rank() if torch.distributed.is_initialized() else 0)
        if layout is not None and not isinstance(layout, RankShardLayout):
            raise TypeError(
                f"config.prm_sharding_layout must be a RankShardLayout or TwoLevelShardingLayout, got {layout!r}; "
                "resolve --prm-sharding-layout to one before the model is built"
            )
        return PeerSwiGLUMemoryTable(
            total_banks=total_banks,
            slots_per_bank=slots_per_bank,
            hidden_size=hidden_size,
            sharding_layout=layout,
            reduce_group=getattr(
                self.config, "prm_reduce_group", None
            ),  # config-access-exempt: Megatron TransformerConfig carries dynamic PRM-V6 plugin fields
            sparse_grad=getattr(
                self.config, "prm_sparse_grad", False
            ),  # config-access-exempt: Megatron TransformerConfig carries dynamic PRM-V6 plugin fields
            bank_ep_group=getattr(
                self.config, "prm_bank_ep_group", None
            ),  # config-access-exempt: Megatron TransformerConfig carries dynamic PRM-V6 plugin fields
            init_seed=self._prm_init_seed(),
            layer_idx=layer_idx,
        )

    def _check_prm_table_groups(self) -> None:
        """How the mounted table's shards meet this layer's (possibly sequence-sharded) tokens."""
        table = self.prm_module.memory_table
        layer_idx = self.layer_number - 1
        if table.local_world_size > 1 and table.reduce_group is None:
            raise ValueError(
                f"PRM-V6 layer {layer_idx}: the sparse table holds slot stripe {table.local_rank} of "
                f"{table.local_world_size} but has no reduce_group (config.prm_reduce_group) to sum the stripes over"
            )
        if table.reduce_group is not None:
            # the stripe ranks must feed the same tokens: exactly this layer's TP ranks, with or without sequence
            # parallelism (any other group, a DP or EP one, would sum stripes of different tokens)
            self._check_prm_reduce_group_is_tp(table.reduce_group, layer_idx)
        if self._prm_sp_group is None:
            return
        if table.reduce_group is not None:
            # each TP rank holds one sequence shard: the bypass runs over the gathered sequence
            self._prm_gathers_sequence = True
        else:
            # every TP rank holds a replica and sees one sequence shard: its gradients are partial sums
            _mark_tp_replicated(self.prm_module)

    def _check_prm_reduce_group_is_tp(self, reduce_group: object, layer_idx: int) -> None:
        """The sparse table's ``reduce_group`` must hold exactly the global ranks of this layer's TP group."""
        if self.tp_group is None:
            if reduce_group.size() > 1:
                raise ValueError(
                    f"PRM-V6 layer {layer_idx}: the table's reduce_group spans {reduce_group.size()} ranks, but the "
                    "layer has no TP group whose ranks feed it the same tokens"
                )
            return
        reduce_ranks = dist.get_process_group_ranks(reduce_group)
        tp_ranks = dist.get_process_group_ranks(self.tp_group)
        if reduce_ranks != tp_ranks:
            raise ValueError(
                f"PRM-V6 layer {layer_idx}: the table's reduce_group (config.prm_reduce_group) holds ranks "
                f"{reduce_ranks}, but it must be this layer's TP group, ranks {tp_ranks}: only the TP ranks feed "
                "the stripe all-reduce the same tokens"
            )

    def _prm_mount_layers(self) -> tuple[int, ...] | set[int] | list[int]:
        """``config.prm_mount_layers``, which ``get_kimi_k3_spec`` already resolved; raw spellings are resolved."""
        mount_layers = getattr(
            self.config, "prm_mount_layers", None
        )  # config-access-exempt: Megatron TransformerConfig carries dynamic PRM-V6 plugin fields
        if isinstance(mount_layers, (tuple, list, set, frozenset)):
            return mount_layers
        return resolve_prm_mount_layers(mount_layers, self.config.num_layers)

    def _init_prm_v6(self, layer_idx: int, hidden_size: int) -> None:
        if layer_idx in self._prm_mount_layers():
            from miles_plugins.models.kimi_k3.prm_v6.peer_swiglu import BlockAttnResCumulativeCap, PRMV6Layer

            shared_table = getattr(
                self.config, "prm_shared_memory_table", None
            )  # config-access-exempt: Megatron TransformerConfig carries dynamic PRM-V6 plugin fields
            shared_block_cap = getattr(
                self.config, "prm_shared_block_cap", None
            )  # config-access-exempt: Megatron TransformerConfig carries dynamic PRM-V6 plugin fields
            if shared_block_cap is None:
                shared_block_cap = BlockAttnResCumulativeCap(
                    hidden_size=hidden_size, block_size=self.attn_res_block_size
                )
                self.config.prm_shared_block_cap = shared_block_cap
            total_banks = getattr(
                self.config, "prm_total_banks", 256
            )  # config-access-exempt: Megatron TransformerConfig carries dynamic PRM-V6 plugin fields
            pkm_heads = getattr(
                self.config, "prm_pkm_heads", 8
            )  # config-access-exempt: Megatron TransformerConfig carries dynamic PRM-V6 plugin fields
            pkm_grid_size = getattr(
                self.config, "prm_pkm_grid_size", 194
            )  # config-access-exempt: Megatron TransformerConfig carries dynamic PRM-V6 plugin fields
            if shared_table is None:
                shared_table = self._build_prm_memory_table(
                    total_banks, pkm_grid_size * pkm_grid_size, hidden_size, layer_idx
                )
            # every PRM-V6 parameter comes from its own generator keyed by (seed, layer_idx, ...), never from the
            # default RNG: the Reader is bit-identical on every TP / DP / EP rank whatever size its table stripe is
            self.prm_module = PRMV6Layer(
                hidden_size=hidden_size,
                total_banks=total_banks,
                pkm_heads=pkm_heads,
                pkm_grid_size=pkm_grid_size,
                memory_table=shared_table,
                block_cap=shared_block_cap,
                block_size=self.attn_res_block_size,
                init_seed=self._prm_init_seed(),
                layer_idx=layer_idx,
            )
            self._check_prm_table_groups()

    @staticmethod
    def _add_bias(output_with_bias: tuple[torch.Tensor, torch.Tensor | None]) -> torch.Tensor:
        output, bias = output_with_bias
        return output if bias is None else output + bias

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        rotary_pos_emb: torch.Tensor | None = None,
        rotary_pos_cos: torch.Tensor | None = None,
        rotary_pos_sin: torch.Tensor | None = None,
        rotary_pos_cos_sin: torch.Tensor | None = None,
        attention_bias: torch.Tensor | None = None,
        inference_context: BaseInferenceContext | None = None,
        packed_seq_params: PackedSeqParams | None = None,
        sequence_len_offset: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        h_prev2: torch.Tensor | None = None,
        active_bank_ids: torch.Tensor | None = None,
        prm_active_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del context_mask, kwargs
        layer_idx = self.layer_number - 1
        layer_kwargs = dict(
            attention_mask=attention_mask,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            rotary_pos_cos_sin=rotary_pos_cos_sin,
            attention_bias=attention_bias,
            inference_context=inference_context,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            padding_mask=padding_mask,
            input_ids=input_ids,
            h_prev2=h_prev2,
            active_bank_ids=active_bank_ids,
            prm_active_mask=prm_active_mask,
        )
        prm_ctx = get_active_prm_context() if self.prm_v6_enabled else None
        if prm_ctx is None:
            return self._forward_layer(hidden_states, context, prm_ctx=None, **layer_kwargs)
        # the first mounted layer is the first reader of the sparse table: an async host update must land here
        prm_ctx.maybe_wait_before_first_mount(layer_idx)
        if prm_ctx.is_early_layer(layer_idx):
            # no trainable parameter before the cutoff: build no graph and save no activation for backward
            with torch.no_grad():
                return self._forward_layer(hidden_states, context, prm_ctx=prm_ctx, **layer_kwargs)
        if prm_ctx.is_cutoff_layer(layer_idx) and self.training and torch.is_grad_enabled():
            # cut the backward graph at the boundary the early layers hand over; the snapshot bank is only read
            # (no gradient is wanted for it), so it is detached without becoming a leaf that requires grad
            hidden_states = hidden_states.detach().requires_grad_(True)
            if context is not None:
                context = context.detach()
        return self._forward_layer(hidden_states, context, prm_ctx=prm_ctx, **layer_kwargs)

    def _prm_delta(
        self,
        mlp_input: torch.Tensor,
        mlp_output: torch.Tensor,
        prm_ctx: PRMMicrobatchContext | None,
        h_prev2: torch.Tensor | None,
        active_bank_ids: torch.Tensor | None,
        prm_active_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """The mounted PRM-V6 bypass's residual delta. Explicit inputs win; the rest come from the microbatch
        context. ``None`` inside ``prm_bypass_disabled()``, and in eval mode when the caller supplied no PRM input
        at all; training without either raises."""
        layer_idx = self.layer_number - 1
        if is_prm_bypass_disabled():
            # PRM switched off on purpose: nothing is added and no EMA statistic is recorded
            return None
        explicit = (h_prev2, active_bank_ids, prm_active_mask)
        if prm_ctx is None:
            if all(value is None for value in explicit):
                if self.training:
                    raise RuntimeError(
                        f"PRM-V6 bypass did not run on mounted layers [{layer_idx}]: training without a "
                        "PRMMicrobatchContext or PRM inputs would skip it silently. Open prm_microbatch_context "
                        "around the forward (only eval() may run without one)"
                    )
                if not self._prm_bypass_warned:
                    self._prm_bypass_warned = True
                    logger.warning(
                        "PRM-V6 layer %d ran without a PRMMicrobatchContext or PRM inputs: the bypass adds nothing",
                        layer_idx,
                    )
                return None
            if any(value is None for value in explicit):
                raise RuntimeError(
                    f"PRM-V6 layer {layer_idx} got only some of h_prev2 / active_bank_ids / prm_active_mask and "
                    "there is no PRMMicrobatchContext to supply the rest"
                )
            if self._prm_gathers_sequence:
                raise RuntimeError(
                    f"PRM-V6 layer {layer_idx} stripes its sparse table over the sequence-parallel TP ranks and "
                    "needs a PRMMicrobatchContext for the full-sequence bank ids and mask"
                )
        else:
            if h_prev2 is None:
                h_prev2 = prm_ctx.pop_lookahead(layer_idx, mlp_input)
            else:
                prm_ctx.lookahead_cache.pop(layer_idx, None)
            if self._prm_gathers_sequence:
                return self._prm_delta_over_full_sequence(
                    mlp_input, mlp_output, prm_ctx, h_prev2, active_bank_ids, prm_active_mask
                )
            if active_bank_ids is None or prm_active_mask is None:
                # under sequence parallelism: this rank's shard of the full-sequence bank ids and mask
                ctx_bank_ids, ctx_mask = prm_ctx.prm_inputs(mlp_input, sp_group=self._prm_sp_group)
                active_bank_ids = ctx_bank_ids if active_bank_ids is None else active_bank_ids
                prm_active_mask = ctx_mask if prm_active_mask is None else prm_active_mask
            prm_ctx.activated_layers.add(layer_idx)
            prm_ctx.track_block_cap(self.prm_module.block_cap)
        return self.prm_module(
            mlp_input=mlp_input,
            h_prev2=h_prev2,
            y_mlp=mlp_output,
            active_bank_ids=active_bank_ids,
            prm_active_mask=prm_active_mask,
            layer_idx=layer_idx,
        )

    def _prm_delta_over_full_sequence(
        self,
        mlp_input: torch.Tensor,
        mlp_output: torch.Tensor,
        prm_ctx: PRMMicrobatchContext,
        h_prev2: torch.Tensor,
        active_bank_ids: torch.Tensor | None,
        prm_active_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """The bypass when the TP ranks stripe one sparse table and each holds a different sequence shard. The
        table's stripe all-reduce needs every rank to feed the same tokens, so the shards are gathered to
        [S, B, H], every rank adds its stripe's hits for the whole sequence, and each keeps its shard of the result.

        Gradients: the scatter's backward all-gathers the shard gradients, so every rank backpropagates the whole
        sequence's gradient through its stripe; the table all-reduces the input gradients, which makes them (and the
        dense reader's) complete and identical on every rank, and the gathers' backward keeps the local shard.
        """
        layer_idx = self.layer_number - 1
        if active_bank_ids is not None or prm_active_mask is not None:
            raise RuntimeError(
                f"PRM-V6 layer {layer_idx} runs its bypass over the gathered sequence: pass active_bank_ids and "
                "prm_active_mask for the full sequence through the PRMMicrobatchContext"
            )
        group = self._prm_sp_group
        full_mlp_input = gather_from_sequence_parallel_region(
            mlp_input, tensor_parallel_output_grad=False, group=group
        )
        full_mlp_output = gather_from_sequence_parallel_region(
            mlp_output, tensor_parallel_output_grad=False, group=group
        )
        full_bank_ids, full_mask = prm_ctx.prm_inputs(full_mlp_input)
        prm_ctx.activated_layers.add(layer_idx)
        prm_ctx.track_block_cap(self.prm_module.block_cap)
        full_delta = self.prm_module(
            mlp_input=full_mlp_input,
            h_prev2=all_gather_sequence(h_prev2, group),
            y_mlp=full_mlp_output,
            active_bank_ids=full_bank_ids,
            prm_active_mask=full_mask,
            layer_idx=layer_idx,
        )
        return scatter_to_sequence_parallel_region(full_delta, group=group)

    def _forward_layer(
        self,
        hidden_states: torch.Tensor,
        context: torch.Tensor | None,
        *,
        prm_ctx: PRMMicrobatchContext | None,
        attention_mask: torch.Tensor | None,
        rotary_pos_emb: torch.Tensor | None,
        rotary_pos_cos: torch.Tensor | None,
        rotary_pos_sin: torch.Tensor | None,
        rotary_pos_cos_sin: torch.Tensor | None,
        attention_bias: torch.Tensor | None,
        inference_context: BaseInferenceContext | None,
        packed_seq_params: PackedSeqParams | None,
        sequence_len_offset: torch.Tensor | None,
        padding_mask: torch.Tensor | None,
        input_ids: torch.Tensor | None,
        h_prev2: torch.Tensor | None,
        active_bank_ids: torch.Tensor | None,
        prm_active_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        layer_idx = self.layer_number - 1

        if context is not None:
            prefix_sum = hidden_states
            block_residual = context
        elif layer_idx == 0:
            prefix_sum = hidden_states
            block_residual = hidden_states.new_empty(*hidden_states.shape[:-1], 0, hidden_states.shape[-1])
        else:
            assert self.is_stage_entry, "Attention-residual snapshot bank is missing"
            prefix_sum, block_residual = unpack_stage_boundary(
                hidden_states,
                self.config.hidden_size,
                bank_num_rows(layer_idx, self.attn_res_block_size) + self.attn_res_bank_pad_rows,
            )

        if block_residual.shape[-2] > 0:
            attention_input = attn_res_aggregate(
                prefix_sum,
                block_residual,
                self.self_attention_res_proj,
                self.self_attention_res_norm,
                self.input_layernorm,
            )
        else:
            attention_input = self.input_layernorm(prefix_sum)

        is_block_write_layer = layer_idx % self.attn_res_block_size == 0
        if is_block_write_layer:
            block_residual = torch.cat((block_residual, prefix_sum.unsqueeze(-2)), dim=-2)

        attention_output = self._add_bias(
            self.self_attention(
                attention_input,
                attention_mask=attention_mask,
                inference_context=inference_context,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                rotary_pos_cos_sin=rotary_pos_cos_sin,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
            )
        )
        prefix_sum = attention_output if is_block_write_layer else prefix_sum + attention_output

        mlp_input = attn_res_aggregate(
            prefix_sum,
            block_residual,
            self.mlp_res_proj,
            self.mlp_res_norm,
            self.pre_mlp_layernorm,
        )
        mlp_kwargs = {"padding_mask": padding_mask}
        if self.is_moe_layer:
            mlp_kwargs["input_ids"] = input_ids
        mlp_output = self._add_bias(self.mlp(mlp_input, **mlp_kwargs))
        delta_prm = None
        if self.prm_module is not None:
            delta_prm = self._prm_delta(mlp_input, mlp_output, prm_ctx, h_prev2, active_bank_ids, prm_active_mask)
        if delta_prm is not None:
            prefix_sum = prefix_sum + mlp_output + delta_prm
        else:
            prefix_sum = prefix_sum + mlp_output
        if prm_ctx is not None:
            # this layer's output: the Stage-1 routing input, and h_{l-2} of the mounted layer two layers on
            prm_ctx.maybe_route(layer_idx, prefix_sum, sp_group=self._prm_sp_group)
            prm_ctx.record_layer_output(layer_idx, prefix_sum, sp_group=self._prm_sp_group)
        if layer_idx == 0 and self.attn_res_bank_pad_rows:
            # after the first layer's own reads: every later layer sees the padded bank
            pad = block_residual.new_zeros(
                *block_residual.shape[:-2], self.attn_res_bank_pad_rows, block_residual.shape[-1]
            )
            block_residual = torch.cat((pad, block_residual), dim=-2)

        if self.layer_number == self.config.num_layers:
            prefix_sum = attn_res_aggregate(
                prefix_sum,
                block_residual,
                self.output_attn_res_proj,
                self.output_attn_res_norm,
                nn.Identity(),
            )

        if self.is_stage_exit:
            return pack_stage_boundary(prefix_sum, block_residual), block_residual
        return prefix_sum, block_residual
