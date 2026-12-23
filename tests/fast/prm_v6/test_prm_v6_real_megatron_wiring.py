"""PRM-V6 on a real ``KimiK3TransformerLayer`` stack, driven only through ``PRMMicrobatchContext``: the layers get
no PRM keyword argument, as under Megatron's ``TransformerBlock``. A 16-layer model with 4 mounted layers; the
attention and MLP submodules are small CPU stand-ins, the layer (attention-residual bank, PRM mount, cutoff) is real.

The sequence-parallel cases run 4 gloo ranks, each holding a ``[S / 4, B, H]`` shard, as TP=4 with SP does.
"""

import copy
import json
import os
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

pytest.importorskip("megatron.core")
layers = pytest.importorskip("miles_plugins.models.kimi_k3.layers")
kimi_model = pytest.importorskip("miles_plugins.models.kimi_k3.model")

from megatron.core.tensor_parallel.mappings import (  # noqa: E402
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.moe.moe_layer import MoELayer  # noqa: E402
from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402
from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules  # noqa: E402

from miles.data.jsonl_cpt_stream import JSONLCPTStreamDataset, PackedCPTSample  # noqa: E402
from miles_plugins.models.kimi_k3.prm_v6 import (  # noqa: E402
    DEFAULT_PRM_MOUNT_LAYERS,
    CausalMeanCenterer,
    Hyb13Router,
    PeerSwiGLUMemoryTable,
    PKMLookaheadReader,
    PRMMicrobatchContext,
    get_active_prm_context,
    prm_microbatch_context,
    resolve_prm_mount_layers,
)

from miles_plugins.models.kimi_k3.prm_v6.init_rng import DEFAULT_PRM_INIT_SEED  # noqa: E402
from miles_plugins.models.kimi_k3.prm_v6.peer_swiglu import RankShardLayout  # noqa: E402
from miles_plugins.models.kimi_k3.prm_v6.runtime_context import (  # noqa: E402
    causal_anchor_end,
    commit_prm_centerer_emas,
    is_prm_bypass_disabled,
    prm_bypass_disabled,
)

HIDDEN, NUM_LAYERS, VOCAB = 32, 16, 50
MOUNT_LAYERS = (4, 7, 10, 13)
ROUTER_LAYER, CUTOFF_LAYER = 2, 4
TOTAL_BANKS, TOP_M, PKM_HEADS, PKM_GRID = 8, 2, 2, 6
SEQ, BATCH, SYS_LEN = 12, 2, 4
TURN_SPANS = [(0, SYS_LEN), (SYS_LEN, 8), (8, SEQ)]  # [System + Tools], then two turns
TP_SIZE = 4  # sequence-parallel shards of SEQ // TP_SIZE tokens: the turns span shard boundaries


class _CausalMixAttention(nn.Module):
    """Causal running-mean attention over ``[S, B, H]``: every token sees its own prefix."""

    def __init__(self, config, layer_number, pg_collection=None, name=None, **kwargs) -> None:
        super().__init__()
        del layer_number, name, kwargs
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        # as KimiK3Attention: under sequence parallelism, attend over the gathered sequence
        self.sp_group = pg_collection.tp if config.sequence_parallel else None

    def forward(self, hidden_states, **kwargs):
        del kwargs
        if self.sp_group is not None:
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states, tensor_parallel_output_grad=False, group=self.sp_group
            )
        steps = torch.arange(1, hidden_states.shape[0] + 1, dtype=hidden_states.dtype).view(-1, 1, 1)
        output = self.proj(hidden_states.cumsum(dim=0) / steps)
        if self.sp_group is not None:
            output = scatter_to_sequence_parallel_region(output, group=self.sp_group)
        return output, None


class _DenseMLP(nn.Module):
    def __init__(self, config, **kwargs) -> None:
        super().__init__()
        del kwargs
        self.fc1 = nn.Linear(config.hidden_size, 2 * config.hidden_size, bias=False)
        self.fc2 = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)

    def forward(self, hidden_states, **kwargs):
        del kwargs
        return self.fc2(torch.nn.functional.silu(self.fc1(hidden_states))), None


def _norm(config, hidden_size, eps):
    del config
    return nn.RMSNorm(hidden_size, eps=eps)


def _config(enable_prm_v6: bool, shared_table: bool = True) -> TransformerConfig:
    config = TransformerConfig(
        num_layers=NUM_LAYERS,
        hidden_size=HIDDEN,
        num_attention_heads=4,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        params_dtype=torch.float32,
    )
    config.kimi_attn_res_block_size = 12
    if enable_prm_v6:
        args = SimpleNamespace(
            enable_prm_v6=True,
            prm_mount_layers=",".join(str(layer) for layer in MOUNT_LAYERS),
            prm_total_banks=TOTAL_BANKS,
            prm_top_m=TOP_M,
            prm_pkm_heads=PKM_HEADS,
            prm_pkm_grid_size=PKM_GRID,
        )
        _apply_prm_args(args, config)
        if shared_table:
            # one sparse table for all mounted layers, as the trainer injects it
            config.prm_shared_memory_table = PeerSwiGLUMemoryTable(
                total_banks=TOTAL_BANKS, slots_per_bank=PKM_GRID * PKM_GRID, hidden_size=HIDDEN
            )
    return config


def _apply_prm_args(args, config, **backend_fields) -> None:
    """The PRM-V6 part of ``get_kimi_k3_spec``: everything else there needs a checkpoint and Transformer Engine."""
    spec_args = SimpleNamespace(
        context_parallel_size=1,
        allgather_cp=False,
        partial_experts_selection=None,
        backend=SimpleNamespace(load=None, **backend_fields),
        **vars(args),
    )
    stub = pytest.MonkeyPatch()
    try:
        stub.setattr(kimi_model, "configure_kimi_k3", lambda config, kda_layers: None)
        stub.setattr(kimi_model, "kimi_k3_kda_layers", lambda text_config, num_layers: ())
        stub.setattr(kimi_model, "frozen_experts_are_mxfp4", lambda args: False)
        stub.setattr(kimi_model, "build_kimi_k3_spec", lambda config, **kwargs: SimpleNamespace(layer_specs=[]))
        stub.setattr(kimi_model, "apply_stage_recompute", lambda config, stage_layers: None)
        kimi_model.get_kimi_k3_spec(spec_args, config, None, text_config=object())
    finally:
        stub.undo()


class _Stack(nn.Module):
    """What Megatron's ``TransformerBlock`` does with K3 layers: thread (hidden_states, context) through them,
    passing no PRM argument."""

    def __init__(self, enable_prm_v6: bool, shared_table: bool = True, sp_group=None, config_fields=None) -> None:
        super().__init__()
        self.config = _config(enable_prm_v6, shared_table)
        self.config.sequence_parallel = sp_group is not None
        for name, value in (config_fields or {}).items():
            setattr(self.config, name, value)
        self.sp_group = sp_group
        pg_collection = SimpleNamespace(tp=sp_group, pp=None, cp=None)
        self.embedding = nn.Embedding(VOCAB, HIDDEN)
        self.layers = nn.ModuleList(
            [
                layers.KimiK3TransformerLayer(
                    config=self.config,
                    submodules=TransformerLayerSubmodules(
                        input_layernorm=_norm,
                        self_attention=_CausalMixAttention,
                        pre_mlp_layernorm=_norm,
                        mlp=_DenseMLP,
                    ),
                    layer_number=layer_number,
                    pg_collection=pg_collection,
                )
                for layer_number in range(1, NUM_LAYERS + 1)
            ]
        )
        self.output_layer = nn.Linear(HIDDEN, VOCAB, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states, context = self.embedding(input_ids), None
        if self.sp_group is not None:
            hidden_states = scatter_to_sequence_parallel_region(hidden_states, group=self.sp_group)
        for layer in self.layers:
            hidden_states, context = layer(hidden_states, context=context)
        if self.sp_group is not None:
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states, tensor_parallel_output_grad=False, group=self.sp_group
            )
        return self.output_layer(hidden_states)


def _router() -> Hyb13Router:
    router = Hyb13Router(hidden_size=HIDDEN, total_banks=TOTAL_BANKS, top_m=TOP_M, turn_window=64)
    generator = torch.Generator().manual_seed(7)
    router.centroids.copy_(
        torch.nn.functional.normalize(torch.randn(TOTAL_BANKS, HIDDEN, generator=generator), dim=-1)
    )
    return router


def _models() -> tuple[_Stack, _Stack]:
    """(base, PRM-V6) with identical backbone weights."""
    torch.manual_seed(0)
    prm = _Stack(enable_prm_v6=True)
    base = _Stack(enable_prm_v6=False)
    missing, unexpected = base.load_state_dict(prm.state_dict(), strict=False)
    assert not missing
    assert all(".prm_module." in name for name in unexpected)
    return base, prm


def _input_ids(seed: int = 1) -> torch.Tensor:
    return torch.randint(0, VOCAB, (SEQ, BATCH), generator=torch.Generator().manual_seed(seed))


def _context(model: _Stack, **overrides) -> PRMMicrobatchContext:
    fields = dict(
        prm_active_mask=torch.ones(SEQ, BATCH, dtype=torch.bool),
        turn_spans=[TURN_SPANS] * BATCH,
        system_prefix_lens=[SYS_LEN] * BATCH,
        stage1_router=_router(),
    )
    fields.update(overrides)
    return PRMMicrobatchContext.from_config(model.config, **fields)


def _loss(logits: torch.Tensor) -> torch.Tensor:
    return logits.float().square().mean()


def _prm_param_groups(model: _Stack) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    table = [p for m in model.modules() if isinstance(m, PeerSwiGLUMemoryTable) for p in m.parameters()]
    reader = [p for m in model.modules() if isinstance(m, PKMLookaheadReader) for p in m.parameters()]
    return table, reader


def _fill_sparse_values(model: _Stack) -> None:
    """Stand in for the optimizer steps that move ``v_s`` off its zero init."""
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".memory_table." in name and name.endswith(".v"):
                param.copy_(0.5 * torch.randn(param.shape, generator=generator))


def test_get_kimi_k3_spec_passes_prm_layout_to_config():
    config = _config(enable_prm_v6=True)
    assert config.enable_prm_v6 is True
    assert config.prm_mount_layers == MOUNT_LAYERS
    assert config.prm_router_layer_idx == ROUTER_LAYER
    assert config.prm_cutoff_layer_idx == CUTOFF_LAYER  # the first mounted layer
    assert config.prm_active_banks is None
    assert config.prm_sharding_layout is None

    custom = _config(enable_prm_v6=False)
    layout = object()
    args = SimpleNamespace(
        enable_prm_v6=True,
        prm_mount_layers=[5, 9],
        prm_router_layer_idx=1,
        prm_cutoff_layer_idx=3,
        prm_active_banks="0,3,5",
        prm_sharding_layout=layout,
    )
    _apply_prm_args(args, custom)
    assert custom.prm_mount_layers == (5, 9)
    assert (custom.prm_router_layer_idx, custom.prm_cutoff_layer_idx) == (1, 3)
    assert custom.prm_active_banks == (0, 3, 5)
    assert custom.prm_sharding_layout is layout

    # PRM-V6 off: the config gets no PRM field
    plain = _config(enable_prm_v6=False)
    _apply_prm_args(SimpleNamespace(enable_prm_v6=False), plain)
    assert not [name for name in vars(plain) if "prm" in name]


def test_mount_layer_defaults_cover_93_layers_and_reject_small_models():
    assert resolve_prm_mount_layers(None, 93) == DEFAULT_PRM_MOUNT_LAYERS
    assert resolve_prm_mount_layers("2,3", 4) == (2, 3)
    with pytest.raises(ValueError, match="--prm-mount-layers"):
        resolve_prm_mount_layers(None, 16)
    with pytest.raises(ValueError, match="must lie in"):
        resolve_prm_mount_layers((1, 3), 4)


def test_prm_mounts_only_on_configured_layers():
    base, prm = _models()
    assert [i for i, layer in enumerate(prm.layers) if layer.prm_module is not None] == list(MOUNT_LAYERS)
    assert all(layer.prm_module is None for layer in base.layers)
    assert not any("prm" in name for name in base.state_dict())


def test_step0_logits_are_bitwise_the_base_model():
    base, prm = _models()
    input_ids = _input_ids()
    base_logits = base(input_ids)
    with prm_microbatch_context(_context(prm)) as ctx:
        prm_logits = prm(input_ids)
    assert ctx.activated_layers == set(MOUNT_LAYERS)
    assert (prm_logits - base_logits).abs().max().item() == 0.0

    # the cutoff does not change the numbers either
    with prm_microbatch_context(_context(prm, cutoff_layer_idx=None)):
        assert torch.equal(prm(input_ids), prm_logits)
    assert get_active_prm_context() is None


def test_every_mounted_layer_runs_and_sparse_table_and_reader_get_gradients():
    _, prm = _models()
    table, reader = _prm_param_groups(prm)
    input_ids = _input_ids()

    # step 0: v_s = 0, so the loss reaches the sparse values only
    with prm_microbatch_context(_context(prm)) as ctx:
        _loss(prm(input_ids)).backward()
    assert ctx.activated_layers == set(MOUNT_LAYERS)
    assert not ctx.lookahead_cache  # every residual was consumed and released
    v_grads = [p.grad for name, p in prm.named_parameters() if ".memory_table." in name and name.endswith(".v")]
    assert any(grad is not None and grad.abs().sum() > 0 for grad in v_grads)

    # step 1: the values moved, now the table and the dense reader both train
    with torch.no_grad():
        for param in table:
            if param.grad is not None:
                param -= 0.5 * param.grad
    prm.zero_grad(set_to_none=True)
    with prm_microbatch_context(_context(prm)) as ctx:
        logits = prm(input_ids)
        _loss(logits).backward()
    assert ctx.activated_layers == set(MOUNT_LAYERS)
    assert sum(float(p.grad.abs().sum()) for p in table if p.grad is not None) > 0
    for layer_idx in MOUNT_LAYERS:
        layer_reader = prm.layers[layer_idx].prm_module.reader
        for name, param in layer_reader.named_parameters():
            assert param.grad is not None and param.grad.abs().sum() > 0, (layer_idx, name)
    assert len(reader) == len(MOUNT_LAYERS) * len(list(prm.layers[MOUNT_LAYERS[0]].prm_module.reader.parameters()))


def test_early_layers_run_under_no_grad_and_gradients_match_the_full_graph():
    _, prm = _models()
    _fill_sparse_values(prm)
    full = copy.deepcopy(prm)
    input_ids = _input_ids()

    seen: dict[int, list[bool]] = {}
    boundary: dict[str, torch.Tensor] = {}

    def watch(layer_idx):
        def hook(module, args, kwargs, output):
            del module
            grad_free = [t.grad_fn is None and not t.requires_grad for t in output]
            seen[layer_idx] = grad_free
            if layer_idx == CUTOFF_LAYER:
                boundary["hidden_states"], boundary["context"] = args[0], kwargs["context"]

        return hook

    for layer_idx, layer in enumerate(prm.layers):
        layer.register_forward_hook(watch(layer_idx), with_kwargs=True)
        if layer_idx < CUTOFF_LAYER:
            for sub in (layer.self_attention, layer.mlp):
                sub.register_forward_hook(lambda m, a, out: early_outputs.append(out[0]))
    early_outputs: list[torch.Tensor] = []

    with prm_microbatch_context(_context(prm)) as ctx:
        cut_logits = prm(input_ids)
        _loss(cut_logits).backward()
    assert ctx.activated_layers == set(MOUNT_LAYERS)

    # layers 0..cutoff-1: no graph, so nothing is saved for backward
    assert len(early_outputs) == 2 * CUTOFF_LAYER
    assert all(out.grad_fn is None and not out.requires_grad for out in early_outputs)
    assert all(all(seen[layer_idx]) for layer_idx in range(CUTOFF_LAYER))
    assert not any(all(seen[layer_idx]) for layer_idx in range(CUTOFF_LAYER, NUM_LAYERS))
    assert all(p.grad is None for layer in prm.layers[:CUTOFF_LAYER] for p in layer.parameters())
    assert prm.embedding.weight.grad is None
    # the cutoff layer was handed leaves cut from the early graph (hooks see the caller's tensors)
    assert boundary["hidden_states"].grad_fn is None and boundary["context"].grad_fn is None

    with prm_microbatch_context(_context(full, cutoff_layer_idx=None)):
        full_logits = full(input_ids)
        _loss(full_logits).backward()
    assert full.embedding.weight.grad is not None  # the full graph does reach the early layers
    assert torch.equal(cut_logits, full_logits)

    compared = 0
    full_params = dict(full.named_parameters())
    for name, param in prm.named_parameters():
        owner = name.split(".")
        late = owner[0] == "output_layer" or (owner[0] == "layers" and int(owner[1]) >= CUTOFF_LAYER)
        if not late:
            continue
        full_grad = full_params[name].grad
        # a bank no token addressed gets no gradient in either run
        assert (param.grad is None) == (full_grad is None), name
        if param.grad is not None:
            assert torch.equal(param.grad, full_grad), name
            compared += int(param.grad.abs().sum() > 0)
    table, reader = _prm_param_groups(prm)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in table)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in reader)
    assert compared > len(reader)


def test_system_and_tools_tokens_get_exactly_zero_prm_delta():
    _, prm = _models()
    _fill_sparse_values(prm)
    input_ids = _input_ids()

    deltas: dict[int, torch.Tensor] = {}
    for layer_idx in MOUNT_LAYERS:
        prm.layers[layer_idx].prm_module.register_forward_hook(
            lambda m, a, out, layer_idx=layer_idx: deltas.__setitem__(layer_idx, out.detach())
        )

    # the data pipeline's mask additionally switches off the last token of batch row 1
    mask = torch.ones(BATCH, SEQ, dtype=torch.bool)  # [B, S]: the context aligns it to the layer's [S, B]
    mask[:, :SYS_LEN] = False
    mask[1, SEQ - 1] = False
    with prm_microbatch_context(_context(prm, prm_active_mask=mask)) as ctx:
        prm(input_ids)

    assert ctx.prm_active_mask.shape == (SEQ, BATCH)
    assert not ctx.prm_active_mask[:SYS_LEN].any()
    assert ctx.prm_active_mask[SYS_LEN:, 0].all()
    assert not ctx.prm_active_mask[SEQ - 1, 1]
    assert ctx.active_bank_ids.shape == (SEQ, BATCH, TOP_M)
    assert set(deltas) == set(MOUNT_LAYERS)
    for layer_idx, delta in deltas.items():
        assert delta[:SYS_LEN].abs().max().item() == 0.0, layer_idx
        assert delta[SEQ - 1, 1].abs().max().item() == 0.0, layer_idx
        assert delta[SYS_LEN:, 0].abs().max() > 0, layer_idx


def test_preset_bank_ids_replay_without_a_router():
    _, prm = _models()
    _fill_sparse_values(prm)
    input_ids = _input_ids()
    with prm_microbatch_context(_context(prm)) as routed:
        routed_logits = prm(input_ids)

    replay = _context(
        prm,
        stage1_router=None,
        turn_spans=None,
        active_bank_ids=routed.active_bank_ids.transpose(0, 1),  # [B, S, M]
        prm_active_mask=routed.prm_active_mask,
    )
    with prm_microbatch_context(replay):
        assert torch.equal(prm(input_ids), routed_logits)
    assert replay.activated_layers == set(MOUNT_LAYERS)

    with pytest.raises(ValueError, match="stage1_router"):
        _context(prm, stage1_router=None)


def test_explicit_kwargs_win_over_the_context():
    _, prm = _models()
    _fill_sparse_values(prm)
    layer = prm.layers[MOUNT_LAYERS[0]]
    seen: dict[str, torch.Tensor] = {}
    layer.prm_module.register_forward_hook(lambda m, a, kwargs, out: seen.update(kwargs), with_kwargs=True)

    hidden = torch.randn(SEQ, BATCH, HIDDEN)
    context = torch.randn(SEQ, BATCH, 1, HIDDEN)
    h_prev2 = torch.randn(SEQ, BATCH, HIDDEN)
    bank_ids = torch.full((SEQ, BATCH, TOP_M), 5)
    ctx = _context(
        prm,
        stage1_router=None,
        active_bank_ids=torch.zeros(SEQ, BATCH, TOP_M, dtype=torch.long),
        prm_active_mask=torch.ones(SEQ, BATCH, dtype=torch.bool),
    )
    ctx.lookahead_cache[MOUNT_LAYERS[0]] = torch.zeros(SEQ, BATCH, HIDDEN)
    with prm_microbatch_context(ctx):
        layer(hidden, context=context, h_prev2=h_prev2, active_bank_ids=bank_ids)
    assert seen["h_prev2"] is h_prev2 and seen["active_bank_ids"] is bank_ids
    assert seen["prm_active_mask"].all()  # the one input not passed comes from the context
    assert MOUNT_LAYERS[0] in ctx.activated_layers and not ctx.lookahead_cache

    # no context: all three explicit inputs still drive the bypass, as before
    seen.clear()
    layer(hidden, context=context, h_prev2=h_prev2, active_bank_ids=bank_ids, prm_active_mask=ctx.prm_active_mask)
    assert seen["h_prev2"] is h_prev2


def test_mounted_layer_never_skips_silently():
    _, prm = _models()
    layer = prm.layers[MOUNT_LAYERS[0]]
    hidden = torch.randn(SEQ, BATCH, HIDDEN)
    context = torch.randn(SEQ, BATCH, 1, HIDDEN)

    # a context whose earlier layers did not run: no lookahead residual, no bank ids
    with prm_microbatch_context(_context(prm)), pytest.raises(RuntimeError, match="no cached output of layer 2"):
        layer(hidden, context=context)
    with prm_microbatch_context(_context(prm)), pytest.raises(RuntimeError, match="no Stage-1 bank ids"):
        layer(hidden, context=context, h_prev2=hidden)
    # some PRM inputs and no context to supply the rest
    with pytest.raises(RuntimeError, match="only some of"):
        layer(hidden, context=context, h_prev2=hidden)
    # a mask that is not this microbatch's
    with prm_microbatch_context(_context(prm, prm_active_mask=torch.ones(SEQ + 1, BATCH, dtype=torch.bool))):
        with pytest.raises(ValueError, match="prm_active_mask covers tokens"):
            prm(_input_ids())
    # replayed bank ids outside the wave being trained
    replay = _context(
        prm,
        stage1_router=None,
        active_bank_ids=torch.zeros(SEQ, BATCH, TOP_M, dtype=torch.long),
        active_banks=[TOTAL_BANKS - 2, TOTAL_BANKS - 1],
    )
    with prm_microbatch_context(replay), pytest.raises(RuntimeError, match="outside the active wave"):
        prm(_input_ids())
    # training with no context and no PRM input at all
    with pytest.raises(RuntimeError, match="training without a PRMMicrobatchContext"):
        prm(_input_ids())


def test_eval_without_a_context_bypasses_prm_and_training_raises():
    base, prm = _models()
    _fill_sparse_values(prm)
    input_ids = _input_ids()
    assert prm.training
    with pytest.raises(RuntimeError, match="training without a PRMMicrobatchContext"):
        prm(input_ids)
    prm.eval()
    assert torch.equal(prm(input_ids), base(input_ids))  # the bypass adds nothing; a warning says so


def test_bypass_disabled_runs_training_mode_without_prm_and_without_ema():
    base, prm = _models()
    _fill_sparse_values(prm)
    input_ids = _input_ids()
    centerers = [prm.layers[layer_idx].prm_module.centerer for layer_idx in MOUNT_LAYERS]
    assert prm.training and not is_prm_bypass_disabled()
    with prm_bypass_disabled():
        assert torch.equal(prm(input_ids), base(input_ids))  # no context needed, no error
        with prm_bypass_disabled():  # nests
            assert is_prm_bypass_disabled()
        assert is_prm_bypass_disabled()
        # also wins inside a PRM context (teacher forward next to the student's)
        with prm_microbatch_context(_context(prm)) as ctx:
            assert torch.equal(prm(input_ids), base(input_ids))
        assert not ctx.activated_layers
    assert not is_prm_bypass_disabled()
    assert not any(layer._prm_bypass_warned for layer in prm.layers)
    # nothing was recorded, so nothing commits
    assert all(centerer._pending_sum is None and centerer._pending_count == 0 for centerer in centerers)
    assert commit_prm_centerer_emas(prm) == 0
    assert all(centerer.ema_mean.abs().max().item() == 0.0 for centerer in centerers)
    # the flag is released on an error too, and training without it still raises
    with pytest.raises(KeyError), prm_bypass_disabled():
        raise KeyError("forward failed")
    assert not is_prm_bypass_disabled()
    with pytest.raises(RuntimeError, match="training without a PRMMicrobatchContext"):
        prm(input_ids)


def test_commit_reduces_over_extra_groups_before_the_ema_update(monkeypatch):
    _, prm = _models()
    _fill_sparse_values(prm)
    with prm_microbatch_context(_context(prm)):
        prm(_input_ids())
    centerers = [prm.layers[layer_idx].prm_module.centerer for layer_idx in MOUNT_LAYERS]
    local_means = [centerer._pending_sum / centerer._pending_count for centerer in centerers]

    # stand-in for two-rank groups whose other rank recorded the same tokens: the all-reduce doubles sum and count
    calls: list[object] = []

    def all_reduce(tensor, group=None):
        calls.append(group)
        tensor.mul_(2)

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    dp_group, tp_group, solo = (SimpleNamespace(size=lambda n=n: n) for n in (2, 2, 1))
    moved = commit_prm_centerer_emas(prm, reduce_group=dp_group, extra_reduce_groups=(tp_group, solo))
    assert moved == len(MOUNT_LAYERS)
    assert calls == [tp_group, dp_group] * len(MOUNT_LAYERS)  # a one-rank group needs no collective
    for centerer, mean in zip(centerers, local_means, strict=True):
        torch.testing.assert_close(centerer.ema_mean, (1.0 - centerer.decay) * mean, rtol=1e-5, atol=1e-8)
    assert commit_prm_centerer_emas(prm, extra_reduce_groups=(solo,)) == 0


def test_router_is_restricted_to_the_active_wave():
    _, prm = _models()
    wave = [1, 4, 6]
    with prm_microbatch_context(_context(prm, active_banks=wave)) as ctx:
        prm(_input_ids())
    assert ctx.activated_layers == set(MOUNT_LAYERS)
    routed = ctx.active_bank_ids[ctx.prm_active_mask]
    assert routed.numel() > 0 and set(routed.unique().tolist()) <= set(wave)

    # a router without the restriction is called as before
    class _PlainRouter:
        def __init__(self) -> None:
            self.router = _router()

        def route_turns(self, hidden_states, turn_boundaries, token_ids=None, system_prefix_len=0):
            return self.router.route_turns(
                hidden_states, turn_boundaries, token_ids=token_ids, system_prefix_len=system_prefix_len
            )

    with prm_microbatch_context(_context(prm, stage1_router=_PlainRouter())) as ctx:
        prm(_input_ids())
    assert ctx.activated_layers == set(MOUNT_LAYERS)


def test_block_cap_state_is_dropped_with_the_context():
    _, prm = _models()
    _fill_sparse_values(prm)
    block_cap = prm.config.prm_shared_block_cap
    assert all(prm.layers[layer_idx].prm_module.block_cap is block_cap for layer_idx in MOUNT_LAYERS)
    with prm_microbatch_context(_context(prm)) as ctx:
        logits = prm(_input_ids())
        assert block_cap.cum_prm is not None and block_cap.cum_prm.grad_fn is not None
        assert list(ctx.block_caps.values()) == [block_cap]
    # no tensor (and so no graph) of the microbatch is left on the shared cap
    assert block_cap.cum_prm is None and block_cap.cum_backbone is None and block_cap.last_layer_idx is None
    assert not ctx.block_caps
    _loss(logits).backward()  # the graph itself is intact


def test_lookahead_cache_holds_only_pending_mount_layers():
    _, prm = _models()
    ctx = _context(prm)
    hidden = torch.randn(SEQ, BATCH, HIDDEN, requires_grad=True)
    for layer_idx in range(NUM_LAYERS):
        ctx.record_layer_output(layer_idx, hidden * 2)
    assert set(ctx.lookahead_cache) == set(MOUNT_LAYERS)
    assert all(not cached.requires_grad for cached in ctx.lookahead_cache.values())
    ctx.pop_lookahead(MOUNT_LAYERS[0], hidden)
    assert MOUNT_LAYERS[0] not in ctx.lookahead_cache
    with pytest.raises(RuntimeError, match="must not cross microbatches"):
        ctx.pop_lookahead(MOUNT_LAYERS[1], hidden[:-1])
    with prm_microbatch_context(ctx):
        pass
    assert not ctx.lookahead_cache  # nothing outlives the microbatch


def test_packed_documents_route_independently():
    """Two documents packed into one [T, 1, H] row: Stage-1 pools inside each document only, so replacing the second
    document's hidden states leaves the first document's banks alone."""
    router = _router()
    cu_seqlens = torch.tensor([0, 7, SEQ])
    spans = [[(0, 3), (3, 7)], [(0, SEQ - 7)]]
    hidden = torch.randn(SEQ, 1, HIDDEN, generator=torch.Generator().manual_seed(11))
    other = hidden.clone()
    other[7:] = torch.randn(SEQ - 7, 1, HIDDEN, generator=torch.Generator().manual_seed(12))

    def route(states):
        ctx = PRMMicrobatchContext(
            mount_layers=set(MOUNT_LAYERS),
            router_layer_idx=ROUTER_LAYER,
            cu_seqlens=cu_seqlens,
            turn_spans=spans,
            system_prefix_lens=[3, 0],
            stage1_router=router,
        )
        ctx.maybe_route(ROUTER_LAYER - 1, states)
        assert ctx.active_bank_ids is None  # only the router layer routes
        ctx.maybe_route(ROUTER_LAYER, states)
        return ctx

    first, second = route(hidden), route(other)
    assert first.document_segments(SEQ, 1) == [(0, 0, 7), (0, 7, SEQ)]
    assert torch.equal(first.active_bank_ids[:7], second.active_bank_ids[:7])
    assert not first.prm_active_mask[:3].any() and first.prm_active_mask[3:].all()
    # each document's bank ids are what the router gives that document alone
    _, doc_bank_ids, _ = router.route_turns(hidden[7:, 0], spans[1])
    assert torch.equal(first.active_bank_ids[7:, 0], doc_bank_ids)

    with pytest.raises(ValueError, match="do not tile"):
        PRMMicrobatchContext(
            mount_layers=set(MOUNT_LAYERS), cu_seqlens=[0, 7, SEQ + 1], stage1_router=router
        ).record_layer_output(MOUNT_LAYERS[0] - 2, hidden)


# ---- sequence parallelism: TP_SIZE gloo ranks, each holding a [SEQ / TP_SIZE, B, H] shard -----------------------


def _reference_stack() -> _Stack:
    """The full-sequence model the sequence-parallel ranks are compared with: one sparse table per mounted layer,
    which is what a layer builds from ``config.prm_sharding_layout``, with trained (non-zero) values."""
    torch.manual_seed(0)
    model = _Stack(enable_prm_v6=True, shared_table=False)
    _fill_sparse_values(model)
    return model


def _run_and_collect(model: _Stack) -> dict:
    """One forward and backward in a microbatch context: logits, every mounted layer's PRM delta, PRM gradients."""
    deltas: dict[int, torch.Tensor] = {}
    handles = [
        model.layers[layer_idx].prm_module.register_forward_hook(
            lambda m, a, out, layer_idx=layer_idx: deltas.__setitem__(layer_idx, out.detach().clone())
        )
        for layer_idx in MOUNT_LAYERS
    ]
    mask = torch.ones(SEQ, BATCH, dtype=torch.bool)
    mask[SEQ - 1, 1] = False
    with prm_microbatch_context(_context(model, prm_active_mask=mask)) as ctx:
        logits = model(_input_ids())
        _loss(logits).backward()
    for handle in handles:
        handle.remove()
    grads = {
        name: param.grad.clone()
        for name, param in model.named_parameters()
        if ".prm_module." in name and param.grad is not None
    }
    return dict(
        logits=logits.detach(),
        deltas=deltas,
        grads=grads,
        activated=sorted(ctx.activated_layers),
        mask=ctx.prm_active_mask.clone(),
        bank_ids=ctx.active_bank_ids.clone(),
        leftover_lookahead=len(ctx.lookahead_cache),
    )


def _map_tensors(value, convert):
    if isinstance(value, dict):
        return {key: _map_tensors(item, convert) for key, item in value.items()}
    return value if isinstance(value, (bool, int, list)) else convert(value)


def _sequence_parallel_worker(rank: int, port: int, striped: bool, results) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=TP_SIZE)
    try:
        torch.set_num_threads(1)
        torch.cuda.current_device = lambda: "cpu"  # Megatron's sequence gather allocates its output there
        tp_group = dist.group.WORLD
        reference = _reference_stack()
        config_fields = {}
        if striped:
            # the TP ranks stripe every bank's slots, as the 8 GPUs of a node do
            config_fields = dict(
                prm_sharding_layout=RankShardLayout(
                    local_bank_ids=tuple(range(TOTAL_BANKS)), local_world_size=TP_SIZE, local_rank=rank
                ),
                prm_reduce_group=tp_group,
            )
        model = _Stack(enable_prm_v6=True, shared_table=False, sp_group=tp_group, config_fields=config_fields)
        dense = {name: value for name, value in reference.state_dict().items() if ".memory_table." not in name}
        missing, unexpected = model.load_state_dict(dense if striped else reference.state_dict(), strict=False)
        assert not unexpected and all(".memory_table." in name for name in missing), (missing, unexpected)
        if striped:
            for layer_idx in MOUNT_LAYERS:
                table = model.layers[layer_idx].prm_module.memory_table
                assert table.local_world_size == TP_SIZE and table.reduce_group is tp_group
                table.load_local_shard_from(reference.layers[layer_idx].prm_module.memory_table)
        collected = _run_and_collect(model)
        collected["gathers_sequence"] = [model.layers[i]._prm_gathers_sequence for i in MOUNT_LAYERS]
        collected["sums_tp_grads"] = all(
            getattr(param, "sum_gradients_across_tp_domain", False)
            for layer_idx in MOUNT_LAYERS
            for param in model.layers[layer_idx].prm_module.parameters()
        )
        # as numpy: a tensor would cross the manager through shared memory that this process has to outlive
        results[rank] = _map_tensors(collected, lambda tensor: tensor.numpy())
    finally:
        dist.destroy_process_group()


def _assert_same(actual: torch.Tensor, expected: torch.Tensor, what: object) -> None:
    """Equal up to float32 rounding: a shard is a different matmul batch than the full sequence, so the same
    per-token arithmetic rounds differently (about 1e-7 here) and the two runs are not bitwise equal."""
    scale = float(expected.abs().max())
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=2e-4 * scale, msg=str(what))


def _run_sequence_parallel(striped: bool) -> tuple[dict, list[dict]]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    results = mp.Manager().dict()
    mp.start_processes(_sequence_parallel_worker, args=(port, striped, results), nprocs=TP_SIZE, start_method="spawn")
    assert len(results) == TP_SIZE, sorted(results.keys())
    ranks = [_map_tensors(results[rank], torch.from_numpy) for rank in range(TP_SIZE)]
    reference = _run_and_collect(_reference_stack())
    assert all(delta.abs().max() > 0 for delta in reference["deltas"].values())
    for collected in ranks:
        assert collected["activated"] == list(MOUNT_LAYERS)
        assert collected["leftover_lookahead"] == 0
        # every rank routed the whole documents from the gathered router-layer output
        assert torch.equal(collected["bank_ids"], reference["bank_ids"])
        assert torch.equal(collected["mask"], reference["mask"])
    return reference, ranks


def test_sequence_parallel_shards_reproduce_the_full_sequence_prm():
    """SP with a replicated table: each TP rank runs the bypass on its own shard, with its shard of the
    full-sequence bank ids and mask. The shards' deltas, concatenated, are the full-sequence run's, and the
    shards' PRM gradients sum to its gradients."""
    reference, ranks = _run_sequence_parallel(striped=False)
    for layer_idx in MOUNT_LAYERS:
        delta = torch.cat([collected["deltas"][layer_idx] for collected in ranks], dim=0)
        assert all(collected["deltas"][layer_idx].shape[0] == SEQ // TP_SIZE for collected in ranks)
        _assert_same(delta, reference["deltas"][layer_idx], layer_idx)
        # the comparison tells shards apart: in any other order they are not the full-sequence delta
        swapped = torch.cat([collected["deltas"][layer_idx] for collected in reversed(ranks)], dim=0)
        assert (swapped - reference["deltas"][layer_idx]).abs().max() > 1e-2
    for collected in ranks:
        assert collected["gathers_sequence"] == [False] * len(MOUNT_LAYERS)
        assert collected["sums_tp_grads"]  # each rank's PRM gradients are its shard's part
        _assert_same(collected["logits"], reference["logits"], "logits")
    assert reference["grads"]
    for name, grad in reference["grads"].items():
        summed = sum(collected["grads"][name] for collected in ranks if name in collected["grads"])
        _assert_same(summed, grad, name)


def test_sequence_parallel_with_tp_striped_table_gathers_the_sequence():
    """SP with the table's slots striped over the TP ranks (the production node layout): the stripe all-reduce
    needs every rank to feed the same tokens, so the layer gathers the shards around the bypass. Every rank then
    holds the full-sequence delta and complete dense gradients; its table gradients are its slot stripe's."""
    reference, ranks = _run_sequence_parallel(striped=True)
    for rank, collected in enumerate(ranks):
        assert collected["gathers_sequence"] == [True] * len(MOUNT_LAYERS)
        assert not collected["sums_tp_grads"]  # complete on every rank: summing over TP would count them 4 times
        for layer_idx in MOUNT_LAYERS:
            _assert_same(collected["deltas"][layer_idx], reference["deltas"][layer_idx], layer_idx)
        _assert_same(collected["logits"], reference["logits"], "logits")
        for name, grad in reference["grads"].items():
            if ".memory_table." in name:
                grad = grad[rank::TP_SIZE]
                if name not in collected["grads"] or grad.abs().max() == 0:
                    # no token hit this rank's stripe of the bank
                    assert grad.abs().max() == 0, name
                    assert name not in collected["grads"] or collected["grads"][name].abs().max() == 0, name
                    continue
            _assert_same(collected["grads"][name], grad, name)
        assert set(collected["grads"]) <= set(reference["grads"])


def test_tp_striped_table_needs_a_reduce_group_and_a_resolved_layout():
    stripe = RankShardLayout(local_bank_ids=tuple(range(TOTAL_BANKS)), local_world_size=TP_SIZE, local_rank=1)
    with pytest.raises(ValueError, match="no reduce_group"):
        _Stack(enable_prm_v6=True, shared_table=False, config_fields=dict(prm_sharding_layout=stripe))
    with pytest.raises(TypeError, match="RankShardLayout or TwoLevelShardingLayout"):
        _Stack(enable_prm_v6=True, shared_table=False, config_fields=dict(prm_sharding_layout="ep32-dp6"))

    whole = RankShardLayout(local_bank_ids=tuple(range(TOTAL_BANKS)))
    model = _Stack(
        enable_prm_v6=True,
        shared_table=False,
        config_fields=dict(prm_sharding_layout=whole, prm_sparse_grad=True),
    )
    tables = [model.layers[layer_idx].prm_module.memory_table for layer_idx in MOUNT_LAYERS]
    assert all(table.sharding_layout is whole and table.sparse_grad for table in tables)
    assert len({id(table) for table in tables}) == len(MOUNT_LAYERS)


class _FakeGroup:
    """A process group as the table checks see it: its size and its global ranks."""

    def __init__(self, ranks) -> None:
        self.ranks = tuple(ranks)

    def size(self) -> int:
        return len(self.ranks)


def _fake_group_ranks(monkeypatch) -> None:
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: list(group.ranks))


def _tp_stack(tp_group, stripe_rank: int, width: int, reduce_group=None, **fields) -> _Stack:
    """A model of one TP rank without sequence parallelism whose table stripe is ``stripe_rank`` of ``width``."""
    stripe = RankShardLayout(local_bank_ids=tuple(range(TOTAL_BANKS)), local_world_size=width, local_rank=stripe_rank)
    config_fields = dict(
        sequence_parallel=False,
        prm_sharding_layout=stripe,
        prm_reduce_group=tp_group if reduce_group is None else reduce_group,
        **fields,
    )
    return _Stack(enable_prm_v6=True, shared_table=False, sp_group=tp_group, config_fields=config_fields)


def test_tp_ranks_build_bitwise_identical_dense_params_whatever_their_table_stripe(monkeypatch):
    """PKM_GRID^2 = 36 slots over 8 stripes: ranks 0-3 hold 5 rows a bank, ranks 4-7 hold 4. The stripes'
    initialization must not move any other parameter, so every TP rank builds the same Reader and backbone."""
    _fake_group_ranks(monkeypatch)
    tp_group = _FakeGroup(range(8))
    assert {RankShardLayout((0,), 8, rank).num_local_slots(PKM_GRID**2) for rank in range(8)} == {4, 5}
    states = []
    for stripe_rank in range(8):
        torch.manual_seed(0)
        model = _tp_stack(tp_group, stripe_rank, width=8)
        assert all(model.layers[i].prm_module.memory_table.reduce_group is tp_group for i in MOUNT_LAYERS)
        states.append({name: t for name, t in model.state_dict().items() if ".memory_table." not in name})
    assert any(".prm_module.reader." in name for name in states[0])
    for state in states[1:]:
        assert state.keys() == states[0].keys()
        assert all(torch.equal(state[name], states[0][name]) for name in state), [
            name for name in state if not torch.equal(state[name], states[0][name])
        ]
    # the mounted layers' Readers are keyed by their own layer index, and by the run's seed
    readers = [states[0][f"layers.{i}.prm_module.reader.q_proj.weight"] for i in MOUNT_LAYERS]
    assert not any(torch.equal(readers[0], other) for other in readers[1:])
    torch.manual_seed(0)
    reseeded = _tp_stack(tp_group, 0, width=8, prm_init_seed=DEFAULT_PRM_INIT_SEED + 1)
    assert not torch.equal(reseeded.layers[MOUNT_LAYERS[0]].prm_module.reader.q_proj.weight, readers[0])


def test_table_reduce_group_must_be_exactly_the_tp_group(monkeypatch):
    _fake_group_ranks(monkeypatch)
    tp_group = _FakeGroup([8, 9, 10, 11])
    # the TP group itself (another object with the same ranks is the same group), with or without SP
    model = _tp_stack(tp_group, 1, width=4, reduce_group=_FakeGroup([8, 9, 10, 11]))
    assert not any(model.layers[i]._prm_gathers_sequence for i in MOUNT_LAYERS)
    # same size, other ranks (a DP or EP group): the stripes would sum different tokens
    for ranks in ([8, 9, 10, 12], [0, 8, 16, 24], [11, 10, 9, 8]):
        with pytest.raises(ValueError, match="must be this layer's TP group"):
            _tp_stack(tp_group, 1, width=4, reduce_group=_FakeGroup(ranks))
    # no TP group at all, but a multi-rank reduce group
    stripe = RankShardLayout(local_bank_ids=tuple(range(TOTAL_BANKS)), local_world_size=2, local_rank=0)
    with pytest.raises(ValueError, match="no TP group"):
        _Stack(
            enable_prm_v6=True,
            shared_table=False,
            config_fields=dict(prm_sharding_layout=stripe, prm_reduce_group=_FakeGroup([0, 1])),
        )
    # a one-rank reduce group without a TP group is the unsharded table
    whole = RankShardLayout(local_bank_ids=tuple(range(TOTAL_BANKS)))
    _Stack(
        enable_prm_v6=True,
        shared_table=False,
        config_fields=dict(prm_sharding_layout=whole, prm_reduce_group=_FakeGroup([0])),
    )


def test_resolved_mount_layers_are_reused(monkeypatch):
    calls = []
    resolve = layers.resolve_prm_mount_layers
    monkeypatch.setattr(
        layers, "resolve_prm_mount_layers", lambda value, num_layers: calls.append(value) or resolve(value, num_layers)
    )
    model = _Stack(enable_prm_v6=True)  # get_kimi_k3_spec resolved config.prm_mount_layers to a tuple
    assert calls == [] and [i for i, layer in enumerate(model.layers) if layer.prm_module is not None] == list(
        MOUNT_LAYERS
    )
    raw = _Stack(enable_prm_v6=True, config_fields=dict(prm_mount_layers="4,7"))  # a raw spelling still resolves
    assert calls and [i for i, layer in enumerate(raw.layers) if layer.prm_module is not None] == [4, 7]


def test_cutoff_layer_detaches_the_snapshot_bank_without_making_it_a_grad_leaf():
    _, prm = _models()
    cutoff = prm.layers[CUTOFF_LAYER]
    seen = {}
    forward_layer = cutoff._forward_layer

    def spy(hidden_states, context, **kwargs):
        seen.update(hidden_states=hidden_states, context=context)
        return forward_layer(hidden_states, context, **kwargs)

    cutoff._forward_layer = spy
    with prm_microbatch_context(_context(prm)):
        _loss(prm(_input_ids())).backward()
    assert seen["hidden_states"].grad_fn is None and seen["hidden_states"].requires_grad
    assert seen["context"] is not None and seen["context"].shape[-2] > 0
    assert seen["context"].grad_fn is None and not seen["context"].requires_grad


def test_prm_v6_rejects_full_recompute_and_records_the_run_seed():
    check = kimi_model.check_frozen_expert_config
    with pytest.raises(AssertionError, match="recompute-granularity full"):
        check(SimpleNamespace(recompute_granularity="full"), mxfp4_experts=False, enable_prm_v6=True)
    for granularity in ("selective", None):
        check(SimpleNamespace(recompute_granularity=granularity), mxfp4_experts=False, enable_prm_v6=True)
    check(SimpleNamespace(recompute_granularity="full"), mxfp4_experts=True, enable_prm_v6=False)  # PRM off

    full_recompute = _config(enable_prm_v6=False)
    full_recompute.recompute_granularity = "full"
    with pytest.raises(AssertionError, match="outside prm_microbatch_context"):
        _apply_prm_args(SimpleNamespace(enable_prm_v6=True, prm_mount_layers="4,7"), full_recompute)

    assert _config(enable_prm_v6=True).prm_init_seed == DEFAULT_PRM_INIT_SEED  # args without a seed
    seeded = _config(enable_prm_v6=False)
    _apply_prm_args(SimpleNamespace(enable_prm_v6=True, prm_mount_layers="4,7"), seeded, seed=4321)
    assert seeded.prm_init_seed == 4321


# ---- MoE experts: PRM-V6 mode with the global layer index -------------------------------------------------------


class _FakeGroupedLinear(nn.Module):
    """The PRM-V6 surface of the frozen MXFP4 grouped linears."""

    def __init__(self) -> None:
        super().__init__()
        self.enable_prm_v6, self.layer_idx = False, 0

    def set_prm_v6_mode(self, enabled=True, layer_idx=0, bf16_dx_layers=None) -> None:
        del bf16_dx_layers
        self.enable_prm_v6, self.layer_idx = enabled, layer_idx


class _FakeMoE(MoELayer):
    """A ``MoELayer`` as far as the transformer layer can tell, holding ``experts.linear_fc1`` / ``linear_fc2``."""

    def __init__(self, config, **kwargs) -> None:
        nn.Module.__init__(self)
        del config, kwargs
        self.experts = nn.Module()
        self.experts.linear_fc1 = _FakeGroupedLinear()
        self.experts.linear_fc2 = _FakeGroupedLinear()

    def set_layer_number(self, layer_number: int) -> None:
        del layer_number  # the real one forwards it to the token router, which this stand-in lacks


def _moe_layers(enable_prm_v6: bool) -> list:
    config = _config(enable_prm_v6)
    submodules = TransformerLayerSubmodules(
        input_layernorm=_norm, self_attention=_CausalMixAttention, pre_mlp_layernorm=_norm, mlp=_FakeMoE
    )
    pg_collection = SimpleNamespace(tp=None, pp=None, cp=None)
    return [
        layers.KimiK3TransformerLayer(
            config=config, submodules=submodules, layer_number=layer_number, pg_collection=pg_collection
        )
        for layer_number in range(1, NUM_LAYERS + 1)
    ]


def test_moe_experts_get_prm_mode_and_their_global_layer_index():
    """Every MoE layer, mounted or not: ``MILES_PRM_BF16_DX_LAYERS`` names global layer indices."""
    for layer_idx, layer in enumerate(_moe_layers(enable_prm_v6=True)):
        assert layer.is_moe_layer
        for linear in (layer.mlp.experts.linear_fc1, layer.mlp.experts.linear_fc2):
            assert linear.enable_prm_v6 is True
            assert linear.layer_idx == layer_idx
    for layer in _moe_layers(enable_prm_v6=False):
        assert not layer.mlp.experts.linear_fc1.enable_prm_v6 and layer.mlp.experts.linear_fc1.layer_idx == 0
    # a dense layer has no experts to bind
    assert not any(layer.is_moe_layer for layer in _models()[1].layers)


# ---- BF16: float32 gate, EMA and cap tail -----------------------------------------------------------------------


def _reader_gammas(model: _Stack) -> list[nn.Parameter]:
    return [model.layers[layer_idx].prm_module.reader.gamma for layer_idx in MOUNT_LAYERS]


def _centerers(model: _Stack) -> list[CausalMeanCenterer]:
    return [model.layers[layer_idx].prm_module.centerer for layer_idx in MOUNT_LAYERS]


def test_bf16_model_keeps_gamma_float32_and_step0_is_bitwise_the_base_model():
    base, prm = _models()
    base.bfloat16()
    prm.bfloat16()
    assert all(gamma.dtype == torch.float32 and gamma.item() == 1.0 for gamma in _reader_gammas(prm))
    assert all(centerer.ema_mean.dtype == torch.float32 for centerer in _centerers(prm))
    reader = prm.layers[MOUNT_LAYERS[0]].prm_module.reader
    assert reader.q_proj.weight.dtype == torch.bfloat16 and reader.k1.dtype == torch.bfloat16

    deltas: dict[int, torch.Tensor] = {}
    for layer_idx in MOUNT_LAYERS:
        prm.layers[layer_idx].prm_module.register_forward_hook(
            lambda m, a, out, layer_idx=layer_idx: deltas.__setitem__(layer_idx, out.detach())
        )
    input_ids = _input_ids()
    base_logits = base(input_ids)
    with prm_microbatch_context(_context(prm)) as ctx:
        prm_logits = prm(input_ids)
    assert ctx.activated_layers == set(MOUNT_LAYERS)
    assert prm_logits.dtype == torch.bfloat16
    assert (prm_logits.float() - base_logits.float()).abs().max().item() == 0.0
    for layer_idx in MOUNT_LAYERS:
        # the bypass hands the residual stream its own dtype, and at step 0 an exact zero
        assert deltas[layer_idx].dtype == torch.bfloat16
        assert deltas[layer_idx].abs().max().item() == 0.0

    # once the values moved, the float32 gate trains
    _fill_sparse_values(prm)
    with prm_microbatch_context(_context(prm)):
        _loss(prm(input_ids)).backward()
    for gamma in _reader_gammas(prm):
        assert gamma.grad is not None and gamma.grad.dtype == torch.float32 and gamma.grad.abs() > 0
    # casting again (Float16Module on an already cast model) changes nothing
    with torch.no_grad():
        _reader_gammas(prm)[0].fill_(1.001)  # not representable in BF16
    prm.bfloat16()
    assert _reader_gammas(prm)[0].item() == torch.tensor(1.001).item()
    prm.float()
    assert all(gamma.dtype == torch.float32 for gamma in _reader_gammas(prm))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_centerer_ema_commits_once_per_step_from_the_real_layers(dtype):
    _, prm = _models()
    _fill_sparse_values(prm)
    if dtype == torch.bfloat16:
        prm.bfloat16()
    centerers = _centerers(prm)
    recorded: dict[int, list[torch.Tensor]] = {layer_idx: [] for layer_idx in MOUNT_LAYERS}
    for layer_idx, centerer in zip(MOUNT_LAYERS, centerers, strict=True):
        centerer.register_forward_hook(
            lambda m, args, out, layer_idx=layer_idx: recorded[layer_idx].append(args[0].detach()[args[1]].float())
        )

    # two microbatches of one optimizer step: both are centered with the pre-step mean
    for seed in (1, 2):
        with prm_microbatch_context(_context(prm)):
            _loss(prm(_input_ids(seed))).backward()
        assert all(centerer.ema_mean.abs().max().item() == 0.0 for centerer in centerers)
    assert commit_prm_centerer_emas(prm) == len(MOUNT_LAYERS)
    for layer_idx, centerer in zip(MOUNT_LAYERS, centerers, strict=True):
        assert centerer.ema_mean.dtype == torch.float32
        assert centerer.ema_mean.abs().max() > 0
        step_mean = torch.cat(recorded[layer_idx]).mean(dim=0)
        torch.testing.assert_close(centerer.ema_mean, (1.0 - centerer.decay) * step_mean, rtol=1e-4, atol=1e-7)
    # nothing is pending after the commit
    assert commit_prm_centerer_emas(prm) == 0

    # a cast keeps the float32 values
    committed = [centerer.ema_mean.clone() for centerer in centerers]
    prm.bfloat16()
    assert all(centerer.ema_mean.dtype == torch.float32 for centerer in centerers)
    assert all(torch.equal(centerer.ema_mean, before) for centerer, before in zip(centerers, committed, strict=True))
    if dtype == torch.float32:
        prm.float()

    def run_and_commit() -> int:
        with prm_microbatch_context(_context(prm)):
            prm(_input_ids(3))
        return commit_prm_centerer_emas(prm)

    # OPD stages freeze the EMA
    for centerer in centerers:
        centerer.freeze_ema = True
    assert run_and_commit() == 0
    for centerer in centerers:
        centerer.freeze_ema = False
    # eval never moves it
    prm.eval()
    assert run_and_commit() == 0
    assert all(torch.equal(centerer.ema_mean, before) for centerer, before in zip(centerers, committed, strict=True))
    # and training moves it again
    prm.train()
    assert run_and_commit() == len(MOUNT_LAYERS)
    assert not any(
        torch.equal(centerer.ema_mean, before) for centerer, before in zip(centerers, committed, strict=True)
    )


# ---- JSONLCPTStreamDataset samples through from_packed_sample ---------------------------------------------------

CPT_SEQ, CPT_EOS, CPT_PAD = 96, VOCAB - 2, VOCAB - 1


def _char_tokens(text: str) -> list[int]:
    return [ord(char) % (VOCAB - 2) for char in text]


def _packed_samples(tmp_path) -> list:
    """Chat and text documents packed to ``CPT_SEQ`` tokens: several documents in a sample, documents cut at a
    sample boundary and continued in the next, and a padded last sample."""
    records = [
        {"text": "plain text document"},
        {
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "first answer"},
                {"role": "user", "content": "second question"},
                {"role": "assistant", "content": "second answer"},
            ]
        },
        {"text": "another short text"},
        {
            "messages": [
                {"role": "system", "content": "tools: none"},
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
            ]
        },
    ]
    path = tmp_path / "cpt.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    dataset = JSONLCPTStreamDataset(
        str(path),
        tokenizer=_char_tokens,
        seq_len=CPT_SEQ,
        eos_token_id=CPT_EOS,
        pad_token_id=CPT_PAD,
        vocab_size=VOCAB,
    )
    samples = list(dataset)
    assert len(samples) >= 3
    assert any(len(sample.doc_boundaries) >= 2 for sample in samples)  # several documents in one sample
    assert any(
        first.doc_indices[-1] == second.doc_indices[0] for first, second in zip(samples[:-1], samples[1:], strict=True)
    )  # a document continued across samples
    assert any(sample.sys_lens[0] > 0 for sample in samples) and any(max(sample.sys_lens) > 0 for sample in samples)
    assert samples[-1].num_real_tokens < CPT_SEQ  # tail padding
    return samples


def _off_ranges(sample) -> list[tuple[int, int]]:
    """The [System + Tools] prefix of every segment, and the padding."""
    ranges = [
        (start, start + sys_len) for (start, _), sys_len in zip(sample.doc_boundaries, sample.sys_lens, strict=True)
    ]
    return [*ranges, (sample.num_real_tokens, CPT_SEQ)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batched", [False, True])
def test_packed_cpt_samples_drive_the_real_layers_end_to_end(tmp_path, dtype, batched):
    samples = _packed_samples(tmp_path)
    _, prm = _models()
    _fill_sparse_values(prm)
    if dtype == torch.bfloat16:
        prm.bfloat16()
    deltas: dict[int, torch.Tensor] = {}
    for layer_idx in MOUNT_LAYERS:
        prm.layers[layer_idx].prm_module.register_forward_hook(
            lambda m, a, out, layer_idx=layer_idx: deltas.__setitem__(layer_idx, out.detach())
        )
    # [T, 1]: one packed sample; [S, B]: the last two samples (a continued document, and the padded one) as rows
    microbatches = [samples[-2:]] if batched else [[sample] for sample in samples]
    saw_active_microbatch = False
    for rows in microbatches:
        prm.zero_grad(set_to_none=True)
        deltas.clear()
        ctx = PRMMicrobatchContext.from_packed_sample(
            prm.config, rows if batched else rows[0], stage1_router=_router()
        )
        input_ids = torch.stack([sample.input_ids for sample in rows], dim=1)  # [S, B]
        with prm_microbatch_context(ctx):
            logits = prm(input_ids)
            _loss(logits).backward()
        assert logits.dtype == dtype and torch.isfinite(logits.float()).all()
        assert ctx.activated_layers == set(MOUNT_LAYERS) and not ctx.lookahead_cache
        assert ctx.prm_active_mask.shape == (CPT_SEQ, len(rows))
        assert set(deltas) == set(MOUNT_LAYERS)

        data_mask = torch.stack([sample.prm_active_mask for sample in rows], dim=1)
        assert not (ctx.prm_active_mask & ~data_mask).any()  # the data pipeline's mask is authoritative
        for row, sample in enumerate(rows):
            segments = [segment for segment in ctx.document_segments(CPT_SEQ, len(rows)) if segment[0] == row]
            padded = sample.num_real_tokens < CPT_SEQ
            assert len(segments) == len(sample.doc_boundaries) + int(padded)
            assert [(start, end) for _, start, end in segments[: len(sample.doc_boundaries)]] == sample.doc_boundaries
            # each turn is active from its causal anchor on, on one bank set, and off before it
            all_segments = ctx.document_segments(CPT_SEQ, len(rows))
            for (seg_row, doc_start, _), spans in zip(all_segments, ctx.turn_spans, strict=True):
                if seg_row != row:
                    continue
                for turn_start, turn_end, anchor_end in spans:
                    start, end, anchor = doc_start + turn_start, doc_start + turn_end, doc_start + anchor_end
                    assert start < anchor <= end
                    assert not ctx.prm_active_mask[start:anchor, row].any()
                    if anchor < end:
                        assert ctx.prm_active_mask[anchor:end, row].all()
                        assert (ctx.active_bank_ids[anchor:end, row] == ctx.active_bank_ids[anchor, row]).all()
            for start, end in _off_ranges(sample):
                assert not ctx.prm_active_mask[start:end, row].any()
                for layer_idx in MOUNT_LAYERS:
                    assert deltas[layer_idx][start:end, row].abs().sum().item() == 0.0, (layer_idx, start, end)
        has_active = bool(ctx.prm_active_mask.any())
        for layer_idx in MOUNT_LAYERS:
            delta = deltas[layer_idx]
            assert delta.dtype == dtype
            assert delta[~ctx.prm_active_mask].abs().sum().item() == 0.0
            if has_active:
                assert delta[ctx.prm_active_mask].abs().max() > 0
        if has_active:
            saw_active_microbatch = True
            table, reader = _prm_param_groups(prm)
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in table)
            assert all(p.grad is not None and torch.isfinite(p.grad.float()).all() for p in reader)
    assert saw_active_microbatch
    assert commit_prm_centerer_emas(prm) == len(MOUNT_LAYERS)
    assert all(centerer.ema_mean.dtype == torch.float32 for centerer in _centerers(prm))


def test_from_packed_sample_layout_and_overrides(tmp_path):
    samples = _packed_samples(tmp_path)
    _, prm = _models()
    padded = samples[-1]
    ctx = PRMMicrobatchContext.from_packed_sample(prm.config, padded, stage1_router=_router())
    assert ctx.cutoff_layer_idx == CUTOFF_LAYER  # the config's
    segments = ctx.document_segments(CPT_SEQ, 1)
    assert segments[-1] == (0, padded.num_real_tokens, CPT_SEQ)  # the padding document
    assert ctx.turn_spans[-1] == [] and ctx.system_prefix_lens[-1] == CPT_SEQ - padded.num_real_tokens
    assert len(ctx.turn_spans) == len(ctx.system_prefix_lens) == len(segments)
    # turn spans are relative to their document, and together they are the sample's global ones
    rebuilt = [
        (start + doc_start, end + doc_start)
        for (_, doc_start, _), spans in zip(segments, ctx.turn_spans, strict=True)
        for start, end, _ in spans
    ]
    assert rebuilt == padded.turn_spans
    # every span carries its causal anchor: a leading window of the (fully supervised) CPT turn
    for (_, doc_start, _), spans, sys_len in zip(segments, ctx.turn_spans, ctx.system_prefix_lens, strict=True):
        for start, end, anchor in spans:
            content_start = max(start, sys_len)
            assert (
                anchor == causal_anchor_end(padded.loss_mask, doc_start + content_start, doc_start + end) - doc_start
            )
            assert content_start < anchor <= end
    assert ctx.system_prefix_lens[:-1] == padded.sys_lens
    assert torch.equal(ctx.token_ids[:, 0], padded.input_ids)

    full_graph = PRMMicrobatchContext.from_packed_sample(
        prm.config, padded, stage1_router=_router(), cutoff_layer_idx=None
    )
    assert full_graph.cutoff_layer_idx is None
    # OPD replay: preset bank ids, no router
    replay = PRMMicrobatchContext.from_packed_sample(
        prm.config, padded, active_bank_ids=torch.zeros(CPT_SEQ, 1, TOP_M, dtype=torch.long)
    )
    assert replay.stage1_router is None and replay.active_bank_ids is not None

    broken = copy.copy(padded)
    broken.turn_spans = [(padded.doc_boundaries[0][1] - 1, padded.doc_boundaries[0][1] + 1)]
    if len(padded.doc_boundaries) > 1:
        with pytest.raises(ValueError, match="not inside one of"):
            PRMMicrobatchContext.from_packed_sample(prm.config, broken, stage1_router=_router())
    with pytest.raises(ValueError, match="share a sequence length"):
        short = copy.copy(padded)
        short.input_ids = padded.input_ids[:-1]
        PRMMicrobatchContext.from_packed_sample(prm.config, [padded, short], stage1_router=_router())


# ---- causal Stage-1 anchors of packed samples ---------------------------------------------------------------------


def test_causal_anchor_end_prompt_prefix_and_cpt_window():
    ones = torch.ones(5000)
    assert causal_anchor_end(ones, 10, 4010) == 10 + 256  # long CPT turn: the window is capped
    assert causal_anchor_end(ones, 10, 110) == 10 + 12  # len // 8
    assert causal_anchor_end(ones, 10, 13) == 11  # at least one anchor token
    prompt = torch.ones(40)
    prompt[5:12] = 0.0  # prompt tokens, then the supervised answer
    assert causal_anchor_end(prompt, 5, 30) == 12
    unsupervised = torch.zeros(40)
    assert causal_anchor_end(unsupervised, 5, 30) == 30  # nothing supervised after the prompt: nothing active
    assert causal_anchor_end(ones, 30, 30) == 30 and causal_anchor_end(ones, 31, 30) == 30  # no content


def _chat_packed_sample() -> PackedCPTSample:
    """Two documents and padding: a chat document whose second turn is prompt + answer, and a text document."""
    seq_len, real = 40, 36
    loss_mask = torch.ones(seq_len)
    loss_mask[4:9] = 0.0  # the prompt of turn (4, 16)
    loss_mask[30:36] = 0.0  # a turn with no supervised token
    loss_mask[real:] = 0.0
    prm_active = torch.ones(seq_len, dtype=torch.bool)
    prm_active[:4] = False  # [System + Tools] of document 0
    prm_active[real:] = False
    return PackedCPTSample(
        input_ids=torch.arange(seq_len) % (VOCAB - 2),
        labels=torch.full((seq_len,), -100),
        loss_mask=loss_mask,
        position_ids=torch.zeros(seq_len, dtype=torch.long),
        cu_seqlens=torch.tensor([0, 24, real], dtype=torch.int32),
        doc_boundaries=[(0, 24), (24, real)],
        prm_active_mask=prm_active,
        turn_spans=[(4, 16), (16, 24), (24, 30), (30, 36)],
        doc_hashes=[0, 1],
        doc_indices=[0, 1],
        sys_lens=[4, 0],
        num_real_tokens=real,
    )


def _route_packed(sample: PackedCPTSample, hidden: torch.Tensor) -> PRMMicrobatchContext:
    config = SimpleNamespace(
        prm_mount_layers=MOUNT_LAYERS,
        prm_router_layer_idx=ROUTER_LAYER,
        prm_cutoff_layer_idx=None,
        prm_active_banks=None,
    )
    ctx = PRMMicrobatchContext.from_packed_sample(config, sample, stage1_router=_router())
    ctx.maybe_route(ROUTER_LAYER, hidden)
    return ctx


def test_from_packed_sample_routes_every_turn_from_its_past_only():
    sample = _chat_packed_sample()
    hidden = torch.randn(40, 1, HIDDEN, generator=torch.Generator().manual_seed(3))
    ctx = _route_packed(sample, hidden)
    # doc-relative (turn_start, turn_end, anchor_end): the prompt anchors the answer, a CPT turn its first tokens
    assert ctx.turn_spans == [[(4, 16, 9), (16, 24, 17)], [(0, 6, 1), (6, 12, 12)], []]
    expected = torch.zeros(40, dtype=torch.bool)
    for start, end in ((9, 16), (17, 24), (25, 30)):
        expected[start:end] = True
    assert torch.equal(ctx.prm_active_mask[:, 0], expected)

    # no future leak: rewriting any turn from its anchor on changes no bank id and no mask bit anywhere
    for anchor, end in ((9, 16), (17, 24), (25, 30), (36, 36)):
        future = hidden.clone()
        future[anchor:end] = 50.0 * torch.randn(end - anchor, 1, HIDDEN)
        rerouted = _route_packed(sample, future)
        assert torch.equal(rerouted.active_bank_ids, ctx.active_bank_ids)
        assert torch.equal(rerouted.prm_active_mask, ctx.prm_active_mask)
    # while the anchor is what routes the turn
    anchored = hidden.clone()
    anchored[4:9] = 50.0 * torch.randn(5, 1, HIDDEN, generator=torch.Generator().manual_seed(4))
    assert not torch.equal(_route_packed(sample, anchored).active_bank_ids[9:16], ctx.active_bank_ids[9:16])
