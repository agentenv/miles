from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from miles_plugins.models.deepseek_v4_1 import engram
from miles_plugins.models.deepseek_v4_1.deepseek_v4_1 import quiesce_cpu_offload_pool


class Projection(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


def _layer(layer_id):
    # Use the real hash, FP8/scale lookup and gated residual with a tiny frozen table.
    layer = engram.DeepSeekV41Engram.__new__(engram.DeepSeekV41Engram)
    nn.Module.__init__(layer)
    layer.layer_id = layer_id
    layer.sequence_parallel = False
    layer.cp_size = 1
    layer.hc_mult, layer.dim = 2, 4
    layer.eps, layer.clamp_value = 1e-5, 1e-6
    layer.max_ngram_size = 2
    layer.image_token_id, layer.pad_id = 5, 0
    layer.token_map = torch.arange(16)
    layer.multipliers = torch.tensor([3, 7])
    layer.primes = torch.tensor([[17]])
    layer.offsets = torch.tensor([0])
    layer._table_loaded = layer.shared_table = True
    layer.rows_avail, layer.row_start = 17, 0
    layer.table = ((torch.arange(17 * 32).reshape(17, 32) % 7) - 3).to(torch.float8_e4m3fn).view(torch.uint8)
    layer.table_scale = torch.full((17, 1), 127, dtype=torch.uint8)
    layer._staging = lambda n: (
        torch.empty(n, 32, dtype=torch.uint8),
        torch.empty(n, 1, dtype=torch.uint8),
        Mock(),
    )
    layer.lookup = Mock(wraps=layer.lookup)
    layer.linear_wkv = Projection(32, 12, bias=False, dtype=torch.bfloat16)
    layer.q_weight = nn.Parameter(torch.ones(2, 4))
    layer.k_weight = nn.Parameter(torch.ones(2, 4))
    return layer


@pytest.mark.parametrize("reentrant", [True, False])
@pytest.mark.parametrize("thd", [True, False])
def test_interleaved_microbatches_reuse_only_their_own_rows(monkeypatch, reentrant, thd):
    torch.manual_seed(13)
    monkeypatch.setattr(engram, "ENGRAM_GATHER_THREADS", 1)
    monkeypatch.setattr(engram, "ENGRAM_GATE_CHUNK", 3)
    layers = [_layer(1), _layer(14)]
    params = SimpleNamespace(qkv_format="thd", cu_seqlens_q=torch.tensor([0, 3, 7])) if thd else None
    inputs = torch.randn(7, 1, 8, dtype=torch.bfloat16)
    ids = torch.arange(7).unsqueeze(0)
    parameters = [p for layer in layers for p in layer.parameters()]

    def run(use_cache):
        calls = []
        for layer in layers:
            layer.lookup.reset_mock()
            layer.zero_grad(set_to_none=True)

        def microbatch(tokens):
            x = inputs.clone().requires_grad_()
            kwargs = {"packed_seq_params": params}
            with engram.engram_checkpoint(kwargs):
                cache = kwargs["packed_seq_params"].v41_engram_checkpoint
                assert cache.params is params and not cache.rows
                y = x
                for layer in layers:

                    def forward(h, layer=layer):
                        calls.append(layer.layer_id)
                        return layer(h, tokens, params, checkpoint_cache=cache if use_cache else None)

                    y = checkpoint(forward, y, use_reentrant=reentrant)
            assert kwargs["packed_seq_params"] is params
            if use_cache:
                assert set(cache.rows) == {1, 14}
                assert all(not row.requires_grad for row in cache.rows.values())
            return x, y, cache

        first = microbatch(ids)
        second = microbatch(ids + 1)
        assert first[2] is not second[2]
        first[1].float().square().sum().backward()
        assert not first[2].rows
        assert bool(second[2].rows) == use_cache
        second[1].float().square().sum().backward()
        assert not second[2].rows
        assert calls == [1, 14, 1, 14, 14, 1, 14, 1]
        for layer in layers:
            assert layer.lookup.call_count == (2 if use_cache else 4)
        assert not torch.equal(first[1], second[1])
        return [first[1], second[1], first[0].grad, second[0].grad, *(p.grad for p in parameters)]

    reference = run(False)
    for actual, expected in zip(run(True), reference, strict=True):
        assert torch.equal(actual, expected)


def test_engram_cleanup_on_error_or_abandoned_backward(monkeypatch):
    monkeypatch.setattr(engram, "ENGRAM_GATHER_THREADS", 1)
    layer = _layer(1)
    x = torch.ones(4, 1, 8, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.arange(4).unsqueeze(0)
    kwargs = {"packed_seq_params": None}
    with pytest.raises(RuntimeError, match="injected"), engram.engram_checkpoint(kwargs):
        cache = kwargs["packed_seq_params"].v41_engram_checkpoint
        checkpoint(lambda h: layer(h, ids, checkpoint_cache=cache), x, use_reentrant=True)
        assert cache.rows
        raise RuntimeError("injected")
    assert not cache.rows and kwargs["packed_seq_params"] is None

    with engram.engram_checkpoint(kwargs):
        cache = kwargs["packed_seq_params"].v41_engram_checkpoint
        out = checkpoint(lambda h: layer(h, ids, checkpoint_cache=cache), x, use_reentrant=True)
    assert cache.rows
    quiesce_cpu_offload_pool()
    assert not cache.rows
    out.sum().backward()
    assert not cache.rows  # a second lookup on a cache miss must never re-populate it
    with torch.no_grad(), engram.engram_checkpoint(kwargs):
        assert kwargs["packed_seq_params"] is None


def test_megatron_closure_preserves_engram_and_image_routing_on_recompute(monkeypatch):
    """Run Megatron's real layer loop with torch checkpoint in place of the CUDA RNG wrapper."""
    from megatron.core import tensor_parallel

    from miles_plugins.models.deepseek_v4_1 import deepseek_v4_1 as model

    torch.manual_seed(123)
    monkeypatch.setenv("MILES_DSV41_VERIFY_CARRY_HEADER", "1")
    monkeypatch.setattr(engram, "ENGRAM_GATHER_THREADS", 1)
    monkeypatch.setattr(
        tensor_parallel, "checkpoint", lambda fn, distribute, *args: checkpoint(fn, *args, use_reentrant=True)
    )
    runtime = model.V41Runtime()
    config = SimpleNamespace(
        v41_runtime=runtime,
        v41_image_token_id=5,
        num_residual_streams=2,
        sequence_parallel=False,
        recompute_method="uniform",
        cuda_graph_impl="none",
        recompute_num_layers=1,
        fp8=False,
        fp4=False,
        distribute_saved_activations=False,
    )
    layer = model.V41TransformerLayer.__new__(model.V41TransformerLayer)
    nn.Module.__init__(layer)
    layer.config = config
    layer.v41_engram = _layer(1)
    layer.v41_is_last = layer.v41_carry = True
    layer.v41_base_cols = 8
    layer.v41_input_plan = model.V41IdsOnlyPlan
    layer.self_attention = SimpleNamespace(cp_size=1, cp_rank=0)
    ids = torch.arange(7).reshape(1, -1)
    x = torch.randn(7, 1, 8, dtype=torch.bfloat16, requires_grad=True)
    ref = x.detach().clone().requires_grad_()
    expected = layer.v41_engram(ref, ids)[..., :4]
    expected.float().square().sum().backward()
    ref_grads = [p.grad for p in layer.parameters()]
    layer.zero_grad(set_to_none=True)
    layer.v41_engram.lookup.reset_mock()
    routed = []

    def transformer(self, hidden_states, **kwargs):
        assert kwargs["packed_seq_params"] is None
        routed.append(kwargs["input_ids"])
        return hidden_states, None

    monkeypatch.setattr(model.HyperConnectionTransformerLayer, "forward", transformer)
    block = SimpleNamespace(config=config, num_layers_per_pipeline_rank=1, _get_layer=lambda i: layer)
    runtime.input_ids = ids
    kwargs = dict(
        hidden_states=model.v41_pack_carry(x, runtime, model.V41IdsOnlyPlan),
        attention_mask=None,
        context=None,
        context_mask=None,
        rotary_pos_emb=None,
        attention_bias=None,
        packed_seq_params=None,
        use_inner_quantization_context=False,
    )
    with engram.engram_checkpoint(kwargs):
        cache = kwargs["packed_seq_params"].v41_engram_checkpoint
        out = model.TransformerBlock._checkpointed_forward(block, **kwargs)
    assert set(cache.rows) == {1}
    runtime.reset()
    out.float().square().sum().backward()
    assert not cache.rows and layer.v41_engram.lookup.call_count == 1
    assert len(routed) == 2 and all(torch.equal(t, ids) for t in routed)
    assert torch.equal(out, expected) and torch.equal(x.grad, ref.grad)
    for param, grad in zip(layer.parameters(), ref_grads, strict=True):
        assert torch.equal(param.grad, grad)
