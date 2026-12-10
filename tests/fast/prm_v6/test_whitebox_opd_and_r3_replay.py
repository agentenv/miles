# tests/fast/prm_v6/test_whitebox_opd_and_r3_replay.py
"""Tests for Task 4: Pointer-Swap Teacher, Freeze-Mem OPD, Chunked KL, and OPD Routing Replay."""

import copy
import pytest
import torch
import torch.nn as nn

from miles.backends.megatron_utils.prm_whitebox_opd import (
    PointerSwapWhiteBoxTeacher,
    apply_freeze_mem_dense_opd,
    ChunkedVocabParallelKL,
    validate_and_prepare_opd_replay,
    compute_replayed_gate_weights,
    DEFAULT_MOUNTED_LAYERS,
)
from miles_plugins.optim.host_sparse_adamw import HostSparseAdamW


class MockCausalMeanCenterer(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.register_buffer("running_mean", torch.zeros(dim))
        self.ema_frozen = False

    def freeze_ema(self):
        self.ema_frozen = True


class MockPRMReader(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.q_ln = nn.LayerNorm(dim)
        self.k1 = nn.Linear(dim, dim)
        self.k2 = nn.Linear(dim, dim)
        self.gamma = nn.Parameter(torch.ones(1))
        self.centerer = MockCausalMeanCenterer(dim)


class MockTransformerLayer(nn.Module):
    def __init__(self, layer_idx: int, dim: int = 32):
        super().__init__()
        self.layer_idx = layer_idx
        if layer_idx in DEFAULT_MOUNTED_LAYERS:
            self.pre_attn = nn.Linear(dim, dim)
            self.prm_reader = MockPRMReader(dim)
        self.attn = nn.Linear(dim, dim)
        self.mlp = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, prm_enabled: bool = True) -> torch.Tensor:
        if self.layer_idx in DEFAULT_MOUNTED_LAYERS:
            x = self.pre_attn(x)
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x


class MockK3Model(nn.Module):
    def __init__(self, dim: int = 32, num_layers: int = 93):
        super().__init__()
        self.layers = nn.ModuleList([MockTransformerLayer(i, dim=dim) for i in range(num_layers)])
        self.prm_enabled = True
        self.moe_r3_replay_enabled = True

    def set_prm_enabled(self, enabled: bool):
        self.prm_enabled = enabled

    def set_moe_r3_replay_enabled(self, enabled: bool):
        self.moe_r3_replay_enabled = enabled

    def forward(self, x: torch.Tensor, start_layer: int = 27, end_layer: int = 92) -> torch.Tensor:
        for idx in range(start_layer, end_layer + 1):
            x = self.layers[idx](x, prm_enabled=self.prm_enabled)
        return x


def test_pointer_swap_teacher_exact_match():
    torch.manual_seed(42)
    dim = 32
    model = MockK3Model(dim=dim)

    # Clone an independent reference base model before any CPT modifications
    base_ref_model = copy.deepcopy(model)

    # Initialize pointer-swap teacher (snapshots the 16 mounted pre_attn layers)
    teacher = PointerSwapWhiteBoxTeacher(model, mounted_layers=DEFAULT_MOUNTED_LAYERS)

    # Simulate CPT parameter updates on student pre_attn weights
    with torch.no_grad():
        for l_idx in DEFAULT_MOUNTED_LAYERS:
            model.layers[l_idx].pre_attn.weight.add_(3.1415)

    test_input = torch.randn(4, 16, dim)

    # Under teacher context, pre_attn parameter pointers are swapped to original snapshot
    with teacher.teacher_context():
        assert model.prm_enabled is False
        assert model.moe_r3_replay_enabled is False
        teacher_out = model(test_input, start_layer=27, end_layer=92)
        base_ref_out = base_ref_model(test_input, start_layer=27, end_layer=92)

        # Mathematical guarantee: max |Delta_logit| == 0.0 vs standalone base model
        max_delta = (teacher_out - base_ref_out).abs().max().item()
        assert max_delta == 0.0, f"Teacher output drifted from base model: max delta {max_delta}"

    # Outside teacher context, student weights and flags are fully restored
    assert model.prm_enabled is True
    assert model.moe_r3_replay_enabled is True
    student_out = model(test_input, start_layer=27, end_layer=92)
    # Student output must reflect CPT modified pre_attn weights
    assert not torch.equal(student_out, teacher_out)


def test_freeze_mem_dense_opd():
    dim = 32
    model = MockK3Model(dim=dim)

    sparse_param = nn.Parameter(torch.randn(10, dim))
    opt = HostSparseAdamW([sparse_param], lr=1e-3)
    opt.step(active_slot_ids=[0, 1], active_grads=torch.randn(2, dim))
    assert (opt.state[sparse_param]["exp_avg"] != 0).any()

    # Wave 1 OPD: pre_attn is trainable, dense readers and EMA are frozen
    apply_freeze_mem_dense_opd(model, sparse_optimizer=opt, reset_optimizer_moments=True, is_wave1=True)

    for l_idx in DEFAULT_MOUNTED_LAYERS:
        layer = model.layers[l_idx]
        assert layer.pre_attn.weight.requires_grad is True
        assert layer.prm_reader.q_proj.weight.requires_grad is False
        assert layer.prm_reader.q_ln.weight.requires_grad is False
        assert layer.prm_reader.k1.weight.requires_grad is False
        assert layer.prm_reader.k2.weight.requires_grad is False
        assert layer.prm_reader.gamma.requires_grad is False
        assert layer.prm_reader.centerer.ema_frozen is True

    # Sparse optimizer moments must be reset to zero on OPD entry
    assert (opt.state[sparse_param]["exp_avg"] == 0).all()
    assert (opt.state[sparse_param]["exp_avg_sq"] == 0).all()
    assert (opt.state[sparse_param]["step_s"] == 0).all()

    # Wave 2-4 OPD: pre_attn is frozen as well
    apply_freeze_mem_dense_opd(model, is_wave1=False)
    for l_idx in DEFAULT_MOUNTED_LAYERS:
        assert model.layers[l_idx].pre_attn.weight.requires_grad is False


def test_chunked_vocab_parallel_kl_divergences():
    torch.manual_seed(2026)
    S = 1024
    H = 64
    V = 512
    T = 0.8
    chunk_size = 512

    lm_head = nn.Linear(H, V, bias=False)

    for mode in ["reverse_kl", "forward_kl", "jsd"]:
        h_s_ref = torch.randn(S, H, requires_grad=True)
        h_s_chunked = h_s_ref.clone().detach().requires_grad_(True)
        h_t = torch.randn(S, H)

        # 1. Single-device full-vocab reference formula
        scaled_s = lm_head(h_s_ref) / T
        scaled_t = lm_head(h_t) / T
        log_q = torch.log_softmax(scaled_s, dim=-1)
        q = torch.exp(log_q)
        log_p = torch.log_softmax(scaled_t, dim=-1)
        p = torch.exp(log_p)

        if mode == "reverse_kl":
            div = (q * (log_q - log_p)).sum(dim=-1)
        elif mode == "forward_kl":
            div = (p * (log_p - log_q)).sum(dim=-1)
        elif mode == "jsd":
            m = 0.5 * (p + q)
            div = 0.5 * (p * (log_p - torch.log(m)) + q * (log_q - torch.log(m))).sum(dim=-1)

        loss_ref = (T ** 2) * div.mean()
        grad_ref = torch.autograd.grad(loss_ref, h_s_ref)[0]

        # 2. ChunkedVocabParallelKL (512-token chunks)
        kl_module = ChunkedVocabParallelKL(
            lm_head=lm_head, chunk_size=chunk_size, mode=mode, temperature=T
        )
        loss_chunked, metrics = kl_module(
            student_hidden=h_s_chunked,
            teacher_hidden=h_t,
        )

        loss_diff = abs(loss_chunked.item() - loss_ref.item())
        grad_diff = (h_s_chunked.grad - grad_ref).abs().max().item()

        assert loss_diff <= 1e-5, f"Mode {mode} loss diff {loss_diff} exceeds 1e-5"
        assert grad_diff <= 1e-5, f"Mode {mode} grad diff {grad_diff} exceeds 1e-5"
        assert "global_reverse_kl_p95" in metrics
        assert "global_forward_kl_p95" in metrics


def test_chunked_vocab_parallel_kl_large_vocab_163840():
    torch.manual_seed(777)
    S = 16
    H = 32
    V = 163840  # Full K3.1 vocab size
    T = 1.0

    lm_head = nn.Linear(H, V, bias=False)
    h_s = torch.randn(S, H, requires_grad=True)
    h_t = torch.randn(S, H)

    kl_module = ChunkedVocabParallelKL(lm_head=lm_head, chunk_size=8, mode="reverse_kl", temperature=T)
    loss, metrics = kl_module(
        student_hidden=h_s,
        teacher_hidden=h_t,
        sample_modes=["math"] * 8 + ["code"] * 8,
        active_bank_ids=[12, 45],
    )

    assert loss.item() > 0.0
    assert h_s.grad is not None
    assert h_s.grad.shape == h_s.shape
    assert "sample_mode_metrics" in metrics
    assert "bank_metrics" in metrics


def test_chunked_vocab_parallel_kl_across_tp8_shards():
    """Verify 8-way TP vocab-sharded ChunkedVocabParallelKL matches single-device FP32 reference."""
    torch.manual_seed(909)
    S, H, V, TP = 384, 32, 1024, 8
    T = 0.75
    full_head = nn.Linear(H, V, bias=False)
    tp_heads = []
    shard_v = V // TP
    for r in range(TP):
        sub = nn.Linear(H, shard_v, bias=False)
        with torch.no_grad():
            sub.weight.copy_(full_head.weight[r * shard_v : (r + 1) * shard_v])
        tp_heads.append(sub)

    token_banks = torch.zeros((S, 4), dtype=torch.long)
    token_banks[: S // 2] = torch.tensor([1, 2, 3, 4])
    token_banks[S // 2 :] = torch.tensor([5, 6, 7, 8])

    for mode in ("reverse_kl", "forward_kl", "jsd"):
        h_s_ref = torch.randn(S, H, requires_grad=True)
        h_s_tp = h_s_ref.detach().clone().requires_grad_(True)
        h_t = torch.randn(S, H)

        scaled_s = full_head(h_s_ref).float() / T
        scaled_t = full_head(h_t).float() / T
        lq = torch.log_softmax(scaled_s, dim=-1)
        lp = torch.log_softmax(scaled_t, dim=-1)
        q, p = torch.exp(lq), torch.exp(lp)
        if mode == "reverse_kl":
            div = (q * (lq - lp)).sum(dim=-1)
        elif mode == "forward_kl":
            div = (p * (lp - lq)).sum(dim=-1)
        else:
            m = 0.5 * (p + q)
            lm = torch.log(m)
            div = 0.5 * (p * (lp - lm) + q * (lq - lm)).sum(dim=-1)
        loss_ref = (T ** 2) * div.mean()
        grad_ref = torch.autograd.grad(loss_ref, h_s_ref)[0]

        kl_tp = ChunkedVocabParallelKL(tp_lm_heads=tp_heads, chunk_size=128, mode=mode, temperature=T)
        loss_tp, metrics = kl_tp(student_hidden=h_s_tp, teacher_hidden=h_t, active_bank_ids=token_banks)

        assert abs(loss_tp.item() - loss_ref.item()) <= 1e-5
        assert (h_s_tp.grad - grad_ref).abs().max().item() <= 1e-5
        assert "bank_1_reverse_kl_p95" in metrics["bank_metrics"]
        assert "bank_5_reverse_kl_p95" in metrics["bank_metrics"]


def test_validate_and_prepare_opd_replay():
    current_wave_banks = set(range(64))  # Trainable banks 0..63

    # Valid sample with prm_stage1_bank_ids
    sample1 = {"prm_stage1_bank_ids": torch.tensor([0, 15, 63])}
    res1 = validate_and_prepare_opd_replay(sample1, current_wave_banks)
    assert res1 is sample1

    # Valid sample with prm_routing
    sample2 = {"prm_routing": {"stage1_banks": [5, 10, 20]}}
    res2 = validate_and_prepare_opd_replay(sample2, current_wave_banks)
    assert res2 is sample2

    # Missing routing metadata raises ValueError
    with pytest.raises(ValueError, match="Missing required PRM routing metadata"):
        validate_and_prepare_opd_replay({"text": "hello"}, current_wave_banks)

    # Illegal out-of-wave active bank ID raises ValueError
    sample_bad = {"prm_stage1_bank_ids": [0, 64]}  # 64 is outside 0..63
    with pytest.raises(ValueError, match="outside current wave trainable banks"):
        validate_and_prepare_opd_replay(sample_bad, current_wave_banks)


def test_dual_level_opd_replay_differentiable_gate():
    num_tokens = 8
    num_experts = 16
    top_k = 4

    gate_logits = torch.randn(num_tokens, num_experts, requires_grad=True)
    # Sampled discrete expert indices from SGLang rollout
    sampled_indices = torch.randint(0, num_experts, (num_tokens, top_k))

    replayed_weights = compute_replayed_gate_weights(gate_logits, sampled_indices)

    assert replayed_weights.shape == (num_tokens, top_k)
    # Weights must sum to 1.0 per token
    assert torch.allclose(replayed_weights.sum(dim=-1), torch.ones(num_tokens), atol=1e-5)

    # Backpropagation into gate_logits must be non-zero and smooth
    replayed_weights.sum().backward()
    assert gate_logits.grad is not None
    assert (gate_logits.grad.abs().sum() > 0).item()
