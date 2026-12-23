# tests/fast/prm_v6/test_whitebox_opd_and_r3_replay.py
"""Tests for Task 4: Pointer-Swap Teacher, Freeze-Mem OPD, Chunked KL, and OPD Routing Replay."""

import copy
import json

import pytest
import torch
import torch.nn as nn

from miles.backends.megatron_utils import prm_whitebox_opd
from miles.backends.megatron_utils.prm_whitebox_opd import (
    DEFAULT_MOUNTED_LAYERS,
    ChunkedVocabParallelKL,
    DualLevelOPDReplayContext,
    OPDReplayJSONLDataset,
    OPDReplayOverlongResponse,
    OPDReplayRecordError,
    PointerSwapWhiteBoxTeacher,
    apply_freeze_mem_dense_opd,
    compute_replayed_gate_weights,
    left_truncate_opd_sample,
    parse_opd_replay_record,
    validate_and_prepare_opd_replay,
)
from miles.utils.replay_base import routing_replay_manager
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

        loss_ref = (T**2) * div.mean()
        grad_ref = torch.autograd.grad(loss_ref, h_s_ref)[0]

        # 2. ChunkedVocabParallelKL (512-token chunks)
        kl_module = ChunkedVocabParallelKL(lm_head=lm_head, chunk_size=chunk_size, mode=mode, temperature=T)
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
        loss_ref = (T**2) * div.mean()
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


# ----------------------------------------------------------------------------------------------------
# OPD replay longer than max_seq_len: keep the whole on-policy response, or skip the record
# ----------------------------------------------------------------------------------------------------

TOP_M = 4


def _opd_record(sample_id, prompt_len, response_len, expert_rows="short", turn_spans=None, prefix=2):
    """A replay record whose per-token fields encode the token position, so a shift is visible."""
    total = prompt_len + response_len
    tokens = list(range(1000, 1000 + total))
    experts = None
    if expert_rows is not None:
        rows = total - 1 if expert_rows == "short" else total
        experts = [[[pos, pos + 1]] for pos in range(rows)]  # [R, 1 MoE layer, top-2]
    return {
        "sample_id": sample_id,
        "prompt_token_ids": tokens[:prompt_len],
        "output_token_ids": tokens[prompt_len:],
        "token_ids": tokens,
        "prm_stage1_bank_ids": [[0] * TOP_M] * prefix + [[pos % 7] * TOP_M for pos in range(prefix, total)],
        "prm_active_mask": [False] * prefix + [True] * (total - prefix),
        "turn_spans": [[prefix, total]] if turn_spans is None else turn_spans,
        "routed_experts": experts,
        "primary_bank_id": 3,
        "mode": "thinking",
    }


def test_opd_replay_within_max_seq_len_is_untouched():
    record = _opd_record("fits", prompt_len=8, response_len=4)
    for max_seq_len in (None, 12, 64):
        sample = parse_opd_replay_record(record, max_seq_len=max_seq_len)
        assert sample.token_ids.tolist() == record["token_ids"]
        assert sample.prompt_len == sample.response_start == 8 and sample.left_truncated == 0
        assert sample.turn_spans == [(2, 12)] and sample.routed_experts.shape == (11, 1, 2)
        assert sample.response_mask().tolist() == [False] * 8 + [True] * 4
    assert left_truncate_opd_sample(sample, 12) is sample


@pytest.mark.parametrize("expert_rows", ["short", "full", None])
def test_opd_replay_left_truncates_the_prompt_and_keeps_the_whole_response(expert_rows):
    record = _opd_record(
        "long-prompt", prompt_len=30, response_len=10, expert_rows=expert_rows, turn_spans=[[0, 10], [20, 30], [2, 40]]
    )
    sample = parse_opd_replay_record(record, max_seq_len=16)
    shift = 24  # 40 tokens -> the last 16: 6 prompt tokens and the 10 generated ones
    assert sample.left_truncated == shift and sample.prompt_len == sample.response_start == 6
    assert sample.token_ids.tolist() == record["token_ids"][shift:]
    assert sample.token_ids[sample.prompt_len :].tolist() == record["output_token_ids"]  # nothing generated is lost
    assert sample.response_mask().sum().item() == 10
    # every per-token field moved by the same shift
    assert sample.prm_stage1_bank_ids.tolist() == record["prm_stage1_bank_ids"][shift:]
    assert sample.prm_active_mask.tolist() == record["prm_active_mask"][shift:] == [True] * 16
    assert sample.turn_spans == [(0, 6), (0, 16)]  # [0, 10) is gone, the others are clipped and shifted
    if expert_rows is None:
        assert sample.routed_experts is None
    else:
        assert sample.routed_experts.shape[0] == (15 if expert_rows == "short" else 16)
        assert sample.routed_experts[:, 0, 0].tolist() == list(range(shift, shift + sample.routed_experts.shape[0]))

    exact = parse_opd_replay_record(_opd_record("exact", prompt_len=30, response_len=16), max_seq_len=16)
    assert exact.prompt_len == 0 and exact.left_truncated == 30  # the response alone fills the window
    assert exact.token_ids.tolist() == list(range(1030, 1046))


def test_opd_replay_overlong_or_missing_response_is_never_cut_to_prompt_only():
    overlong = _opd_record("overlong-response", prompt_len=5, response_len=20)
    with pytest.raises(OPDReplayOverlongResponse, match="cannot be kept whole"):
        parse_opd_replay_record(overlong, max_seq_len=16)
    no_response = _opd_record("prompt-only", prompt_len=20, response_len=0)
    with pytest.raises(OPDReplayOverlongResponse):
        parse_opd_replay_record(no_response, max_seq_len=16)
    assert issubclass(OPDReplayOverlongResponse, OPDReplayRecordError)
    # within max_seq_len neither is a truncation case
    assert parse_opd_replay_record(overlong, max_seq_len=25).left_truncated == 0
    assert parse_opd_replay_record(no_response, max_seq_len=20).prompt_len == 20


def _write_replay(path, records):
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return str(path)


def test_opd_replay_dataset_counts_left_truncated_and_skipped(tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(prm_whitebox_opd.logger, "warning", lambda msg, *args: warnings.append(msg % args))
    replay = _write_replay(
        tmp_path / "replay.jsonl",
        [
            _opd_record("fits", prompt_len=8, response_len=4),
            _opd_record("long-prompt", prompt_len=30, response_len=10),
            _opd_record("overlong-response", prompt_len=5, response_len=20),
            _opd_record("prompt-only", prompt_len=20, response_len=0),
        ],
    )
    dataset = OPDReplayJSONLDataset(replay, max_seq_len=16)
    samples = list(dataset)
    assert [s.sample_id for s in samples] == ["fits", "long-prompt"]
    assert [int(s.token_ids.numel()) for s in samples] == [12, 16] and samples[1].prompt_len == 6
    assert (dataset.opd_left_truncated, dataset.opd_truncated_skipped) == (1, 2)
    assert dataset.stats() == {
        "samples_yielded": 2,
        "consumed_tokens": 28,
        "opd_truncated_skipped": 2,
        "opd_left_truncated": 1,
    }
    assert len(warnings) == 3
    assert sum("opd_truncated_skipped" in w for w in warnings) == 2 and "opd_left_truncated=1" in warnings[0]
    assert all("max_seq_len=16" in w for w in warnings)

    # without a limit nothing is cut or skipped
    unlimited = OPDReplayJSONLDataset(replay)
    assert len(list(unlimited)) == 4 and unlimited.stats()["opd_truncated_skipped"] == 0

    # the counters travel with the cursor; a cursor saved before they existed loads them as 0
    state = json.loads(json.dumps(dataset.state_dict()))
    assert state["opd_truncated_skipped"] == 2 and state["opd_left_truncated"] == 1
    resumed = OPDReplayJSONLDataset(replay, max_seq_len=16)
    resumed.load_state_dict(state)
    assert resumed.stats() == dataset.stats()
    legacy = {key: value for key, value in state.items() if not key.startswith("opd_")}
    resumed.load_state_dict(legacy)
    assert (resumed.opd_left_truncated, resumed.opd_truncated_skipped) == (0, 0)

    # a looping stream keeps counting over its epochs and never yields a skipped record
    looping = OPDReplayJSONLDataset(replay, max_seq_len=16, loop=True)
    iterator = iter(looping)
    assert [next(iterator).sample_id for _ in range(5)] == ["fits", "long-prompt", "fits", "long-prompt", "fits"]
    assert (looping.opd_left_truncated, looping.opd_truncated_skipped, looping.epoch) == (2, 4, 2)


def test_opd_replay_dataset_with_only_skipped_records_fails_loudly(tmp_path):
    replay = _write_replay(
        tmp_path / "replay.jsonl", [_opd_record(f"overlong-{i}", prompt_len=4, response_len=40) for i in range(3)]
    )
    assert list(OPDReplayJSONLDataset(replay, max_seq_len=16)) == []
    looping = OPDReplayJSONLDataset(replay, max_seq_len=16, loop=True)
    with pytest.raises(OPDReplayRecordError, match="no usable record.*opd_truncated_skipped=3"):
        next(iter(looping))


# ----------------------------------------------------------------------------------------------------
# Fail-closed MoE R3 replay hooks (never silently skip when R3 replay is requested or active)
# ----------------------------------------------------------------------------------------------------


class _ModelWithoutR3Hooks(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.layers = nn.ModuleList([MockTransformerLayer(27, dim=dim)])
        self.prm_enabled = True

    def set_prm_enabled(self, enabled: bool) -> None:
        self.prm_enabled = enabled


class _ModelWithAttrOnlyR3Toggle(_ModelWithoutR3Hooks):
    def __init__(self, dim: int = 16):
        super().__init__(dim=dim)
        self.moe_r3_replay_enabled = True


class _ModelWithR3ReplayHooks(_ModelWithoutR3Hooks):
    def __init__(self, dim: int = 16):
        super().__init__(dim=dim)
        self.prm_replay_calls: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
        self.moe_r3_replay_calls: list[torch.Tensor | None] = []
        self.moe_r3_replay_enabled = True

    def set_prm_replay(self, bank_ids: torch.Tensor | None, active_mask: torch.Tensor | None) -> None:
        self.prm_replay_calls.append((bank_ids, active_mask))

    def set_moe_r3_replay(self, routed_experts: torch.Tensor | None) -> None:
        self.moe_r3_replay_calls.append(routed_experts)

    def set_moe_r3_replay_enabled(self, enabled: bool) -> None:
        self.moe_r3_replay_enabled = enabled


def test_dual_level_opd_replay_context_fails_closed_without_r3_hook():
    model = _ModelWithoutR3Hooks()
    banks = torch.tensor([[0, 1], [2, 3]])
    mask = torch.tensor([True, True])
    routed_experts = torch.tensor([[[1, 2]], [[3, 4]]])

    ctx = DualLevelOPDReplayContext(model, banks, mask, moe_routed_experts=routed_experts)
    assert ctx.require_moe_r3_replay is True
    with pytest.raises(NotImplementedError, match="set_moe_r3_replay"):
        ctx.enter_student_replay()
    with pytest.raises(NotImplementedError, match="set_moe_r3_replay"):
        ctx.enter_teacher_autonomous()
    with pytest.raises(RuntimeError, match="set_moe_r3_replay"):
        with ctx.student_replay_context():
            pass

    # Explicit require_moe_r3_replay=True also fails closed even when routed_experts is None.
    explicit_ctx = DualLevelOPDReplayContext(model, banks, mask, moe_routed_experts=None, require_moe_r3_replay=True)
    with pytest.raises(NotImplementedError, match="set_moe_r3_replay"):
        explicit_ctx.enter_student_replay()

    # Dense model with no R3 experts requested does not fail.
    dense_ctx = DualLevelOPDReplayContext(model, banks, mask, moe_routed_experts=None)
    assert dense_ctx.require_moe_r3_replay is False
    dense_ctx.enter_teacher_autonomous()
    with dense_ctx.student_replay_context():
        pass


def test_dual_level_opd_replay_context_wires_and_restores_r3_hooks():
    model = _ModelWithR3ReplayHooks()
    banks = torch.tensor([[0, 1], [2, 3]])
    mask = torch.tensor([True, False])
    routed_experts = torch.tensor([[[1, 2]], [[3, 4]]])

    ctx = DualLevelOPDReplayContext(model, banks, mask, moe_routed_experts=routed_experts)
    with pytest.raises(ValueError, match="boom"):
        with ctx.student_replay_context():
            assert len(model.moe_r3_replay_calls) == 1
            assert torch.equal(model.moe_r3_replay_calls[0], routed_experts)
            assert model.prm_replay_calls[0][0] is banks and model.prm_replay_calls[0][1] is mask
            raise ValueError("boom")

    # Context exit always restores autonomous routing even after an exception.
    assert model.moe_r3_replay_calls[-1] is None
    assert model.prm_replay_calls[-1] == (None, None)


def test_pointer_swap_teacher_fails_closed_when_r3_toggle_required_or_active(monkeypatch):
    model = _ModelWithoutR3Hooks()
    original_weight = model.layers[0].pre_attn.weight.detach().clone()

    # 1. Explicit require_moe_r3_replay=True fails closed immediately in __init__.
    with pytest.raises(NotImplementedError, match="set_moe_r3_replay_enabled"):
        PointerSwapWhiteBoxTeacher(model, mounted_layers=[27], require_moe_r3_replay=True)

    # 2. Per-call require_moe_r3_replay=True fails closed before mutating pre_attn pointers.
    teacher = PointerSwapWhiteBoxTeacher(model, mounted_layers=[27])
    with torch.no_grad():
        model.layers[0].pre_attn.weight.add_(5.0)
    student_weight = model.layers[0].pre_attn.weight.detach().clone()
    with pytest.raises(NotImplementedError, match="set_moe_r3_replay_enabled"):
        with teacher.teacher_context(require_moe_r3_replay=True):
            pass
    assert torch.equal(model.layers[0].pre_attn.weight, student_weight)
    assert not torch.equal(student_weight, original_weight)
    assert model.prm_enabled is True

    # 3. Active global routing_replay_manager also triggers fail-closed.
    monkeypatch.setattr(routing_replay_manager, "enabled", True)
    with pytest.raises(NotImplementedError, match="set_moe_r3_replay_enabled"):
        PointerSwapWhiteBoxTeacher(model, mounted_layers=[27])
    with pytest.raises(NotImplementedError, match="set_moe_r3_replay_enabled"):
        teacher.swap_to_teacher()
    monkeypatch.setattr(routing_replay_manager, "enabled", False)

    # 4. Attribute-only moe_r3_replay_enabled model toggles cleanly without a setter method.
    attr_model = _ModelWithAttrOnlyR3Toggle()
    attr_teacher = PointerSwapWhiteBoxTeacher(attr_model, mounted_layers=[27], require_moe_r3_replay=True)
    with attr_teacher.teacher_context():
        assert attr_model.moe_r3_replay_enabled is False
    assert attr_model.moe_r3_replay_enabled is True
