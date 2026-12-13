# tests/fast/prm_v6/test_prm_cpt_trainer_prod_wiring.py
"""Production wiring of the PRM-V6 CPT / OPD trainer, on CPU.

The model is a stack of real ``KimiK3TransformerLayer`` (attention and MLP are small CPU stand-ins; the layer's
attention-residual bank, PRM mount, context wiring and early-layer cutoff are real) behind the same
``PRMTokenModelAdapter`` the Megatron Kimi-K3.1 uses. Data comes from the real ``JSONLCPTStreamDataset`` and from
OPD replay JSONL in the rollout runner's 10-field contract. The real GPTModel itself needs CUDA and is not built
here.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

pytest.importorskip("megatron.core")
layers = pytest.importorskip("miles_plugins.models.kimi_k3.layers")
kimi_model = pytest.importorskip("miles_plugins.models.kimi_k3.model")

from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402
from megatron.core.transformer.transformer_layer import TransformerLayerSubmodules  # noqa: E402

from miles.backends.megatron_utils import prm_cpt_trainer  # noqa: E402
from miles.backends.megatron_utils.prm_cpt_trainer import (  # noqa: E402
    PRMCPTConfig,
    PRMCPTTrainer,
    PRMTokenModelAdapter,
    build_arg_parser,
    compute_pre_attn_sha256,
    masked_lm_cross_entropy,
    microbatch_from_packed_sample,
)
from miles.backends.megatron_utils.prm_whitebox_opd import (  # noqa: E402
    OPD_REPLAY_FIELDS,
    OPDReplayJSONLDataset,
    OPDReplayRecordError,
    PerBankKLAccumulator,
)
from miles.data.jsonl_cpt_stream import JSONLCPTStreamDataset  # noqa: E402
from miles_plugins.models.kimi_k3.prm_v6 import (  # noqa: E402
    Hyb13Router,
    PeerSwiGLUMemoryTable,
    PKMLookaheadReader,
    PRMMicrobatchContext,
    compute_param_sha256,
    dequantize_int4_sym_g32,
)
from miles_plugins.models.kimi_k3.prm_v6.peer_swiglu import CausalMeanCenterer  # noqa: E402
from miles_plugins.models.kimi_k3.prm_v6.quant_int4_g32 import compute_sqnr  # noqa: E402
from miles_plugins.models.kimi_k3.prm_v6.runtime_context import prm_bypass_disabled  # noqa: E402
from miles_plugins.optim.nvme_dual_slot_ckpt import (  # noqa: E402
    LATEST_FILE,
    META_FILE,
    TRAINER_STATE_FILE,
    intact_steps,
)

HIDDEN, NUM_LAYERS, VOCAB = 32, 8, 48
MOUNT_LAYERS = (4, 6)
ROUTER_LAYER, CUTOFF_LAYER = 2, 4
TOTAL_BANKS, TOP_M, PKM_HEADS, PKM_GRID = 8, 2, 2, 6
WAVE_BANKS = [0, 1, 2, 3]
SEQ_LEN = 64
EOS, PAD = 1, 0
SPAWN_TIMEOUT_S = 240
YETO_WORKTREE = Path(__file__).resolve().parents[4] / "prm-v6-24n-yeto"


# ---- model: real KimiK3TransformerLayer stack --------------------------------------------------------------------


class _CausalMixAttention(nn.Module):
    """Causal running-mean attention over ``[S, B, H]``."""

    def __init__(self, config, layer_number, pg_collection=None, name=None, **kwargs) -> None:
        super().__init__()
        del layer_number, pg_collection, name, kwargs
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, hidden_states, **kwargs):
        del kwargs
        steps = torch.arange(1, hidden_states.shape[0] + 1, dtype=hidden_states.dtype).view(-1, 1, 1)
        return self.proj(hidden_states.cumsum(dim=0) / steps), None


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


def _prm_config() -> TransformerConfig:
    config = TransformerConfig(
        num_layers=NUM_LAYERS,
        hidden_size=HIDDEN,
        num_attention_heads=4,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        params_dtype=torch.float32,
    )
    config.kimi_attn_res_block_size = 12
    spec_args = SimpleNamespace(
        context_parallel_size=1,
        allgather_cp=False,
        partial_experts_selection=None,
        backend=SimpleNamespace(load=None),
        enable_prm_v6=True,
        prm_mount_layers=",".join(str(layer) for layer in MOUNT_LAYERS),
        prm_total_banks=TOTAL_BANKS,
        prm_top_m=TOP_M,
        prm_pkm_heads=PKM_HEADS,
        prm_pkm_grid_size=PKM_GRID,
    )
    # the PRM-V6 part of get_kimi_k3_spec; the rest of it needs a checkpoint and Transformer Engine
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
    # one sparse table for all mounted layers
    config.prm_shared_memory_table = PeerSwiGLUMemoryTable(
        total_banks=TOTAL_BANKS, slots_per_bank=PKM_GRID * PKM_GRID, hidden_size=HIDDEN
    )
    return config


class _K3Stack(nn.Module):
    """What Megatron's ``TransformerBlock`` does with K3 layers: thread (hidden_states, context) through them,
    passing no PRM argument. ``[S, B]`` token ids in, ``[S, B, V]`` logits out."""

    def __init__(self) -> None:
        super().__init__()
        self.config = _prm_config()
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
                    pg_collection=SimpleNamespace(tp=None, pp=None, cp=None),
                )
                for layer_number in range(1, NUM_LAYERS + 1)
            ]
        )
        self.output_layer = nn.Linear(HIDDEN, VOCAB, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states, context = self.embedding(input_ids), None
        for layer in self.layers:
            hidden_states, context = layer(hidden_states, context=context)
        return self.output_layer(hidden_states)


def _router() -> Hyb13Router:
    router = Hyb13Router(hidden_size=HIDDEN, total_banks=TOTAL_BANKS, top_m=TOP_M, turn_window=64)
    generator = torch.Generator().manual_seed(7)
    router.centroids.copy_(
        torch.nn.functional.normalize(torch.randn(TOTAL_BANKS, HIDDEN, generator=generator), dim=-1)
    )
    return router


def _build(seed: int = 0) -> tuple[_K3Stack, PRMTokenModelAdapter]:
    torch.manual_seed(seed)
    model = _K3Stack()
    return model, PRMTokenModelAdapter(model, stage1_router=_router())


# ---- data --------------------------------------------------------------------------------------------------------


def _encode(text: str) -> list[int]:
    return [2 + (ord(char) % (VOCAB - 2)) for char in text]


def _write_corpus(path: Path, num_docs: int = 160) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        for doc in range(num_docs):
            record = {
                "messages": [
                    {"role": "system", "content": "abc"},
                    {"role": "user", "content": f"{doc:03d} " + "ab" * 6},
                    {"role": "assistant", "content": "cd" * 8},
                    {"role": "user", "content": "ef" * 4},
                    {"role": "assistant", "content": "gh" * 6},
                ]
            }
            handle.write(json.dumps(record) + "\n")
    return str(path)


def _dataset(corpus: str, dp_rank: int = 0, dp_world_size: int = 1) -> JSONLCPTStreamDataset:
    return JSONLCPTStreamDataset(
        corpus,
        tokenizer=_encode,
        seq_len=SEQ_LEN,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        eos_token_id=EOS,
        pad_token_id=PAD,
        vocab_size=VOCAB,
    )


def _write_opd_replay(path: Path, num_records: int = 6, seq_len: int = 40, prefix: int = 6) -> str:
    """Replay records in the rollout runner's 10-field contract; ``routed_experts`` in all three encodings."""
    generator = torch.Generator().manual_seed(11)
    with open(path, "w", encoding="utf-8") as handle:
        for idx in range(num_records):
            tokens = torch.randint(2, VOCAB, (seq_len,), generator=generator).tolist()
            banks = sorted(torch.randperm(len(WAVE_BANKS), generator=generator)[:TOP_M].tolist())
            prompt_len = seq_len // 2
            experts = np.zeros((seq_len - 1, 3, 2), dtype=np.int32)
            routed = [
                experts.tolist(),
                {
                    "encoding": "b64_le_int32",
                    "shape": list(experts.shape),
                    "data": base64.b64encode(experts.astype("<i4").tobytes()).decode("ascii"),
                },
                None,
            ][idx % 3]
            record = {
                "sample_id": f"p{idx}#0",
                "prompt_token_ids": tokens[:prompt_len],
                "output_token_ids": tokens[prompt_len:],
                "token_ids": tokens,
                "prm_stage1_bank_ids": [[0] * TOP_M] * prefix + [banks] * (seq_len - prefix),
                "prm_active_mask": [False] * prefix + [True] * (seq_len - prefix),
                "turn_spans": [[prefix, seq_len]],
                "routed_experts": routed,
                "primary_bank_id": banks[0],
                "mode": ["thinking", "agent_tool"][idx % 2],
            }
            assert tuple(record) == OPD_REPLAY_FIELDS
            handle.write(json.dumps(record) + "\n")
    return str(path)


def _config(tmp_path: Path, **overrides) -> PRMCPTConfig:
    fields = dict(
        wave_id=1,
        total_waves=2,
        banks_per_wave=4,
        wave_banks=WAVE_BANKS,
        hidden_size=HIDDEN,
        fill_steps=8,
        polish_steps=4,
        opd_steps=4,
        grad_accum_steps=2,
        lr_reader=2e-3,
        lr_pre_attn=2e-3,
        lr_sparse=5e-2,
        checkpoint_dir=str(tmp_path / "ckpt"),
        export_dir=str(tmp_path / "export"),
        checkpoint_interval=2,
        checkpoint_shard_bytes=None,
        pkm_grid_size=PKM_GRID,
        pkm_heads=PKM_HEADS,
        distributed_backend="gloo",
        check_step0_identity=True,
    )
    fields.update(overrides)
    return PRMCPTConfig(**fields)


def _hashes(model: nn.Module, keep) -> dict[str, str]:
    return {name: compute_param_sha256(param) for name, param in model.named_parameters() if keep(name)}


def _is_early(name: str) -> bool:
    return name.startswith("embedding.") or any(name.startswith(f"layers.{i}.") for i in range(CUTOFF_LAYER))


def _is_mounted_pre_attn(name: str) -> bool:
    return any(name.startswith((f"layers.{i}.self_attention.", f"layers.{i}.input_layernorm.")) for i in MOUNT_LAYERS)


def _is_backbone_outside_pre_attn(name: str) -> bool:
    return ".prm_module." not in name and not _is_mounted_pre_attn(name)


def _prm_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.clone() for name, tensor in model.state_dict().items() if ".prm_module." in name}


def _latest_trainer_state(rank_dir: Path) -> dict:
    """trainer_state.json of the slot LATEST.json points at (two slots may hold the same step)."""
    latest = json.loads((rank_dir / LATEST_FILE).read_text())
    return json.loads((rank_dir / latest["latest_slot"] / TRAINER_STATE_FILE).read_text())


def _verify_manifest(export_dir: str, slots: int = PKM_GRID * PKM_GRID) -> dict:
    with open(os.path.join(export_dir, "prm_manifest.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)
    assert manifest["format"] == "prm_v6_int4_sym_g32"
    assert manifest["active_bank_ids"] == WAVE_BANKS
    assert manifest["mount_layers"] == list(MOUNT_LAYERS)
    assert manifest["num_slots_per_bank"] == slots
    keys = {(shard["layer_idx"], shard["bank_id"]) for shard in manifest["shards"]}
    assert keys == {(layer, bank) for layer in MOUNT_LAYERS for bank in WAVE_BANKS}
    assert len(manifest["shards"]) == len(keys)
    for shard in manifest["shards"]:
        with open(os.path.join(export_dir, shard["file"]), "rb") as handle:
            data = handle.read()
        assert len(data) == shard["byte_size"] == shard["num_slots"] * manifest["slot_stride_bytes"]
        assert hashlib.sha256(data).hexdigest() == shard["sha256"]
    return manifest


# ---- 0. loss and adapters ----------------------------------------------------------------------------------------


def test_masked_lm_cross_entropy_matches_ignore_index_reference():
    torch.manual_seed(0)
    logits = torch.randn(12, VOCAB)
    labels = torch.randint(0, VOCAB, (12,))
    labels[[0, 5]] = -100
    loss_mask = torch.ones(12)
    loss_mask[7] = 0.0
    loss, count = masked_lm_cross_entropy(logits, labels, loss_mask)
    keep = (labels != -100) & (loss_mask > 0)
    reference = torch.nn.functional.cross_entropy(logits[keep], labels[keep])
    assert count.item() == keep.sum().item() == 9
    assert torch.allclose(loss, reference, atol=1e-6)


def test_jsonl_microbatch_context_comes_from_the_packed_sample(tmp_path):
    """The adapter builds the PRM context with ``PRMMicrobatchContext.from_packed_sample`` (documents, turn
    spans, padding) and restricts Stage-1 routing to the wave's banks."""
    _, adapter = _build()
    dataset = _dataset(_write_corpus(tmp_path / "corpus.jsonl", num_docs=12))
    for sample in dataset:
        microbatch = microbatch_from_packed_sample(sample)
        assert microbatch.packed_sample is sample
        offsets = microbatch.cu_seqlens.tolist()
        assert offsets[0] == 0 and offsets[-1] == SEQ_LEN and offsets == sorted(offsets)
        ctx = adapter.context(microbatch, WAVE_BANKS)
        reference = PRMMicrobatchContext.from_packed_sample(adapter.prm_config, sample, stage1_router=_router())
        assert ctx.doc_boundaries == reference.doc_boundaries == [offsets]
        assert ctx.turn_spans == reference.turn_spans and ctx.system_prefix_lens == reference.system_prefix_lens
        assert ctx.active_banks == WAVE_BANKS and ctx.cutoff_layer_idx == CUTOFF_LAYER
        assert adapter.context(microbatch, WAVE_BANKS, cutoff_layer_idx=3).cutoff_layer_idx == 3


# ---- 1. Fill -> Polish on the real layer stack with real cross entropy and real JSONL ----------------------------


def test_fill_then_polish_trains_prm_with_real_cross_entropy_on_jsonl(tmp_path):
    model, adapter = _build()
    dataset = _dataset(_write_corpus(tmp_path / "corpus.jsonl"))
    trainer = PRMCPTTrainer(model=None, adapter=adapter, config=_config(tmp_path, fill_steps=12, cpt_only=True))
    early_before = _hashes(model, _is_early)
    backbone_before = _hashes(model, _is_backbone_outside_pre_attn)
    pre_attn_before = _hashes(model, _is_mounted_pre_attn)
    assert early_before and backbone_before and pre_attn_before

    trainer.attach_data(cpt_data=dataset)
    trainer.preflight_wave_start()
    trainer.run_fill_phase()

    assert trainer.phase == "fill_done" and trainer.global_step == 12
    assert trainer._step0_checked  # max |delta logit| == 0.0 held before the first update
    assert adapter.last_context.missing_layers() == set()
    assert adapter.last_context.activated_layers == set(MOUNT_LAYERS)
    # Fill: the wave's sparse banks and the dense Reader train, nothing else does
    sparse = trainer._sparse_params()
    assert len(sparse) == 2 * len(WAVE_BANKS)
    assert sum(float(p.grad.abs().sum()) for p in sparse if p.grad is not None) > 0
    readers = [p for m in model.modules() if isinstance(m, PKMLookaheadReader) for p in m.parameters()]
    assert readers and all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in readers)
    assert _hashes(model, _is_mounted_pre_attn) == pre_attn_before
    assert not any(p.requires_grad for name, p in model.named_parameters() if _is_mounted_pre_attn(name))
    # the early layers ran under no_grad: no gradient, no drift
    assert all(p.grad is None for name, p in model.named_parameters() if _is_early(name))
    fill_losses = list(trainer.loss_history)
    assert sum(fill_losses[-3:]) / 3 < sum(fill_losses[:3]) / 3, fill_losses
    assert set(trainer.last_metrics) >= {
        "step", "phase", "loss", "grad_norm", "tok_per_s", "active_slots", "hbm_gib", "ram_gib"
    }  # fmt: skip
    assert trainer.last_metrics["phase"] == "fill"
    assert trainer.last_metrics["grad_norm"] > 0 and trainer.last_metrics["active_slots"] > 0
    assert trainer.last_metrics["tok_per_s"] > 0 and trainer.last_metrics["ram_gib"] > 0
    ema_after_fill = [c.ema_mean.clone() for c in model.modules() if isinstance(c, CausalMeanCenterer)]
    assert any(float(ema.abs().sum()) > 0 for ema in ema_after_fill)  # the EMA follows the raw PRM output

    trainer.run_polish_phase()

    assert trainer.phase == "polish_done" and trainer.global_step == 16
    assert adapter.last_context.missing_layers() == set()
    # Polish: pre_attn of the mounted layers unfreezes and moves; the rest of the backbone does not
    assert all(p.requires_grad for name, p in model.named_parameters() if _is_mounted_pre_attn(name))
    pre_attn_after = _hashes(model, _is_mounted_pre_attn)
    assert all(pre_attn_after[name] != digest for name, digest in pre_attn_before.items())
    assert _hashes(model, _is_backbone_outside_pre_attn) == backbone_before
    assert _hashes(model, _is_early) == early_before
    assert trainer.sealed_sha256 == {}  # Polish seals nothing
    # banks of the other wave never moved: v_s still zero
    table = model.config.prm_shared_memory_table
    assert all(float(table.banks[bank].v.abs().sum()) == 0.0 for bank in range(4, TOTAL_BANKS))
    assert all(float(table.banks[bank].v.abs().sum()) > 0.0 for bank in WAVE_BANKS)


def test_training_without_a_prm_context_cannot_pass_silently(tmp_path):
    """A mounted layer that did not run its bypass fails the step instead of training without PRM."""
    model, adapter = _build()
    dataset = _dataset(_write_corpus(tmp_path / "corpus.jsonl", num_docs=20))
    trainer = PRMCPTTrainer(model=None, adapter=adapter, config=_config(tmp_path, check_step0_identity=False))
    model.layers[MOUNT_LAYERS[-1]].prm_v6_enabled = False  # this layer now ignores the context
    with pytest.raises(RuntimeError, match="bypass did not run on mounted layers"):
        trainer.train_wave(cpt_data=dataset)


# ---- 2. --cpt-only: no early seal, an intact checkpoint the OPD launch continues from ----------------------------


def test_cpt_only_does_not_seal_pre_attn_and_opd_resumes_from_its_checkpoint(tmp_path):
    corpus = _write_corpus(tmp_path / "corpus.jsonl")
    replay = _write_opd_replay(tmp_path / "opd_rollouts.jsonl")
    sealed_path = tmp_path / "export" / "sealed_pre_attn_sha256.json"

    model, adapter = _build()
    trainer = PRMCPTTrainer(model=None, adapter=adapter, config=_config(tmp_path, cpt_only=True))
    trainer.train_wave(cpt_data=_dataset(corpus))

    assert trainer.phase == "export_done" and trainer.global_step == 12
    assert not sealed_path.exists() and trainer.sealed_sha256 == {}
    assert not (tmp_path / "export" / "opd_kl_report.json").exists()
    _verify_manifest(str(tmp_path / "export"))
    rank_dir = tmp_path / "ckpt" / "rank_0000"
    assert 12 in intact_steps(str(rank_dir))
    state = _latest_trainer_state(rank_dir)
    assert state["phase"] == "export_done" and state["sealed_sha256"] == {}
    assert state["dataloader_cursor"]["consumed_tokens"] > 0 and state["topology"]["world_size"] == 1
    cpt_prm_state = _prm_state(model)
    cpt_pre_attn = compute_pre_attn_sha256(model, MOUNT_LAYERS)

    # an --opd-steps 0 launch means cpt-only too: it must not seal either
    assert _config(tmp_path, opd_steps=0).cpt_only

    # the OPD launch: a new process builds the same backbone, resumes, and goes straight to OPD
    fresh_model, fresh_adapter = _build()
    opd_trainer = PRMCPTTrainer(
        model=None, adapter=fresh_adapter, config=_config(tmp_path, fill_steps=0, polish_steps=0)
    )
    step, phase = opd_trainer.resume_from_checkpoint(
        opd_data=OPDReplayJSONLDataset(replay, wave_banks=WAVE_BANKS, loop=True)
    )
    assert (step, phase) == (12, "export_done")
    restored = _prm_state(fresh_model)
    assert restored.keys() == cpt_prm_state.keys()
    assert all(torch.equal(restored[name], cpt_prm_state[name]) for name in restored)
    assert compute_pre_attn_sha256(fresh_model, MOUNT_LAYERS) == cpt_pre_attn

    opd_trainer.train_wave()
    assert opd_trainer.phase == "completed" and opd_trainer.global_step == 16
    sealed = json.loads(sealed_path.read_text())  # sealed only now, after OPD
    assert sealed["wave_id"] == 1 and sealed["sha256"] == compute_pre_attn_sha256(fresh_model, MOUNT_LAYERS)
    assert sealed["sha256"] != cpt_pre_attn  # OPD trained pre_attn after the CPT snapshot


def test_opd_that_fails_the_kl_threshold_leaves_pre_attn_unsealed(tmp_path):
    replay = _write_opd_replay(tmp_path / "opd_rollouts.jsonl")
    _, adapter = _build()
    config = _config(tmp_path, fill_steps=4, polish_steps=2, opd_steps=2, kl_acceptance_threshold=1e-12)
    trainer = PRMCPTTrainer(model=None, adapter=adapter, config=config)
    trainer.train_wave(
        cpt_data=_dataset(_write_corpus(tmp_path / "corpus.jsonl")),
        opd_data=OPDReplayJSONLDataset(replay, wave_banks=WAVE_BANKS, loop=True),
    )
    assert trainer.opd_kl_report["p95_kl"] > 1e-12 and trainer.opd_kl_report["failing_banks"]
    assert not os.path.exists(config.sealed_sha256_path) and trainer.sealed_sha256 == {}


# ---- 3. two gloo ranks: per-rank NVMe shards, interruption, --resume ---------------------------------------------


class _Interrupted(Exception):
    pass


def _dp_worker(rank: int, world_size: int, init_file: str, work_dir: str, mode: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=Path(init_file).as_uri(), rank=rank, world_size=world_size)
    try:
        work = Path(work_dir)
        run = work / ("continuous" if mode == "continuous" else "interrupted")
        _, adapter = _build()  # every rank builds the same replica
        dataset = _dataset(str(work / "corpus.jsonl"), dp_rank=rank, dp_world_size=world_size)
        trainer = PRMCPTTrainer(
            model=None,
            adapter=adapter,
            config=_config(run, cpt_only=True, grad_accum_steps=1, check_step0_identity=False),
            dp_group=dist.group.WORLD,
        )
        if mode == "interrupt":
            train_step = trainer._train_step_cpt

            def dying_step(batch):
                if trainer.global_step == 5:  # steps 2 and 4 are checkpointed, step 5 is lost
                    raise _Interrupted
                return train_step(batch)

            trainer._train_step_cpt = dying_step
            with pytest.raises(_Interrupted):
                trainer.train_wave(cpt_data=dataset)
            return
        if mode == "resume":
            step, phase = trainer.resume_from_checkpoint(cpt_data=dataset)
            assert (step, phase, trainer.phase_step) == (2, "fill", 2), (step, phase, trainer.phase_step)
        trainer.train_wave(cpt_data=dataset)
        torch.save(
            {
                "losses": trainer.loss_history,
                "phase": trainer.phase,
                "global_step": trainer.global_step,
                "prm": _prm_state(adapter.module),
                "pre_attn": compute_pre_attn_sha256(adapter.module, MOUNT_LAYERS),
                "tokens": trainer.tokens_consumed,
            },
            work / f"{mode}_rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def _spawn(work_dir: Path, mode: str, world_size: int = 2) -> None:
    init_file = str(work_dir / f"rendezvous_{mode}_{time.monotonic_ns()}")
    context = mp.spawn(_dp_worker, args=(world_size, init_file, str(work_dir), mode), nprocs=world_size, join=False)
    deadline = time.monotonic() + SPAWN_TIMEOUT_S
    while not context.join(timeout=1.0):
        if time.monotonic() > deadline:
            for process in context.processes:
                if process.is_alive():
                    process.kill()
            pytest.fail(f"{mode} workers did not finish within {SPAWN_TIMEOUT_S}s")


def test_two_ranks_checkpoint_every_shard_and_resume_matches_the_uninterrupted_run(tmp_path):
    _write_corpus(tmp_path / "corpus.jsonl", num_docs=400)
    _spawn(tmp_path, "continuous")
    _spawn(tmp_path, "interrupt")

    # every rank wrote its own dual-slot shard with the data cursor and the topology
    ckpt = tmp_path / "interrupted" / "ckpt"
    for rank in range(2):
        rank_dir = ckpt / f"rank_{rank:04d}"
        steps = intact_steps(str(rank_dir))
        assert set(steps) == {2, 4}
        state = json.loads((Path(steps[4]) / TRAINER_STATE_FILE).read_text())
        assert state["phase"] == "fill" and state["phase_step"] == 4 and state["rank_id"] == rank
        assert state["topology"] == {
            "world_size": 2, "dp_rank": rank, "dp_world_size": 2, "ep_rank": 0, "ep_size": 1
        }  # fmt: skip
        assert state["dataloader_cursor"]["byte_offset"] > 0 and state["dataloader_cursor"]["consumed_tokens"] > 0
    cursors = [
        json.loads((Path(intact_steps(str(ckpt / f"rank_{rank:04d}"))[4]) / TRAINER_STATE_FILE).read_text())[
            "dataloader_cursor"
        ]
        for rank in range(2)
    ]
    assert cursors[0] != cursors[1]  # each rank's own position in its own shard of the corpus

    # rank 1 lost its newest snapshot mid-write: the cluster must fall back to step 2 on both ranks
    os.remove(Path(intact_steps(str(ckpt / "rank_0001"))[4]) / META_FILE)
    _spawn(tmp_path, "resume")

    for rank in range(2):
        continuous = torch.load(tmp_path / f"continuous_rank{rank}.pt")
        resumed = torch.load(tmp_path / f"resume_rank{rank}.pt")
        assert continuous["phase"] == resumed["phase"] == "export_done"
        assert continuous["global_step"] == resumed["global_step"] == 12
        assert len(continuous["losses"]) == 12 and len(resumed["losses"]) == 10
        assert resumed["losses"] == continuous["losses"][2:]  # bit-identical losses after the resume point
        assert resumed["pre_attn"] == continuous["pre_attn"]
        assert resumed["prm"].keys() == continuous["prm"].keys()
        for name, tensor in continuous["prm"].items():
            assert torch.equal(resumed["prm"][name], tensor), name
    # the two data-parallel replicas hold the same model after the cross-DP sync, on different data
    rank0, rank1 = (torch.load(tmp_path / f"resume_rank{rank}.pt") for rank in range(2))
    assert rank0["losses"] == rank1["losses"]  # the reported loss is the DP mean
    for name, tensor in rank0["prm"].items():
        assert torch.equal(rank1["prm"][name], tensor), name
    assert rank0["pre_attn"] == rank1["pre_attn"]

    # multi-rank export: one flat archive, the same bytes as the uninterrupted run's
    for run in ("continuous", "interrupted"):
        export_dir = tmp_path / run / "export"
        _verify_manifest(str(export_dir))
        assert not (export_dir / prm_cpt_trainer.EXPORT_PARTS_DIR).exists()
    shas = [
        {
            s["file"]: s["sha256"]
            for s in json.loads((tmp_path / run / "export" / "prm_manifest.json").read_text())["shards"]
        }
        for run in ("continuous", "interrupted")
    ]
    assert shas[0] == shas[1]


# ---- 4. OPD: replay JSONL -> online early layers -> KL -> per-bank p95 report ------------------------------------


def test_opd_replay_dataset_reads_the_contract_shards_by_rank_and_resumes(tmp_path):
    replay = _write_opd_replay(tmp_path / "opd_rollouts.jsonl", num_records=7)
    samples = list(OPDReplayJSONLDataset(replay, wave_banks=WAVE_BANKS))
    assert [s.sample_id for s in samples] == [f"p{i}#0" for i in range(7)]
    first = samples[0]
    assert first.token_ids.shape == (40,) and first.prm_stage1_bank_ids.shape == (40, TOP_M)
    assert first.prm_active_mask.dtype == torch.bool and int(first.prm_active_mask.sum()) == 34
    assert first.routed_experts.shape == (39, 3, 2) and samples[1].routed_experts.shape == (39, 3, 2)
    assert samples[2].routed_experts is None and first.prompt_len == 20 and first.mode == "thinking"

    shards = [[s.sample_id for s in OPDReplayJSONLDataset(replay, dp_rank=r, dp_world_size=3)] for r in range(3)]
    assert sorted(sum(shards, [])) == sorted(s.sample_id for s in samples)
    assert all(len(set(a) & set(b)) == 0 for i, a in enumerate(shards) for b in shards[i + 1 :])

    looping = OPDReplayJSONLDataset(replay, loop=True)
    iterator = iter(looping)
    seen = [next(iterator).sample_id for _ in range(9)]
    assert seen[7:] == seen[:2] and looping.epoch == 1
    state = json.loads(json.dumps(looping.state_dict()))
    resumed = OPDReplayJSONLDataset(replay, loop=True)
    resumed.load_state_dict(state)
    assert next(iter(resumed)).sample_id == next(iterator).sample_id

    truncated = next(iter(OPDReplayJSONLDataset(replay, max_seq_len=16)))
    assert truncated.token_ids.shape == (16,) and truncated.routed_experts.shape[0] == 16

    with pytest.raises(OPDReplayRecordError, match="outside the wave"):
        list(OPDReplayJSONLDataset(replay, wave_banks=[4, 5, 6, 7]))
    bad = json.loads(Path(replay).read_text().splitlines()[0])
    del bad["routed_experts"]
    (tmp_path / "bad.jsonl").write_text(json.dumps(bad) + "\n")
    with pytest.raises(OPDReplayRecordError, match="missing fields"):
        list(OPDReplayJSONLDataset(str(tmp_path / "bad.jsonl")))


def test_opd_from_replay_jsonl_trains_banks_freezes_reader_and_reports_per_bank_p95(tmp_path, monkeypatch):
    model, adapter = _build()
    base = copy.deepcopy(model)  # the original backbone the teacher must reproduce
    replay = _write_opd_replay(tmp_path / "opd_rollouts.jsonl")
    config = _config(tmp_path, opd_steps=6, opd_grad_accum_steps=2)
    assert config.opd_kl_mode == "forward_kl"
    trainer = PRMCPTTrainer(model=None, adapter=adapter, config=config)
    opd_data = OPDReplayJSONLDataset(replay, wave_banks=WAVE_BANKS, loop=True)
    trainer.attach_data(cpt_data=_dataset(_write_corpus(tmp_path / "corpus.jsonl")), opd_data=opd_data)
    trainer.preflight_wave_start()
    trainer.run_fill_phase()
    trainer.run_polish_phase()
    trainer.run_export_phase()

    fed: list[tuple] = []  # every (divergence, forward KL, banks, mask) the OPD steps hand to the accumulator
    accumulate = PerBankKLAccumulator.update

    def recording_update(
        self, token_div, token_reverse_kl, token_forward_kl, bank_ids, prm_active_mask, sample_mode=""
    ):
        fed.append(tuple(t.detach().cpu().numpy() for t in (token_div, token_forward_kl, bank_ids, prm_active_mask)))
        accumulate(self, token_div, token_reverse_kl, token_forward_kl, bank_ids, prm_active_mask, sample_mode)

    monkeypatch.setattr(PerBankKLAccumulator, "update", recording_update)
    reader_before = _hashes(model, lambda name: ".prm_module.reader." in name)
    ema_before = [c.ema_mean.clone() for c in model.modules() if isinstance(c, CausalMeanCenterer)]
    banks_before = [p.detach().clone() for p in trainer._sparse_params()]
    pre_attn_before = compute_pre_attn_sha256(model, MOUNT_LAYERS)
    backbone_before = _hashes(model, _is_backbone_outside_pre_attn)
    moments_before = sum(
        float(trainer.sparse_optimizer.state[p]["exp_avg"].abs().sum()) for p in trainer._sparse_params()
    )
    assert reader_before and moments_before > 0 and any(float(ema.abs().sum()) > 0 for ema in ema_before)

    trainer.run_opd_phase()

    assert trainer.phase == "opd_done" and trainer.global_step == 18
    assert opd_data.samples_yielded == 12  # 6 steps x 2 replayed sequences, read from the JSONL
    assert adapter.last_context.missing_layers() == set()  # the student ran PRM on the replayed banks
    # the Reader and the EMA are frozen bit for bit; the wave's banks and Wave 1's pre_attn train
    assert _hashes(model, lambda name: ".prm_module.reader." in name) == reader_before
    assert not any(p.requires_grad for name, p in model.named_parameters() if ".prm_module.reader." in name)
    ema_after = [c.ema_mean for c in model.modules() if isinstance(c, CausalMeanCenterer)]
    assert all(torch.equal(after, before) for after, before in zip(ema_after, ema_before, strict=True))
    banks_after = trainer._sparse_params()
    assert any(not torch.equal(after, before) for after, before in zip(banks_after, banks_before, strict=True))
    assert compute_pre_attn_sha256(model, MOUNT_LAYERS) != pre_attn_before
    assert _hashes(model, _is_backbone_outside_pre_attn) == backbone_before
    assert all(p.grad is None for name, p in model.named_parameters() if _is_early(name))

    # the teacher is the original model: pointer-swapped pre_attn, no PRM
    probe = trainer._to_microbatch(next(iter(OPDReplayJSONLDataset(replay))))
    with torch.no_grad(), trainer.whitebox_teacher.teacher_context():
        teacher_logits = adapter.forward_logits(probe, WAVE_BANKS, prm=False)
    with torch.no_grad(), prm_bypass_disabled():
        assert torch.equal(teacher_logits, base(probe.input_ids.unsqueeze(1))[:, 0])
    with torch.no_grad():
        student_logits = adapter.forward_logits(probe, WAVE_BANKS)
    assert not torch.equal(student_logits, teacher_logits)

    # the report: every token's divergence, per bank, exactly the offline numpy p95
    with open(config.opd_kl_report_path, encoding="utf-8") as handle:
        report = json.load(handle)
    assert report == trainer.opd_kl_report
    assert report["wave_id"] == 1 and report["mode"] == "forward_kl" and report["opd_steps"] == 12
    div, fwd, banks, active = (np.concatenate([step[i] for step in fed]) for i in range(4))
    assert div.shape == (12 * 40,) and int(active.sum()) == 12 * 34
    assert np.array_equal(div, fwd)  # forward_kl is the trained divergence
    assert set(report["per_bank_p95_kl"]) <= {str(bank) for bank in WAVE_BANKS} and len(report["per_bank_p95_kl"]) >= 2
    for bank, value in report["per_bank_p95_kl"].items():
        rows = active & (banks == int(bank)).any(axis=1)
        assert rows.sum() == report["per_bank"][bank]["tokens"] > 0
        assert report["per_bank"][bank]["sampled"] is False  # under the reservoir size: exact
        assert value == pytest.approx(float(np.quantile(div[rows].astype(np.float64), 0.95)), abs=0, rel=1e-12)
        assert value > 0
    assert report["max_bank_p95_kl"] == report["p95_kl"] == max(report["per_bank_p95_kl"].values())
    assert report["global"]["active_tokens"] == 12 * 34 and report["global"]["all_tokens"] == 12 * 40
    assert set(report["per_mode"]) == {"thinking", "agent_tool"}
    assert sorted(report["banks_without_tokens"] + [int(b) for b in report["per_bank_p95_kl"]]) == WAVE_BANKS
    # what yeto/prm_v6/wave_orchestrator.py reads: read_opd_kl takes "p95_kl", Stage 5 takes "per_bank_p95_kl"
    if (YETO_WORKTREE / "yeto" / "prm_v6" / "wave_orchestrator.py").is_file():
        sys.path.insert(0, str(YETO_WORKTREE))
        try:
            orchestrator = pytest.importorskip("yeto.prm_v6.wave_orchestrator")
            assert orchestrator.read_opd_kl(Path(config.opd_kl_report_path)) == report["p95_kl"]
            assert orchestrator.load_per_bank_kl_report(config.opd_kl_report_path) == {
                int(bank): value for bank, value in report["per_bank_p95_kl"].items()
            }
        finally:
            sys.path.remove(str(YETO_WORKTREE))

    # Wave 1 seals pre_attn only here, after OPD
    with open(config.sealed_sha256_path, encoding="utf-8") as handle:
        assert json.load(handle)["sha256"] == compute_pre_attn_sha256(model, MOUNT_LAYERS)


def test_per_bank_kl_reservoir_is_bounded_and_keeps_the_p95(tmp_path):
    """5000 tokens per bank into reservoirs of 256: memory stays at the reservoir size, counts stay exact, the
    p95 stays close to the stream's, and two ranks' states merge the same way."""
    generator = torch.Generator().manual_seed(5)
    capacity, steps, tokens_per_step = 256, 50, 200
    stream = [torch.distributions.LogNormal(-4.0, 1.0).sample((tokens_per_step,)) for _ in range(steps)]
    banks = [torch.randint(0, 2, (tokens_per_step, 1), generator=generator) for _ in range(steps)]
    banks = [torch.cat([b, b + 2], dim=1) for b in banks]  # each token addresses bank {0 or 1} and bank {2 or 3}
    mask = torch.ones(tokens_per_step, dtype=torch.bool)

    def feed(accumulator, step_ids):
        for step in step_ids:
            accumulator.update(stream[step], stream[step] * 2, stream[step], banks[step], mask, "thinking")

    exact = PerBankKLAccumulator(max_samples_per_bank=10**6)
    feed(exact, range(steps))
    bounded = PerBankKLAccumulator(max_samples_per_bank=capacity)
    feed(bounded, range(steps))
    rank_a, rank_b = PerBankKLAccumulator(capacity), PerBankKLAccumulator(capacity)
    feed(rank_a, range(0, steps, 2))
    feed(rank_b, range(1, steps, 2))
    merged = PerBankKLAccumulator(capacity)
    merged.merge([rank_a.state(), None, rank_b.state()])

    kwargs = dict(wave_id=1, wave_banks=WAVE_BANKS, mode="forward_kl", temperature=1.0)
    truth = exact.report(**kwargs)
    all_values = torch.cat(stream).numpy()
    assert truth["global"]["p95_kl"] == pytest.approx(float(np.quantile(all_values.astype(np.float64), 0.95)))
    assert all(entry["sampled"] is False for entry in truth["per_bank"].values())
    for accumulator in (bounded, merged):
        state = accumulator.state()
        assert all(rows.shape[0] <= capacity for _, rows in state["reservoirs"].values())
        assert sum(rows.nbytes for _, rows in state["reservoirs"].values()) <= 7 * capacity * 3 * 4
        report = accumulator.report(**kwargs)
        assert report["opd_steps"] == steps and report["max_samples_per_bank"] == capacity
        assert report["global"]["all_tokens"] == report["global"]["active_tokens"] == steps * tokens_per_step
        for bank, entry in report["per_bank"].items():
            assert entry["tokens"] == truth["per_bank"][bank]["tokens"] > 2000  # counts are exact
            assert entry["sampled"] is True
            assert entry["p95_kl"] == pytest.approx(truth["per_bank"][bank]["p95_kl"], rel=0.35)
            assert entry["reverse_kl_p95"] == pytest.approx(2 * entry["p95_kl"], rel=1e-5)  # rows stay together
        assert report["global"]["p95_kl"] == pytest.approx(truth["global"]["p95_kl"], rel=0.35)
    # deterministic: the same stream gives the same sample
    again = PerBankKLAccumulator(max_samples_per_bank=capacity)
    feed(again, range(steps))
    assert again.report(**kwargs)["per_bank_p95_kl"] == bounded.report(**kwargs)["per_bank_p95_kl"]
    # a small stream is kept whole, and merging small states is exact
    small_a, small_b, small = (PerBankKLAccumulator(capacity) for _ in range(3))
    feed(small_a, [0])
    small.merge([small_a.state(), small_b.state()])
    assert small.report(**kwargs)["global"] == {**small_a.report(**kwargs)["global"]}
    assert small.report(**kwargs)["global"]["sampled"] is False


# ---- 4b. Wave 2 in a new process inherits Wave 1's sealed dense state ---------------------------------------------


def test_wave2_in_a_new_process_loads_the_sealed_dense_state_and_trains(tmp_path):
    corpus = _write_corpus(tmp_path / "corpus.jsonl")
    replay = _write_opd_replay(tmp_path / "opd_rollouts.jsonl")
    sealed_sha = str(tmp_path / "waves" / "sealed_pre_attn_sha256.json")
    sealed_dense = str(tmp_path / "waves" / "sealed_pre_attn_dense.pt")
    shared = dict(sealed_sha256_path=sealed_sha, sealed_dense_state_path=sealed_dense)

    model, adapter = _build()
    wave1 = PRMCPTTrainer(model=None, adapter=adapter, config=_config(tmp_path / "w1", **shared))
    wave1.train_wave(
        cpt_data=_dataset(corpus), opd_data=OPDReplayJSONLDataset(replay, wave_banks=WAVE_BANKS, loop=True)
    )
    assert wave1.phase == "completed" and os.path.isfile(sealed_sha) and os.path.isfile(sealed_dense)
    sealed = torch.load(sealed_dense)
    assert sealed["pre_attn_sha256"] == wave1.sealed_sha256 == compute_pre_attn_sha256(model, MOUNT_LAYERS)
    assert any(".prm_module.reader." in name for name in sealed["state"])
    assert any(name.endswith(".centerer.ema_mean") for name in sealed["state"])
    assert any(_is_mounted_pre_attn(name) for name in sealed["state"])
    wave1_dense = {name: tensor.clone() for name, tensor in model.state_dict().items() if name in sealed["state"]}

    wave2_banks = [4, 5, 6, 7]
    wave2_config = dict(wave_id=2, wave_banks=wave2_banks, fill_steps=2, cpt_only=True, grad_accum_steps=1)

    # a new process builds the base checkpoint again: without the dense state its pre_attn is not the sealed one
    _, stale_adapter = _build()
    stale = PRMCPTTrainer(
        model=None,
        adapter=stale_adapter,
        config=_config(tmp_path / "w2_stale", sealed_sha256_path=sealed_sha, **wave2_config),
    )
    with pytest.raises(RuntimeError, match="pre_attn SHA-256 drift or tampering"):
        stale.train_wave(cpt_data=_dataset(corpus))

    fresh_model, fresh_adapter = _build()
    assert compute_pre_attn_sha256(fresh_model, MOUNT_LAYERS) != wave1.sealed_sha256
    wave2 = PRMCPTTrainer(model=None, adapter=fresh_adapter, config=_config(tmp_path / "w2", **shared, **wave2_config))
    reader_grads_seen = []
    step = wave2._train_step_cpt

    def checked_step(batch):
        loss = step(batch)
        readers = [p for m in fresh_model.modules() if isinstance(m, PKMLookaheadReader) for p in m.parameters()]
        reader_grads_seen.append(sum(float(p.grad.abs().sum()) for p in readers if p.grad is not None))
        return loss

    wave2._train_step_cpt = checked_step
    assert wave2.config.check_step0_identity  # asked for, but a Wave 2 start is not a zero perturbation
    wave2.train_wave(cpt_data=_dataset(corpus))
    assert not wave2._step0_checked
    # why: at a Wave 2 start the inherited EMA is not zero, so PRM already shifts the logits of active tokens
    _, start_adapter = _build()
    at_start = PRMCPTTrainer(
        model=None, adapter=start_adapter, config=_config(tmp_path / "w2_start", **shared, **wave2_config)
    )
    at_start.preflight_wave_start()
    at_start._set_stage("wave2_4_cpt")
    probe = at_start._to_microbatch(list(_dataset(corpus))[2])
    assert int(probe.prm_active_mask.sum()) > 0
    with pytest.raises(RuntimeError, match="zero-perturbation violated"):
        at_start._assert_step0_zero_perturbation(probe)

    assert wave2.phase == "export_done" and wave2.global_step == 2 and len(wave2.loss_history) == 2
    assert fresh_adapter.last_context.missing_layers() == set()
    # the sealed pre_attn was loaded and never moved; the SHA check ran at preflight, each checkpoint and the end
    assert wave2.sealed_sha256 == wave1.sealed_sha256
    assert compute_pre_attn_sha256(fresh_model, MOUNT_LAYERS) == wave1.sealed_sha256
    loaded = fresh_model.state_dict()
    assert all(torch.equal(loaded[name], tensor) for name, tensor in wave1_dense.items() if _is_mounted_pre_attn(name))
    # Wave 2 trains its own banks and keeps training the inherited Reader; Wave 1's banks stay untouched here
    table = fresh_model.config.prm_shared_memory_table
    assert any(float(table.banks[bank].v.detach().abs().sum()) > 0 for bank in wave2_banks)
    assert all(float(table.banks[bank].v.detach().abs().sum()) == 0 for bank in WAVE_BANKS)
    assert len(reader_grads_seen) == 2 and reader_grads_seen[-1] > 0
    # the Wave 2 archive records the seal it was trained against
    manifest = json.loads((tmp_path / "w2" / "export" / "prm_manifest.json").read_text())
    assert manifest["pre_attn_sha256"] == wave1.sealed_sha256 and manifest["active_bank_ids"] == wave2_banks
    assert json.loads((tmp_path / "w1" / "export" / "prm_manifest.json").read_text())["pre_attn_sha256"] is None


# ---- 4c. real-cluster startup details ------------------------------------------------------------------------------


def test_collective_scalars_live_on_the_communication_device(tmp_path, monkeypatch):
    """NCCL cannot move CPU tensors: every scalar the trainer all-reduces is built by ``_comm_tensor``, which
    puts it on the accelerator under NCCL."""
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda *args: "nccl")
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 3)
    assert prm_cpt_trainer._communication_device(torch.device("cpu")) == torch.device("cuda", 3)
    assert prm_cpt_trainer._communication_device(torch.device("cuda", 5)) == torch.device("cuda", 5)
    monkeypatch.setattr(dist, "get_backend", lambda *args: "gloo")
    assert prm_cpt_trainer._communication_device(torch.device("cpu")) == torch.device("cpu")
    monkeypatch.undo()

    _, adapter = _build()
    trainer = PRMCPTTrainer(model=None, adapter=adapter, config=_config(tmp_path))
    built, reduced = [], []
    comm_tensor = trainer._comm_tensor

    def recording_comm_tensor(values, dtype):
        built.append(comm_tensor(values, dtype))
        return built[-1]

    trainer._comm_tensor = recording_comm_tensor
    trainer._is_dist = True
    trainer.dp_group = object()
    monkeypatch.setattr(prm_cpt_trainer, "_group_size", lambda group: 2)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kwargs: reduced.append(tensor))
    trainer._world_any(True)
    trainer._reduce_max(1.5)
    trainer._finish_step(loss=1.0, tokens=8.0, active_tokens=4.0, lr_factor=1.0, started=time.perf_counter())
    assert len(reduced) == 3 and all(any(tensor is made for made in built) for tensor in reduced)
    assert [tuple(t.shape) for t in reduced] == [(1,), (1,), (4,)]


def test_opd_filler_rows_address_a_bank_of_the_wave(tmp_path):
    """Wave 2 trains banks 64..127 on a table that holds only those: the replay's filler rows (bank 0) and the
    sequence padding must not look up a bank the rank does not hold."""
    record = {
        "sample_id": "w2#0",
        "prompt_token_ids": [5, 6, 7],
        "output_token_ids": [8, 9, 10, 11, 12],
        "token_ids": [5, 6, 7, 8, 9, 10, 11, 12],
        "prm_stage1_bank_ids": [[0, 0, 0, 0]] * 3 + [[64, 70, 99, 127]] * 5,
        "prm_active_mask": [False] * 3 + [True] * 5,
        "turn_spans": [[3, 8]],
        "routed_experts": None,
        "primary_bank_id": 64,
        "mode": "thinking",
    }
    (tmp_path / "w2.jsonl").write_text(json.dumps(record) + "\n")
    sample = next(iter(OPDReplayJSONLDataset(str(tmp_path / "w2.jsonl"), wave_banks=range(64, 128))))
    microbatch = prm_cpt_trainer.microbatch_from_opd_sample(sample, pad_multiple=6, filler_bank_id=64)
    assert microbatch.input_ids.shape == (12,) and microbatch.num_real_tokens == 8
    assert int(microbatch.active_bank_ids.min()) >= 64 and int(microbatch.active_bank_ids.max()) <= 127
    assert microbatch.active_bank_ids[3:8].tolist() == [[64, 70, 99, 127]] * 5  # recorded rows are untouched
    assert microbatch.active_bank_ids[:3].eq(64).all() and microbatch.active_bank_ids[8:].eq(64).all()
    assert sample.prm_stage1_bank_ids[:3].eq(0).all()  # the sample itself is not rewritten
    unpadded = prm_cpt_trainer.microbatch_from_opd_sample(sample, filler_bank_id=64)
    assert unpadded.active_bank_ids[:3].eq(64).all() and sample.prm_stage1_bank_ids[:3].eq(0).all()

    # the trainer fills with the first bank of the wave it trains
    _, adapter = _build()
    config = _config(tmp_path, wave_id=2, wave_banks=[4, 5, 6, 7])
    trainer = PRMCPTTrainer(model=None, adapter=adapter, config=config)
    replayed = next(iter(OPDReplayJSONLDataset(_write_opd_replay(tmp_path / "w1.jsonl"))))
    assert trainer._to_microbatch(replayed).active_bank_ids[~replayed.prm_active_mask].eq(4).all()


def test_fitted_router_with_idf_weights_loads_into_a_new_router(tmp_path):
    fitted = _router()
    generator = torch.Generator().manual_seed(9)
    hidden = [torch.randn(24, HIDDEN, generator=generator) for _ in range(6)]
    tokens = [torch.randint(0, VOCAB, (24,), generator=generator) for _ in range(6)]
    fitted.fit(hidden, [[(0, 12), (12, 24)]] * 6, token_ids_list=tokens, vocab_size=VOCAB, num_iters=2)
    assert fitted.idf_weights.shape == (VOCAB,)  # sized by fit; a new router's buffer is empty
    path = str(tmp_path / "router_hyb13.pt")
    torch.save(fitted.state_dict(), path)

    fresh = Hyb13Router(hidden_size=HIDDEN, total_banks=TOTAL_BANKS, top_m=TOP_M, turn_window=64)
    assert fresh.idf_weights.numel() == 0
    with pytest.raises(RuntimeError, match="size mismatch"):
        fresh.load_state_dict(torch.load(path))
    prm_cpt_trainer.load_stage1_router_state(fresh, path)
    assert all(torch.equal(tensor, fitted.state_dict()[name]) for name, tensor in fresh.state_dict().items())
    routed = [r.route_turns(hidden[0], [(0, 12), (12, 24)], token_ids=tokens[0]) for r in (fitted, fresh)]
    assert all(torch.equal(a, b) for a, b in zip(*routed, strict=True))


# ---- 5. int4_sym_g32 export ---------------------------------------------------------------------------------------


def test_export_writes_every_wave_bank_with_matching_sha256_and_sqnr(tmp_path):
    model, adapter = _build()
    trainer = PRMCPTTrainer(model=None, adapter=adapter, config=_config(tmp_path, cpt_only=True))
    trainer.train_wave(cpt_data=_dataset(_write_corpus(tmp_path / "corpus.jsonl")))
    manifest = _verify_manifest(trainer.config.export_dir)
    assert manifest["wave_id"] == 1 and manifest["hidden_size"] == HIDDEN and manifest["total_banks"] == TOTAL_BANKS

    table = model.config.prm_shared_memory_table
    for shard in manifest["shards"]:
        packed = np.fromfile(os.path.join(trainer.config.export_dir, shard["file"]), dtype=np.uint8)
        packed = torch.from_numpy(packed).reshape(shard["num_slots"], manifest["slot_stride_bytes"])
        bank = table.banks[shard["bank_id"]]
        original = torch.cat([bank.u.detach(), bank.v.detach()], dim=-1)
        restored = dequantize_int4_sym_g32(packed, hidden_size=HIDDEN, group_size=manifest["group_size"])
        assert compute_sqnr(original, restored) >= 19.5


def test_striped_rank_parts_assemble_into_the_unsharded_archive(tmp_path):
    """Two ranks striping every bank's slots (slot_id % 2) export their stripes; rank 0 interleaves them into
    the bytes an unsharded export writes."""
    _, adapter = _build()
    trainer = PRMCPTTrainer(model=None, adapter=adapter, config=_config(tmp_path))
    generator = torch.Generator().manual_seed(3)
    slots = PKM_GRID * PKM_GRID
    weights = {
        (layer, bank): torch.randn(slots, 2 * HIDDEN, generator=generator)
        for layer in MOUNT_LAYERS
        for bank in WAVE_BANKS
    }
    reference_dir = str(tmp_path / "reference")
    trainer._export_archive(reference_dir, weights)

    parts = []
    for stripe_rank in range(2):
        part_dir = str(tmp_path / "export" / prm_cpt_trainer.EXPORT_PARTS_DIR / f"rank_{stripe_rank:04d}")
        _, manifest = trainer._export_archive(part_dir, {key: w[stripe_rank::2] for key, w in weights.items()})
        parts.append(
            {
                "dir": part_dir,
                "manifest": manifest,
                "stripe_rank": stripe_rank,
                "stripe_world": 2,
                "slots_per_bank": slots,
            }
        )
    trainer._assemble_export(parts)

    merged = _verify_manifest(trainer.config.export_dir)
    reference = _verify_manifest(reference_dir)
    assert merged == reference
    with pytest.raises(RuntimeError, match="incomplete"):
        partial = copy.deepcopy(parts)
        partial[0]["manifest"]["shards"] = partial[0]["manifest"]["shards"][:-1]
        partial[1]["manifest"]["shards"] = partial[1]["manifest"]["shards"][:-1]
        trainer._assemble_export(partial)


# ---- 6. Stage 2 calibration metrics --------------------------------------------------------------------------------

STAGE2_FLOAT_FIELDS = (
    "l27_dx_cosine_sim",
    "router_load_max_mean_ratio",
    "teacher_pointer_swap_max_delta_logit",
    "measured_tokens_per_sec",
    "peak_hbm_gib",
    "peak_cgroup_ram_tib",
    "tmp_data_watermark_gib",
)
STAGE2_INT_FIELDS = ("sustained_steps", "router_active_banks")
STAGE2_BOOL_FIELDS = ("oom_detected", "w4a8_fwd_active", "mxfp8_dx_active")


def test_stage2_benchmark_writes_measured_metrics_the_calibration_gate_can_load(tmp_path):
    _, adapter = _build()
    trainer = PRMCPTTrainer(model=None, adapter=adapter, config=_config(tmp_path, check_step0_identity=False))
    cluster = {"num_nodes": 1, "gpus_per_node": 1, "gpu_type": "cpu"}
    metrics = trainer.run_stage2_benchmark(
        _dataset(_write_corpus(tmp_path / "corpus.jsonl")), steps=4, cluster=cluster
    )
    out = tmp_path / "stage2" / "metrics.json"
    prm_cpt_trainer._write_stage2_metrics(str(out), metrics)
    loaded = json.loads(out.read_text())

    for name in STAGE2_FLOAT_FIELDS:
        assert isinstance(loaded[name], float) and loaded[name] == loaded[name], name  # present, not NaN
    for name in STAGE2_INT_FIELDS:
        assert isinstance(loaded[name], int) and not isinstance(loaded[name], bool), name
    for name in STAGE2_BOOL_FIELDS:
        assert isinstance(loaded[name], bool), name
    assert loaded["sustained_steps"] == 4 and loaded["oom_detected"] is False
    assert loaded["l27_dx_cosine_sim"] >= 0.999  # no low-precision kernel on CPU: both backward passes agree
    assert loaded["teacher_pointer_swap_max_delta_logit"] == 0.0  # Fill never touches the teacher's pre_attn
    assert loaded["measured_tokens_per_sec"] > 0 and loaded["peak_cgroup_ram_tib"] > 0
    assert 1 <= loaded["router_active_banks"] <= len(WAVE_BANKS)
    assert set(loaded["bank_load_scores"]) <= {str(bank) for bank in WAVE_BANKS}
    assert loaded["router_load_max_mean_ratio"] >= 1.0
    # this CPU run has no native W4A8 / MXFP8 kernel, and the metrics say so instead of claiming one
    assert loaded["w4a8_fwd_active"] is False and loaded["mxfp8_dx_active"] is False
    assert loaded["cluster"] == cluster and len(loaded["code_fingerprint"]) == 64
    assert trainer.global_step == 4 and len(trainer.loss_history) == 4

    if not (YETO_WORKTREE / "yeto" / "prm_v6" / "stage2_k31_calibration.py").is_file():
        return
    sys.path.insert(0, str(YETO_WORKTREE))
    try:
        stage2 = pytest.importorskip("yeto.prm_v6.stage2_k31_calibration")
        calibration, provenance = stage2.load_stage2_metrics(str(out))
        assert calibration.sustained_steps == 4 and calibration.l27_dx_cosine_sim == loaded["l27_dx_cosine_sim"]
        assert calibration.measured_tokens_per_sec == loaded["measured_tokens_per_sec"]
        assert calibration.w4a8_fwd_active is False and calibration.num_nodes == 1
        assert provenance["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    finally:
        sys.path.remove(str(YETO_WORKTREE))


# ---- CLI contract -------------------------------------------------------------------------------------------------

LAUNCHER_ARGV = [
    "--enable-prm-v6", "--wave-id", "1", "--total-waves", "4", "--banks-per-wave", "64", "--hidden-size", "7168",
    "--num-layers", "93", "--prm-mount-layers", "27,31,35", "--prm-router-layer-idx", "2",
    "--prm-cutoff-layer-idx", "27", "--hf-checkpoint", "/tmp/data/models/Kimi-K3.1-Pro",
    "--tokenizer-path", "/tmp/data/models/Kimi-K3.1-Pro", "--jsonl-data", "/workspace/prm_data/wave_1/*.jsonl",
    "--uint32-data-dir", "/workspace/prm_data/u32", "--opd-replay-jsonl", "/workspace/opd/opd_rollouts.jsonl",
    "--seq-len", "8192", "--global-batch-size", "2040", "--micro-batch-size", "1", "--fill-steps", "100",
    "--polish-steps", "20", "--opd-steps", "0", "--cpt-only", "--checkpoint-dir", "/tmp/data/prm_ckpt/wave_1",
    "--export-dir", "/workspace/prm_waves/wave_1_int4_g32",
    "--sealed-sha256-path", "/workspace/prm_waves/sealed_pre_attn_sha256.json",
    "--sealed-dense-state-path", "/workspace/prm_waves/sealed_pre_attn_dense.pt",
    "--opd-kl-report-path", "/workspace/prm_waves/wave_1_opd_kl_report.json", "--opd-kl-mode", "forward_kl",
    "--opd-temperature", "1.0", "--checkpoint-interval", "50", "--distributed-backend", "nccl",
    "--ep-size", "32", "--dp-size", "6", "--edp-size", "6", "--tp-size", "8", "--pp-size", "1",
    "--sequence-parallel", "--require-native-blackwell-accel", "--block-fp8-backbone", "--no-moe-recompute",
    "--sparse-grad", "--lr-sparse", "1e-3", "--lr-reader", "1e-4", "--lr-pre-attn", "5e-5", "--resume",
    "--stage2-benchmark-steps", "500", "--stage2-metrics-out", "/workspace/prm_waves/stage2_metrics.json",
]  # fmt: skip


def test_cli_accepts_the_full_launcher_argv_and_defaults_to_the_real_model():
    args, unknown = build_arg_parser().parse_known_args(LAUNCHER_ARGV)
    assert unknown == []
    assert args.synthetic_smoke is False and args.enable_prm_v6 and args.cpt_only and args.resume
    assert (args.ep_size, args.dp_size, args.edp_size, args.tp_size, args.pp_size) == (32, 6, 6, 8, 1)
    assert args.seq_len == 8192 and args.global_batch_size == 2040 and args.stage2_benchmark_steps == 500
    assert args.lr_pre_attn == 5e-5 and args.opd_kl_report_path.endswith("wave_1_opd_kl_report.json")
    defaults = build_arg_parser().parse_args([])
    assert defaults.distributed_backend == "nccl" and defaults.opd_kl_mode == "forward_kl"
    assert defaults.num_layers == 93 and not defaults.synthetic_smoke

    # 24 x 8 B200: dense DP 24, expert DP 6; a batch that only divides by the expert DP is rejected, not rounded
    assert prm_cpt_trainer._parallel_layout(args, world_size=192) == (24, 6, 85)
    args.global_batch_size = 2052
    with pytest.raises(SystemExit, match="dense DP 24"):
        prm_cpt_trainer._parallel_layout(args, world_size=192)
    args.allow_gbs_round_down = True
    assert prm_cpt_trainer._parallel_layout(args, world_size=192) == (24, 6, 85)


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the no-CUDA refusal")
def test_cli_without_synthetic_smoke_never_falls_back_to_the_toy_model():
    with pytest.raises(SystemExit, match="needs CUDA"):
        prm_cpt_trainer.main(["--enable-prm-v6", "--hf-checkpoint", "/nonexistent", "--jsonl-data", "/nonexistent"])
    with pytest.raises(SystemExit, match="takes no real-model arguments"):
        prm_cpt_trainer.main(["--synthetic-smoke", "--jsonl-data", "/nonexistent"])
    with pytest.raises(RuntimeError, match="require_native_blackwell_accel"):
        prm_cpt_trainer.main(["--synthetic-smoke", "--require-native-blackwell-accel"])


def test_cli_synthetic_smoke_runs_cpt_only_then_opd_from_the_checkpoint(tmp_path):
    common = [
        "--synthetic-smoke", "--banks-per-wave", "4", "--total-waves", "2", "--hidden-size", "32",
        "--checkpoint-dir", str(tmp_path / "ckpt"), "--export-dir", str(tmp_path / "export"),
        "--checkpoint-interval", "2", "--opd-kl-threshold", "1e9",
    ]  # fmt: skip
    prm_cpt_trainer.main([*common, "--fill-steps", "4", "--polish-steps", "2", "--opd-steps", "0", "--cpt-only"])
    sealed = tmp_path / "export" / "sealed_pre_attn_sha256.json"
    assert (tmp_path / "export" / "prm_manifest.json").is_file() and not sealed.exists()
    assert _latest_trainer_state(tmp_path / "ckpt" / "rank_0000")["phase"] == "export_done"

    prm_cpt_trainer.main([*common, "--fill-steps", "0", "--polish-steps", "0", "--opd-steps", "3", "--resume"])
    assert sealed.is_file()
    report = json.loads((tmp_path / "export" / "opd_kl_report.json").read_text())
    assert report["mode"] == "forward_kl" and report["opd_steps"] == 3 and report["per_bank_p95_kl"]
