# miles/backends/megatron_utils/prm_cpt_trainer.py
"""Ray-free torchrun CPT and OPD trainer for PreRouteMem-V6 (PRM-V6).

Coordinates the multi-phase lifecycle of a PRM-V6 training wave:
1. Fill Phase:
   - Configures trainable stage ('fill' for Wave 1, 'wave2_4_cpt' for Waves 2-4).
   - Updates dense reader parameters via AdamW and active wave sparse banks via HostSparseAdamW.
   - Updates CausalMeanCenterer EMA buffers post-forward.
   - Periodically checkpoints via DualSlotNVMeCheckpointer and records trainer_state.json.
2. Wave 1 Polish Phase:
   - Wave 1 only: snapshots original baseline pre_attn via PointerSwapWhiteBoxTeacher before unfreezing.
   - Trains active banks and unfreezes pre_attn on mounted PRM layers.
   - At phase completion, computes and seals the pre_attn SHA-256 digest map.
   - For Wave >= 2, strictly skips Polish and validates zero-drift vs sealed pre_attn.
3. int4_sym_g32 Archive Export:
   - Extracts active bank weights and exports INT4-quantized .bin shards with prm_manifest.json.
4. White-Box OPD Phase:
   - Resets HostSparseAdamW moments (zero_moments).
   - If freeze_mem_dense_opd is enabled, locks dense Reader weights and EMA.
   - Validates student routing replay metadata.
   - Computes teacher predictions using PointerSwapWhiteBoxTeacher and student predictions.
   - Optimizes student via ChunkedVocabParallelKL divergence loss.
   - Seals sealed_pre_attn_sha256.json at end of Wave 1.
5. Checkpoint Interrupt & Resume:
   - Seamlessly restores model, optimizer, seen_doc_hashes, and step states from NVMe checkpoints.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import os
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from miles.backends.megatron_utils.prm_whitebox_opd import (
    DEFAULT_MOUNTED_LAYERS,
    ChunkedVocabParallelKL,
    PointerSwapWhiteBoxTeacher,
    apply_freeze_mem_dense_opd,
    validate_and_prepare_opd_replay,
)
from miles_plugins.models.kimi_k3.prm_v6.freeze_and_cutoff import (
    compute_model_frozen_params_sha256,
    configure_prm_v6_trainable_stage,
)
from miles_plugins.models.kimi_k3.prm_v6.peer_swiglu import CausalMeanCenterer
from miles_plugins.models.kimi_k3.prm_v6.quant_int4_g32 import export_prm_manifest_and_archive
from miles_plugins.optim.host_sparse_adamw import HostSparseAdamW
from miles_plugins.optim.nvme_dual_slot_ckpt import DualSlotNVMeCheckpointer

logger = logging.getLogger(__name__)


def compute_pre_attn_sha256(model: nn.Module, mounted_layers: Sequence[int]) -> dict[str, str]:
    """Compute SHA-256 digests for all pre_attn / self_attention parameters on mounted layers."""
    hashes: dict[str, str] = {}
    for name, param in model.named_parameters():
        for l_idx in mounted_layers:
            layer_tag = f"layers.{l_idx}."
            if layer_tag in name and ("pre_attn" in name or "self_attention." in name or "input_layernorm." in name):
                data = param.detach().cpu().contiguous()
                hashes[name] = hashlib.sha256(data.numpy().tobytes()).hexdigest()
                break
    return hashes


def extract_wave_bank_weights(
    model: nn.Module,
    mounted_layers: Sequence[int],
    active_bank_ids: Sequence[int],
) -> dict[tuple[int, int], torch.Tensor]:
    """Extract packed [u || v] weights [num_slots, 2 * hidden_size] for active wave banks.

    Returns dict mapping (layer_idx, bank_id) -> tensor.
    """
    bank_weights: dict[tuple[int, int], torch.Tensor] = {}

    shared_table = getattr(
        model, "shared_memory_table", None
    )  # config-access-exempt: supports shared memory table models and per-layer table Megatron models
    if shared_table is not None:
        for bank_id in active_bank_ids:
            bank = shared_table.banks[bank_id]
            u_data = bank.u.detach().float().cpu()
            v_data = bank.v.detach().float().cpu()
            uv_packed = torch.cat([u_data, v_data], dim=-1)
            for l_idx in mounted_layers:
                bank_weights[(l_idx, bank_id)] = uv_packed
        return bank_weights

    # Fallback to inspecting layers directly
    layers = getattr(
        model, "layers", []
    )  # config-access-exempt: inspects layer sequence across Megatron and standalone models
    for l_idx in mounted_layers:
        if l_idx < len(layers):
            layer = layers[l_idx]
            prm_mod = getattr(
                layer, "prm_module", None
            )  # config-access-exempt: non-mounted layers leave prm_module unset or None
            table = (
                getattr(prm_mod, "memory_table", None) if prm_mod else None
            )  # config-access-exempt: PRMV6Layer exposes optional memory_table
            if table is not None:
                for bank_id in active_bank_ids:
                    bank = table.banks[bank_id]
                    u_data = bank.u.detach().float().cpu()
                    v_data = bank.v.detach().float().cpu()
                    bank_weights[(l_idx, bank_id)] = torch.cat([u_data, v_data], dim=-1)

    return bank_weights


@dataclasses.dataclass
class PRMCPTConfig:
    """Configuration for PreRouteMem-V6 CPT and OPD training."""

    wave_id: int = 1
    total_waves: int = 4
    banks_per_wave: int = 64
    wave_banks: list[int] | None = None
    hidden_size: int = 64
    group_size: int = 32
    mounted_layers: list[int] | None = None

    # Step counts per phase
    fill_steps: int = 10
    polish_steps: int = 5
    opd_steps: int = 5

    # Optimization
    lr_dense: float = 1e-4
    lr_sparse: float = 1e-3
    freeze_mem_dense_opd: bool = True
    opd_kl_mode: str = "reverse_kl"
    opd_temperature: float = 1.0
    chunk_size: int = 512

    # Storage and Checkpoints
    checkpoint_dir: str = "/tmp/prm_ckpt"
    export_dir: str = "/tmp/prm_export"
    sealed_sha256_path: str | None = None
    checkpoint_interval: int = 5
    checkpoint_shard_bytes: int = 1024 * 1024
    validate_fs: bool = False

    # Distributed and hardware
    distributed_backend: str = "gloo"
    device: str | None = None
    pkm_grid_size: int = 8
    pkm_heads: int = 2

    def __post_init__(self) -> None:
        if self.wave_banks is None:
            start_bank = (self.wave_id - 1) * self.banks_per_wave
            self.wave_banks = list(range(start_bank, start_bank + self.banks_per_wave))
        else:
            self.wave_banks = sorted(list(self.wave_banks))

        if self.wave_id >= 2:
            self.polish_steps = 0

        if self.sealed_sha256_path is None:
            self.sealed_sha256_path = os.path.join(self.export_dir, "sealed_pre_attn_sha256.json")


class PRMCPTTrainer:
    """Ray-free trainer coordinating Fill, Polish, Export, and White-Box OPD."""

    def __init__(
        self,
        model: nn.Module,
        config: PRMCPTConfig,
        tp_group: Any | None = None,
        dp_group: Any | None = None,
        lm_head: Callable[[torch.Tensor], torch.Tensor] | None = None,
        tp_lm_heads: list[Callable[[torch.Tensor], torch.Tensor]] | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.tp_group = tp_group
        self.dp_group = dp_group
        self.lm_head = lm_head
        self.tp_lm_heads = tp_lm_heads

        # Device determination following multi-hardware guidelines
        if device is not None:
            self.device = device
        elif config.device is not None:
            self.device = torch.device(config.device)
        elif hasattr(
            model, "device"
        ):  # config-access-exempt: wrapped models optionally expose a top-level device property
            self.device = model.device
        else:
            first_param = next(model.parameters(), None)
            self.device = first_param.device if first_param is not None else torch.device("cpu")

        # Discover mounted layers
        if config.mounted_layers is not None:
            self.mounted_layers = list(config.mounted_layers)
        elif hasattr(
            model, "prm_mount_layers"
        ):  # config-access-exempt: models optionally declare prm_mount_layers directly
            self.mounted_layers = list(model.prm_mount_layers)
        else:
            layers = getattr(
                model, "layers", []
            )  # config-access-exempt: inspects layer sequence across Megatron and standalone models
            mounted = [
                idx
                for idx, layer in enumerate(layers)
                if getattr(layer, "is_prm_mounted", False)
                or getattr(layer, "prm_module", None)
                is not None  # config-access-exempt: inspects mounted PRM layer markers across layer implementations
            ]
            self.mounted_layers = mounted or list(DEFAULT_MOUNTED_LAYERS)

        # Checkpointer and Teacher setup
        self.checkpointer = DualSlotNVMeCheckpointer(
            ckpt_dir=config.checkpoint_dir,
            shard_bytes=config.checkpoint_shard_bytes,
            safety_margin_bytes=1024 * 1024,
            validate_fs=config.validate_fs,
        )
        self.whitebox_teacher = PointerSwapWhiteBoxTeacher(
            model=self.model,
            mounted_layers=self.mounted_layers,
        )

        # State tracking
        self.global_step = 0
        self.phase_step = 0
        self.phase = "init"
        self.seen_doc_hashes: set[int] = set()
        self.sealed_sha256: dict[str, str] = {}
        self.initial_frozen_hashes: dict[str, str] = {}

        self.dense_optimizer: torch.optim.Optimizer | None = None
        self.sparse_optimizer: HostSparseAdamW | None = None
        self.kl_loss_fn: ChunkedVocabParallelKL | None = None

    def _setup_optimizers(self, stage: str) -> None:
        """Create separate AdamW for dense weights and HostSparseAdamW for active banks."""
        # 1. Dense trainable parameters (Reader, pre_attn if unfreezed)
        dense_params = []
        sparse_param_set = set()

        shared_table = getattr(
            self.model, "shared_memory_table", None
        )  # config-access-exempt: supports shared memory table models and per-layer table Megatron models
        if shared_table is not None:
            for b_idx in self.config.wave_banks:
                bank = shared_table.banks[b_idx]
                sparse_param_set.add(bank.u)
                sparse_param_set.add(bank.v)
        else:
            for layer in getattr(
                self.model, "layers", []
            ):  # config-access-exempt: inspects layer sequence across Megatron and standalone models
                prm_mod = getattr(
                    layer, "prm_module", None
                )  # config-access-exempt: non-mounted layers leave prm_module unset or None
                tbl = (
                    getattr(prm_mod, "memory_table", None) if prm_mod else None
                )  # config-access-exempt: PRMV6Layer exposes optional memory_table
                if tbl is not None:
                    for b_idx in self.config.wave_banks:
                        bank = tbl.banks[b_idx]
                        sparse_param_set.add(bank.u)
                        sparse_param_set.add(bank.v)

        for param in self.model.parameters():
            if param.requires_grad and param not in sparse_param_set:
                dense_params.append(param)

        if dense_params:
            self.dense_optimizer = torch.optim.AdamW(dense_params, lr=self.config.lr_dense, weight_decay=0.0)
        else:
            self.dense_optimizer = None

        # 2. Sparse Host memory parameters
        active_sparse_params = [p for p in sparse_param_set if p.requires_grad]
        if active_sparse_params:
            self.sparse_optimizer = HostSparseAdamW(active_sparse_params, lr=self.config.lr_sparse)
        else:
            self.sparse_optimizer = None

    def _verify_pre_attn_unaltered(self) -> None:
        """Enforce strict 100% bit-exact match against sealed pre_attn hashes."""
        current_hashes = compute_pre_attn_sha256(self.model, self.mounted_layers)
        for name, expected in self.sealed_sha256.items():
            actual = current_hashes.get(name)
            if actual is None or actual != expected:
                raise RuntimeError(
                    f"Mounted layer pre_attn SHA-256 drift or tampering detected for '{name}': "
                    f"expected {expected}, got {actual}. Hard breaker triggered!"
                )

    def preflight_wave_start(self) -> None:
        """Execute preflight validations before starting the wave lifecycle."""
        if self.config.wave_id == 1:
            logger.info("Initializing Wave 1 training lifecycle.")
            self.initial_frozen_hashes = compute_model_frozen_params_sha256(self.model)
        else:
            logger.info(
                "Initializing Wave %d training lifecycle: verifying sealed pre_attn.",
                self.config.wave_id,
            )
            if not os.path.isfile(self.config.sealed_sha256_path):
                raise FileNotFoundError(f"Sealed pre_attn digest file not found: {self.config.sealed_sha256_path}")
            with open(self.config.sealed_sha256_path, encoding="utf-8") as f:
                data = json.load(f)
            self.sealed_sha256 = data.get("sha256", data)
            self._verify_pre_attn_unaltered()

    def _allreduce_dense_gradients(self) -> None:
        """All-reduce dense parameter gradients across data-parallel ranks."""
        if self.dp_group is not None and dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size(group=self.dp_group)
            for param in self.model.parameters():
                if param.requires_grad and param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=self.dp_group)
                    param.grad.div_(world_size)

    def _step_causal_centerers(self, raw_input: torch.Tensor, mask: torch.Tensor) -> None:
        """Post-forward EMA update for all CausalMeanCenterer modules."""
        for module in self.model.modules():
            if isinstance(module, CausalMeanCenterer):
                module.step_ema(raw_input, mask)

    def save_checkpoint(self) -> str:
        """Save dual-slot NVMe checkpoint along with trainer_state.json metadata."""
        if self.config.wave_id >= 2 and self.sealed_sha256:
            self._verify_pre_attn_unaltered()

        trainer_state = {
            "wave_id": self.config.wave_id,
            "phase": self.phase,
            "global_step": self.global_step,
            "phase_step": self.phase_step,
            "seen_doc_hashes": sorted(list(self.seen_doc_hashes)),
            "sealed_sha256": self.sealed_sha256,
            "pre_attn_sha256": compute_pre_attn_sha256(self.model, self.mounted_layers),
        }

        state_dict = {
            "model": self.model.state_dict(),
            "dense_opt": self.dense_optimizer.state_dict() if self.dense_optimizer else None,
            "sparse_opt": self.sparse_optimizer.state_dict() if self.sparse_optimizer else None,
            "trainer_state": trainer_state,
        }

        is_dist = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if is_dist else 0

        slot_dir = None
        if rank == 0:
            slot_dir = self.checkpointer.save_checkpoint(self.global_step, state_dict)
            state_file = os.path.join(slot_dir, "trainer_state.json")
            with open(state_file, "w", encoding="utf-8") as f:
                json.dump(trainer_state, f, indent=2)

        if is_dist:
            dist.barrier()
            latest_slot = self.checkpointer.get_latest_slot_name()
            slot_dir = self.checkpointer.slot_paths[latest_slot] if latest_slot else None

        return slot_dir or self.checkpointer.ckpt_dir

    def resume_from_checkpoint(self) -> tuple[int, str]:
        """Restore model, optimizers, doc deduplication, and phase step from latest slot."""
        state_dict, step, slot = self.checkpointer.load_checkpoint()
        self.model.load_state_dict(state_dict["model"])

        trainer_state = state_dict.get("trainer_state", {})
        self.global_step = trainer_state.get("global_step", step)
        self.phase_step = trainer_state.get("phase_step", 0)
        self.phase = trainer_state.get("phase", "fill")
        self.seen_doc_hashes = set(trainer_state.get("seen_doc_hashes", []))
        self.sealed_sha256 = trainer_state.get("sealed_sha256", {})

        # Re-configure stage and restore optimizer states
        stage = "fill" if self.config.wave_id == 1 else "wave2_4_cpt"
        if self.phase == "wave1_polish":
            stage = "wave1_polish"
        elif self.phase == "opd":
            stage = "wave1_opd" if self.config.wave_id == 1 else "wave2_4_opd"

        configure_prm_v6_trainable_stage(
            self.model,
            stage=stage,
            active_bank_ids=self.config.wave_banks,
            freeze_mem_dense_opd=(self.phase == "opd" and self.config.freeze_mem_dense_opd),
        )
        self._setup_optimizers(stage)

        if self.dense_optimizer and state_dict.get("dense_opt"):
            self.dense_optimizer.load_state_dict(state_dict["dense_opt"])
        if self.sparse_optimizer and state_dict.get("sparse_opt"):
            self.sparse_optimizer.load_state_dict(state_dict["sparse_opt"])

        logger.info(
            "Resumed training from slot %s at step %d (phase=%s, phase_step=%d).",
            slot,
            self.global_step,
            self.phase,
            self.phase_step,
        )
        return self.global_step, self.phase

    def _train_step_cpt(self, batch: dict[str, Any]) -> float:
        """Execute one forward, EMA, backward, and optimization step for CPT."""
        doc_hash = batch.get("doc_hash64")
        if doc_hash is not None:
            if doc_hash in self.seen_doc_hashes:
                raise RuntimeError(f"Duplicate document hash {doc_hash:016x} encountered during training!")
            self.seen_doc_hashes.add(doc_hash)

        hidden_states = batch["hidden_states"].to(self.device)
        active_bank_ids = batch["active_bank_ids"].to(self.device)
        prm_active_mask = batch["prm_active_mask"].to(self.device)

        if self.dense_optimizer:
            self.dense_optimizer.zero_grad()
        if self.sparse_optimizer:
            self.sparse_optimizer.zero_grad()

        out = self.model(
            hidden_states=hidden_states,
            active_bank_ids=active_bank_ids,
            prm_active_mask=prm_active_mask,
            use_cutoff=True,
        )

        loss = (out**2).mean()
        loss.backward()

        self._step_causal_centerers(hidden_states, prm_active_mask)
        self._allreduce_dense_gradients()

        if self.dense_optimizer:
            self.dense_optimizer.step()
        if self.sparse_optimizer:
            self.sparse_optimizer.step()

        return float(loss.item())

    def run_fill_phase(self, data_iterator: Sequence[dict[str, Any]] | Any | None = None) -> None:
        """Run the Fill stage for active wave banks with backbone frozen."""
        self.phase = "fill"
        stage_name = "fill" if self.config.wave_id == 1 else "wave2_4_cpt"
        configure_prm_v6_trainable_stage(self.model, stage=stage_name, active_bank_ids=self.config.wave_banks)
        self._setup_optimizers(stage_name)

        logger.info(
            "Starting Fill Phase: wave=%d, steps=%d (resuming from %d).",
            self.config.wave_id,
            self.config.fill_steps,
            self.phase_step,
        )

        iter_data = iter(data_iterator) if data_iterator is not None else None

        while self.phase_step < self.config.fill_steps:
            batch = next(iter_data) if iter_data is not None else self._make_synthetic_batch()
            self._train_step_cpt(batch)

            self.phase_step += 1
            self.global_step += 1

            if self.config.wave_id >= 2:
                self._verify_pre_attn_unaltered()

            if self.global_step % self.config.checkpoint_interval == 0:
                self.save_checkpoint()

        self.phase_step = 0
        self.phase = "fill_done"
        logger.info("Fill Phase successfully completed at step %d.", self.global_step)

    def run_polish_phase(self, data_iterator: Sequence[dict[str, Any]] | Any | None = None) -> None:
        """Run Wave 1 Polish phase: unfreeze pre_attn and seal trained weights at completion."""
        if self.config.wave_id >= 2:
            logger.info("Wave %d >= 2: skipping Polish phase.", self.config.wave_id)
            self._verify_pre_attn_unaltered()
            return

        self.phase = "wave1_polish"
        # Snapshot original pre_attn before unfreezing
        self.whitebox_teacher.swap_to_teacher()
        self.whitebox_teacher.restore_to_student()

        configure_prm_v6_trainable_stage(self.model, stage="wave1_polish", active_bank_ids=self.config.wave_banks)
        self._setup_optimizers("wave1_polish")

        logger.info(
            "Starting Wave 1 Polish Phase: steps=%d (resuming from %d).",
            self.config.polish_steps,
            self.phase_step,
        )

        iter_data = iter(data_iterator) if data_iterator is not None else None

        while self.phase_step < self.config.polish_steps:
            batch = next(iter_data) if iter_data is not None else self._make_synthetic_batch()
            self._train_step_cpt(batch)

            self.phase_step += 1
            self.global_step += 1

            if self.global_step % self.config.checkpoint_interval == 0:
                self.save_checkpoint()

        # Seal trained pre_attn SHA-256
        self.sealed_sha256 = compute_pre_attn_sha256(self.model, self.mounted_layers)
        self.phase_step = 0
        self.phase = "polish_done"
        logger.info(
            "Wave 1 Polish Phase completed: sealed %d pre_attn tensors.",
            len(self.sealed_sha256),
        )

    def run_export_phase(self) -> tuple[str, dict[str, Any]]:
        """Export active wave banks to int4_sym_g32 .bin shards with prm_manifest.json."""
        self.phase = "export"
        logger.info(
            "Starting int4_sym_g32 export for Wave %d (banks: %s).",
            self.config.wave_id,
            self.config.wave_banks,
        )

        bank_weights = extract_wave_bank_weights(
            model=self.model,
            mounted_layers=self.mounted_layers,
            active_bank_ids=self.config.wave_banks,
        )

        is_dist = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if is_dist else 0

        manifest_path = os.path.join(self.config.export_dir, "prm_manifest.json")
        manifest = {}
        if rank == 0:
            manifest_path, manifest = export_prm_manifest_and_archive(
                output_dir=self.config.export_dir,
                wave_id=self.config.wave_id,
                hidden_size=self.config.hidden_size,
                bank_weights=bank_weights,
                active_bank_ids=self.config.wave_banks,
                mount_layers=self.mounted_layers,
                group_size=self.config.group_size,
                pkm_grid_size=self.config.pkm_grid_size,
                pkm_heads=self.config.pkm_heads,
                total_banks=self.config.banks_per_wave * self.config.total_waves,
            )

        if is_dist:
            dist.barrier()
            if rank != 0 and os.path.isfile(manifest_path):
                with open(manifest_path, encoding="utf-8") as f:
                    manifest = json.load(f)

        self.phase = "export_done"
        logger.info("int4_sym_g32 manifest and shards saved to %s", manifest_path)
        return manifest_path, manifest

    def _train_step_opd(self, sample: dict[str, Any]) -> float:
        """Execute one distillation step using PointerSwapWhiteBoxTeacher and ChunkedVocabParallelKL."""
        sample = validate_and_prepare_opd_replay(sample=sample, current_wave_banks=self.config.wave_banks)

        hidden_states = sample["hidden_states"].to(self.device)
        bank_ids = sample["prm_stage1_bank_ids"].to(self.device)
        active_mask = sample["prm_active_mask"].to(self.device)

        if self.dense_optimizer:
            self.dense_optimizer.zero_grad()
        if self.sparse_optimizer:
            self.sparse_optimizer.zero_grad()

        # 1. Teacher Pass under no_grad with parameter pointers swapped
        with torch.no_grad():
            with self.whitebox_teacher.teacher_context():
                h_teacher = self.model(
                    hidden_states=hidden_states,
                    active_bank_ids=bank_ids,
                    prm_active_mask=active_mask,
                    use_cutoff=True,
                )

        # 2. Student Pass with student pre_attn weights and PRM enabled
        h_student = self.model(
            hidden_states=hidden_states,
            active_bank_ids=bank_ids,
            prm_active_mask=active_mask,
            use_cutoff=True,
        )

        # 3. Chunked Vocab-Parallel KL Divergence
        loss, _ = self.kl_loss_fn(
            student_hidden=h_student,
            teacher_hidden=h_teacher,
            active_bank_ids=bank_ids,
        )

        self._allreduce_dense_gradients()

        if self.dense_optimizer:
            self.dense_optimizer.step()
        if self.sparse_optimizer:
            self.sparse_optimizer.step()

        return float(loss.item())

    def run_opd_phase(self, opd_iterator: Sequence[dict[str, Any]] | Any | None = None) -> None:
        """Run White-Box OPD distillation phase with sparse optimizer moment reset."""
        self.phase = "opd"

        # CPT -> OPD transition: Zero sparse optimizer moments
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.zero_moments(reset_steps=True)

        if self.config.freeze_mem_dense_opd:
            apply_freeze_mem_dense_opd(
                model=self.model,
                sparse_optimizer=self.sparse_optimizer,
                reset_optimizer_moments=False,
                is_wave1=(self.config.wave_id == 1),
                mounted_layers=self.mounted_layers,
            )

        stage_name = "wave1_opd" if self.config.wave_id == 1 else "wave2_4_opd"
        configure_prm_v6_trainable_stage(
            self.model,
            stage=stage_name,
            active_bank_ids=self.config.wave_banks,
            freeze_mem_dense_opd=self.config.freeze_mem_dense_opd,
        )
        self._setup_optimizers(stage_name)

        self.kl_loss_fn = ChunkedVocabParallelKL(
            lm_head=self.lm_head,
            chunk_size=self.config.chunk_size,
            mode=self.config.opd_kl_mode,
            temperature=self.config.opd_temperature,
            tp_group=self.tp_group,
            tp_lm_heads=self.tp_lm_heads,
        )

        logger.info(
            "Starting OPD Phase: wave=%d, mode=%s, steps=%d (resuming from %d).",
            self.config.wave_id,
            self.config.opd_kl_mode,
            self.config.opd_steps,
            self.phase_step,
        )

        iter_data = iter(opd_iterator) if opd_iterator is not None else None

        while self.phase_step < self.config.opd_steps:
            sample = next(iter_data) if iter_data is not None else self._make_synthetic_opd_sample()
            self._train_step_opd(sample)

            self.phase_step += 1
            self.global_step += 1

            if self.config.wave_id >= 2:
                self._verify_pre_attn_unaltered()

            if self.global_step % self.config.checkpoint_interval == 0:
                self.save_checkpoint()

        # At Wave 1 OPD completion, finalize sealed SHA-256 export
        if self.config.wave_id == 1:
            self.sealed_sha256 = compute_pre_attn_sha256(self.model, self.mounted_layers)
            is_dist = dist.is_available() and dist.is_initialized()
            rank = dist.get_rank() if is_dist else 0
            if rank == 0:
                os.makedirs(os.path.dirname(self.config.sealed_sha256_path), exist_ok=True)
                with open(self.config.sealed_sha256_path, "w", encoding="utf-8") as f:
                    json.dump({"wave_id": 1, "sha256": self.sealed_sha256}, f, indent=2)
                logger.info("Final sealed pre_attn hashes written to %s", self.config.sealed_sha256_path)
            if is_dist:
                dist.barrier()

        self.phase_step = 0
        self.phase = "opd_done"
        logger.info("OPD Phase completed successfully at step %d.", self.global_step)

    def train_wave(
        self,
        cpt_data: Any | None = None,
        polish_data: Any | None = None,
        opd_data: Any | None = None,
    ) -> None:
        """Run the end-to-end lifecycle for the configured wave."""
        self.preflight_wave_start()

        if self.phase in ("init", "fill"):
            self.run_fill_phase(cpt_data)
        if self.phase in ("fill_done", "wave1_polish") and self.config.wave_id == 1:
            self.run_polish_phase(polish_data if polish_data is not None else cpt_data)
        if self.phase in ("fill_done", "polish_done", "export"):
            self.run_export_phase()
        if self.phase in ("export_done", "opd"):
            self.run_opd_phase(opd_data)

        self.phase = "completed"
        if self.config.wave_id >= 2:
            self._verify_pre_attn_unaltered()
        logger.info("Wave %d lifecycle finished successfully.", self.config.wave_id)

    def _make_synthetic_batch(self, batch_size: int = 2) -> dict[str, Any]:
        """Generate synthetic batch for internal self-tests."""
        dim = self.config.hidden_size
        top_m = min(len(self.config.wave_banks), 2)
        b_slice = torch.tensor(self.config.wave_banks[:top_m], dtype=torch.int64).unsqueeze(0)
        return {
            "hidden_states": torch.randn(batch_size, dim, device=self.device),
            "active_bank_ids": b_slice.repeat(batch_size, 1).to(self.device),
            "prm_active_mask": torch.ones(batch_size, dtype=torch.bool, device=self.device),
            "doc_hash64": int(torch.randint(0, 2**60, (1,)).item()),
        }

    def _make_synthetic_opd_sample(self, seq_len: int = 4) -> dict[str, Any]:
        """Generate synthetic OPD replay sample for internal self-tests."""
        dim = self.config.hidden_size
        top_m = min(len(self.config.wave_banks), 2)
        b_slice = torch.tensor(self.config.wave_banks[:top_m], dtype=torch.int64).unsqueeze(0)
        return {
            "hidden_states": torch.randn(seq_len, dim, device=self.device),
            "prm_stage1_bank_ids": b_slice.repeat(seq_len, 1).to(self.device),
            "prm_active_mask": torch.ones(seq_len, dtype=torch.bool, device=self.device),
            "moe_routed_experts": torch.zeros((seq_len, 2), dtype=torch.int64, device=self.device),
        }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build pure-English CLI argument parser for torchrun training."""
    parser = argparse.ArgumentParser(
        description="PreRouteMem-V6 (PRM-V6) Wave Trainer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--wave-id", type=int, default=1, help="Wave index (1 to total-waves).")
    parser.add_argument("--total-waves", type=int, default=4, help="Total number of waves.")
    parser.add_argument("--banks-per-wave", type=int, default=64, help="Number of banks per wave.")
    parser.add_argument("--hidden-size", type=int, default=64, help="Model hidden size.")
    parser.add_argument("--fill-steps", type=int, default=10, help="Training steps for fill phase.")
    parser.add_argument("--polish-steps", type=int, default=5, help="Training steps for polish phase.")
    parser.add_argument("--opd-steps", type=int, default=5, help="Training steps for OPD phase.")
    parser.add_argument("--checkpoint-dir", type=str, default="/tmp/prm_ckpt", help="Checkpoint storage directory.")
    parser.add_argument("--export-dir", type=str, default="/tmp/prm_export", help="Quantized export directory.")
    parser.add_argument("--sealed-sha256-path", type=str, default=None, help="Path to sealed pre_attn JSON.")
    parser.add_argument(
        "--opd-kl-mode", choices=["reverse_kl", "forward_kl", "jsd"], default="reverse_kl", help="KL mode."
    )
    parser.add_argument("--opd-temperature", type=float, default=1.0, help="Distillation temperature.")
    parser.add_argument("--checkpoint-interval", type=int, default=5, help="Checkpoint frequency in steps.")
    parser.add_argument("--distributed-backend", type=str, default="gloo", help="PyTorch distributed backend.")
    parser.add_argument("--resume", action="store_true", help="Resume training from latest intact checkpoint.")
    return parser


def main() -> None:
    """Main CLI entrypoint for torchrun distributed training."""
    parser = build_arg_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    # Handle torchrun distributed environment
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    device = torch.device("cpu")
    if (
        hasattr(torch, "accelerator") and torch.accelerator.is_available()
    ):  # config-access-exempt: torch.accelerator availability depends on PyTorch version
        acc_type = torch.accelerator.current_accelerator().type
        torch.accelerator.set_device_index(local_rank)
        device = torch.device(f"{acc_type}:{local_rank}")

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend=args.distributed_backend,
            rank=rank,
            world_size=world_size,
        )

    config = PRMCPTConfig(
        wave_id=args.wave_id,
        total_waves=args.total_waves,
        banks_per_wave=args.banks_per_wave,
        hidden_size=args.hidden_size,
        fill_steps=args.fill_steps,
        polish_steps=args.polish_steps,
        opd_steps=args.opd_steps,
        checkpoint_dir=args.checkpoint_dir,
        export_dir=args.export_dir,
        sealed_sha256_path=args.sealed_sha256_path,
        opd_kl_mode=args.opd_kl_mode,
        opd_temperature=args.opd_temperature,
        checkpoint_interval=args.checkpoint_interval,
        distributed_backend=args.distributed_backend,
    )

    from miles_plugins.models.kimi_k3.prm_v6.freeze_and_cutoff import IsomorphicKimiK31BlockAttnResModel

    model = IsomorphicKimiK31BlockAttnResModel(
        hidden_size=config.hidden_size,
        num_layers=4,
        cutoff_layer=2,
        prm_mount_layers=(2, 3),
        total_banks=config.banks_per_wave * config.total_waves,
    ).to(device)

    lm_head = nn.Linear(config.hidden_size, 1024, bias=False).to(device)

    trainer = PRMCPTTrainer(
        model=model,
        config=config,
        lm_head=lm_head,
        device=device,
    )

    if args.resume:
        trainer.resume_from_checkpoint()

    trainer.train_wave()

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
