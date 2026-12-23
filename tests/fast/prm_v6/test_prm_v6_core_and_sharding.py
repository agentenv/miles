import json
import os

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from miles_plugins.models.kimi_k3.prm_v6 import (
    BlockAttnResCumulativeCap,
    CausalMeanCenterer,
    Hyb13Router,
    IntraNodeBankSharder,
    IsomorphicKimiK31BlockAttnResModel,
    PeerSwiGLUMemoryTable,
    PRMV6Layer,
    apply_single_layer_softcap,
    compute_model_frozen_params_sha256,
    compute_pre_attn_sha256,
    compute_sealed_dense_sha256,
    configure_prm_v6_trainable_stage,
    export_prm_manifest_and_archive,
    freeze_and_cutoff,
    get_edp_host_ownership,
    merge_wave_int4_archives,
    merge_waves,
    normalize_sealed_dense_sha256,
    quant_int4_g32,
    snake_pair_banks,
)

ALL_STAGES = ("fill", "wave1_polish", "wave1_opd", "wave2_4_cpt", "wave2_4_opd")
READER_PARAMS = ("q_proj.weight", "q_ln.weight", "k1", "k2", "gamma")


class TestRouterHyb13:
    """Task 1.1: Stage-1 Hyb1+3 Router tests."""

    def test_system_prefix_prm_off(self) -> None:
        """Enforce [System + Tool Schemas] PRM = OFF: tokens in [0, sys_len) must be inactive."""
        router = Hyb13Router(hidden_size=64, total_banks=8, top_m=2, turn_window=64)
        seq_len = 50
        sys_len = 15

        # Initialize centroids deterministically
        router.centroids.data.normal_(0.0, 1.0)
        router.centroids.data = F.normalize(router.centroids.data, p=2, dim=-1)

        hs1 = torch.randn(seq_len, 64)
        hs2 = hs1.clone()
        # Change user turn tokens (>= 15) in hs2
        hs2[sys_len:] = torch.randn(seq_len - sys_len, 64)

        turns = [(0, sys_len), (sys_len, seq_len)]

        _, token_banks1, mask1 = router.route_turns(hs1, turns, system_prefix_len=sys_len)
        _, token_banks2, mask2 = router.route_turns(hs2, turns, system_prefix_len=sys_len)

        # Assert system prefix tokens are 100% inactive with zero banks
        assert not mask1[:sys_len].any()
        assert not mask2[:sys_len].any()
        assert (token_banks1[:sys_len] == 0).all()
        assert (token_banks2[:sys_len] == 0).all()

        # User turn tokens must be active
        assert mask1[sys_len:].all()
        assert mask2[sys_len:].all()

    def test_causal_per_turn_append_invariant(self) -> None:
        """Appending Turn 2 MUST NEVER alter Turn 1's selected Bank IDs."""
        router = Hyb13Router(hidden_size=64, total_banks=8, top_m=2, turn_window=64)
        router.centroids.data.normal_(0.0, 1.0)
        router.centroids.data = F.normalize(router.centroids.data, p=2, dim=-1)

        hs_turn1 = torch.randn(30, 64)
        turns_single = [(0, 30)]

        turn_banks_single, token_banks_single, _ = router.route_turns(hs_turn1, turns_single, system_prefix_len=0)

        # Now append Turn 2
        hs_turn2 = torch.randn(40, 64)
        hs_multi = torch.cat([hs_turn1, hs_turn2], dim=0)
        turns_multi = [(0, 30), (30, 70)]

        turn_banks_multi, token_banks_multi, _ = router.route_turns(hs_multi, turns_multi, system_prefix_len=0)

        # Turn 1 bank IDs must be strictly invariant
        assert torch.equal(turn_banks_single[0], turn_banks_multi[0])
        assert torch.equal(token_banks_single[:30], token_banks_multi[:30])

        # Bank IDs must be sorted ascending
        assert (turn_banks_multi[0, 1:] >= turn_banks_multi[0, :-1]).all()
        assert (turn_banks_multi[1, 1:] >= turn_banks_multi[1, :-1]).all()

    def test_deterministic_offline_fitting(self) -> None:
        """Test fit() creates balanced clusters across all total_banks."""
        router = Hyb13Router(hidden_size=64, total_banks=4, top_m=2, turn_window=64)

        # Generate synthetic clusters
        torch.manual_seed(42)
        hs_list = []
        turn_list = []
        for _c in range(4):
            center = torch.randn(1, 64)
            for _ in range(10):
                sample = center + 0.1 * torch.randn(20, 64)
                hs_list.append(sample)
                turn_list.append([(0, 20)])

        router.fit(hs_list, turn_list, num_iters=15, tau=0.1, seed=42)

        # Centroids must be unit normalized
        centroid_norms = torch.norm(router.centroids, p=2, dim=-1)
        assert torch.allclose(centroid_norms, torch.ones_like(centroid_norms), atol=1e-5)

        # Evaluate bank assignments over training distribution
        assigned_banks = []
        for hs, turns in zip(hs_list, turn_list, strict=False):
            t_banks, _, _ = router.route_turns(hs, turns, system_prefix_len=0)
            assigned_banks.append(t_banks[0])

        all_assigned = torch.cat(assigned_banks).view(-1)
        unique_banks = torch.unique(all_assigned)
        assert len(unique_banks) == 4, f"Expected all 4 banks active, got {unique_banks}"


class TestPKMAndPeerSwiGLU:
    """Task 1.2: PKM lookahead addressing and PeerSwiGLU memory tests."""

    def test_step_0_bit_exact_zero_prm(self) -> None:
        """Because v_s is zero-initialized, step 0 PRM delta is identically 0.0."""
        layer = PRMV6Layer(
            hidden_size=64,
            total_banks=8,
            pkm_heads=2,
            pkm_grid_size=8,
            subkey_dim=16,
        )

        mlp_input = torch.randn(5, 64)
        h_prev2 = torch.randn(5, 64)
        y_mlp = torch.randn(5, 64)
        active_banks = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]])
        mask = torch.tensor([True, True, True, False, False])

        delta = layer(
            mlp_input=mlp_input,
            h_prev2=h_prev2,
            y_mlp=y_mlp,
            active_bank_ids=active_banks,
            prm_active_mask=mask,
            layer_idx=27,
        )

        # Step 0 PRM delta must be bit-exact 0.0
        assert (delta == 0.0).all()
        assert delta.abs().max().item() == 0.0

    def test_h_prev2_no_addressing_gradient(self) -> None:
        """Strictly h_{l-2}.detach() ensures zero gradient flows back to h_{l-2}."""
        layer = PRMV6Layer(
            hidden_size=64,
            total_banks=8,
            pkm_heads=2,
            pkm_grid_size=8,
            subkey_dim=16,
        )

        # Initialize v to non-zero to produce non-zero delta
        layer.memory_table.banks[0].v.data.normal_(0.0, 1.0)

        mlp_input = torch.randn(4, 64, requires_grad=True)
        h_prev2 = torch.randn(4, 64, requires_grad=True)
        y_mlp = torch.randn(4, 64)
        active_banks = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1]])
        mask = torch.tensor([True, True, True, True])

        delta = layer(
            mlp_input=mlp_input,
            h_prev2=h_prev2,
            y_mlp=y_mlp,
            active_bank_ids=active_banks,
            prm_active_mask=mask,
            layer_idx=27,
        )

        loss = delta.sum()
        loss.backward()

        # mlp_input receives gradient, but h_prev2 receives NO gradient
        assert mlp_input.grad is not None and (mlp_input.grad != 0.0).any()
        assert h_prev2.grad is None

    def test_step_1_nonzero_v_gradient(self) -> None:
        """At step 1, with gamma=1.0 and u_s != 0, v_s gets non-zero gradient."""
        layer = PRMV6Layer(
            hidden_size=64,
            total_banks=8,
            pkm_heads=2,
            pkm_grid_size=8,
            subkey_dim=16,
        )

        assert layer.reader.gamma.item() == 1.0
        assert (layer.memory_table.banks[0].v == 0.0).all()

        mlp_input = torch.randn(4, 64)
        h_prev2 = torch.randn(4, 64)
        y_mlp = torch.randn(4, 64)
        active_banks = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1]])
        mask = torch.tensor([True, True, True, True])

        delta = layer(
            mlp_input=mlp_input,
            h_prev2=h_prev2,
            y_mlp=y_mlp,
            active_bank_ids=active_banks,
            prm_active_mask=mask,
            layer_idx=27,
        )

        loss = delta.sum()
        loss.backward()

        # v for bank 0 and bank 1 must have non-zero gradients
        v_grad_bank0 = layer.memory_table.banks[0].v.grad
        assert v_grad_bank0 is not None
        assert (v_grad_bank0 != 0.0).any()

    def test_single_layer_softcap_bound(self) -> None:
        """Even under extreme outlier inputs (1e6x), RMS(delta_layer) <= 0.50 * RMS(y_mlp)."""
        centered = torch.randn(10, 64) * 1e6  # extreme outlier
        y_mlp = torch.randn(10, 64)
        gamma = torch.tensor(1.0)
        mask = torch.ones(10, dtype=torch.bool)

        capped = apply_single_layer_softcap(centered, gamma, y_mlp, mask)

        rms_capped = torch.sqrt(torch.mean(capped * capped, dim=-1) + 1e-6)
        rms_target = 0.50 * torch.sqrt(torch.mean(y_mlp * y_mlp, dim=-1) + 1e-6)

        # Cap must strictly bound RMS
        assert (rms_capped <= rms_target + 1e-5).all(), f"{rms_capped} vs {rms_target}"

    def test_block_cumulative_cap(self) -> None:
        """Cumulative block PRM RMS <= 0.50 * RMS(cum_backbone)."""
        block_cap = BlockAttnResCumulativeCap(hidden_size=64, block_size=12)
        mask = torch.ones(4, dtype=torch.bool)

        for layer_idx in range(12):
            delta = torch.randn(4, 64) * 5.0
            backbone = torch.randn(4, 64)
            eff_delta = block_cap.apply(delta, backbone, layer_idx, mask)

            assert eff_delta.shape == delta.shape
            cum_prm_rms = torch.sqrt(torch.mean(block_cap.cum_prm**2, dim=-1) + 1e-6)
            cum_bb_rms = 0.50 * torch.sqrt(torch.mean(block_cap.cum_backbone**2, dim=-1) + 1e-6)
            assert (cum_prm_rms <= cum_bb_rms + 1e-5).all()

    def test_causal_mean_centerer(self) -> None:
        """CausalMeanCenterer uses pre-step ema_mean and updates post-forward."""
        centerer = CausalMeanCenterer(hidden_size=4, decay=0.9)
        assert (centerer.ema_mean == 0.0).all()

        raw = torch.tensor([[2.0, 4.0, 6.0, 8.0], [4.0, 6.0, 8.0, 10.0]])
        mask = torch.tensor([True, True])

        # Step 0 forward uses pre-step ema (0.0)
        out0 = centerer(raw, mask)
        assert torch.equal(out0, raw)

        # Post-forward EMA update
        centerer.step_ema(raw, mask)
        expected_ema = 0.1 * torch.tensor([3.0, 5.0, 7.0, 9.0])
        assert torch.allclose(centerer.ema_mean, expected_ema, atol=1e-5)

        # Inactive tokens produce exact 0.0
        mask_inactive = torch.tensor([False, False])
        out_inactive = centerer(raw, mask_inactive)
        assert (out_inactive == 0.0).all()


class TestFreezeAndCutoff:
    """Task 1.3: Trainable stage freeze controller and L0..cutoff-1 zero-activation cutoff."""

    def test_freeze_controller_stages(self) -> None:
        """Verify requires_grad states across fill, wave1_polish, and wave2_4_cpt."""
        model = IsomorphicKimiK31BlockAttnResModel(
            hidden_size=32,
            num_layers=4,
            cutoff_layer=2,
            prm_mount_layers=(2, 3),
            total_banks=4,
        )

        active_banks = [0, 2]

        # Stage 1: fill
        configure_prm_v6_trainable_stage(model, "fill", active_bank_ids=active_banks)
        # Backbone frozen
        assert not model.layers[0].self_attention.weight.requires_grad
        assert not model.layers[0].mlp[0].weight.requires_grad
        assert not model.layers[2].self_attention.weight.requires_grad
        # Active banks trainable, non-active frozen
        assert model.shared_memory_table.banks[0].u.requires_grad
        assert not model.shared_memory_table.banks[1].u.requires_grad
        assert model.shared_memory_table.banks[2].u.requires_grad
        assert not model.shared_memory_table.banks[3].u.requires_grad
        # Reader trainable
        assert model.layers[2].prm_module.reader.q_proj.weight.requires_grad

        # Stage 2: wave1_polish
        configure_prm_v6_trainable_stage(model, "wave1_polish", active_bank_ids=active_banks)
        # Mounted pre_attn unfreezes on mounted layers (2, 3)
        assert model.layers[2].self_attention.weight.requires_grad
        assert model.layers[3].self_attention.weight.requires_grad
        # Non-mounted layer 0 pre_attn stays frozen!
        assert not model.layers[0].self_attention.weight.requires_grad
        # All MLP/MoE stay frozen
        assert not model.layers[2].mlp[0].weight.requires_grad

        # Stage 3: wave2_4_cpt
        configure_prm_v6_trainable_stage(model, "wave2_4_cpt", active_bank_ids=active_banks)
        # pre_attn permanently frozen again
        assert not model.layers[2].self_attention.weight.requires_grad
        assert not model.layers[3].self_attention.weight.requires_grad
        assert model.shared_memory_table.banks[0].u.requires_grad

    def test_frozen_parameters_sha256_zero_drift(self) -> None:
        """Assert all frozen parameters have identical SHA-256 before and after optimization step."""
        model = IsomorphicKimiK31BlockAttnResModel(
            hidden_size=32,
            num_layers=4,
            cutoff_layer=2,
            prm_mount_layers=(2, 3),
            total_banks=4,
        )
        # Initialize non-zero memory for active bank to get non-zero gradients
        model.shared_memory_table.banks[0].v.data.normal_(0.0, 1.0)

        configure_prm_v6_trainable_stage(model, "fill", active_bank_ids=[0])
        hashes_before = compute_model_frozen_params_sha256(model)

        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)

        x = torch.randn(2, 32)
        active_banks = torch.tensor([[0, 0], [0, 0]])
        mask = torch.tensor([True, True])

        out = model(x, active_banks, mask, use_cutoff=True)
        loss = (out**2).sum()
        loss.backward()
        optimizer.step()

        hashes_after = compute_model_frozen_params_sha256(model)

        assert hashes_before == hashes_after, "Frozen parameters suffered numerical drift!"

    def test_cutoff_gradient_and_activation_equivalence(self) -> None:
        """Prove L0..cutoff-1 cutoff produces identical trainable gradients to full-graph autograd."""
        torch.manual_seed(123)
        model_full = IsomorphicKimiK31BlockAttnResModel(
            hidden_size=32,
            num_layers=4,
            cutoff_layer=2,
            prm_mount_layers=(2, 3),
            total_banks=4,
        )
        model_full.shared_memory_table.banks[0].v.data.normal_(0.0, 1.0)
        configure_prm_v6_trainable_stage(model_full, "fill", active_bank_ids=[0])

        model_cutoff = IsomorphicKimiK31BlockAttnResModel(
            hidden_size=32,
            num_layers=4,
            cutoff_layer=2,
            prm_mount_layers=(2, 3),
            total_banks=4,
        )
        model_cutoff.load_state_dict(model_full.state_dict())
        configure_prm_v6_trainable_stage(model_cutoff, "fill", active_bank_ids=[0])

        x = torch.randn(2, 32)
        active_banks = torch.tensor([[0, 0], [0, 0]])
        mask = torch.tensor([True, True])

        # Run full autograd graph
        out_full = model_full(x, active_banks, mask, use_cutoff=False)
        loss_full = (out_full**2).sum()
        loss_full.backward()

        # Run with L0..L1 cutoff
        out_cutoff = model_cutoff(x, active_banks, mask, use_cutoff=True)
        loss_cutoff = (out_cutoff**2).sum()
        loss_cutoff.backward()

        # Outputs must match
        assert torch.allclose(out_full, out_cutoff, atol=1e-5)

        # Gradients of all trainable parameters must be elementwise identical
        trainable_full = {n: p.grad for n, p in model_full.named_parameters() if p.requires_grad}
        trainable_cutoff = {n: p.grad for n, p in model_cutoff.named_parameters() if p.requires_grad}

        assert len(trainable_full) > 0
        for name in trainable_full:
            g_full = trainable_full[name]
            g_cut = trainable_cutoff[name]
            assert g_full is not None and g_cut is not None
            max_diff = (g_full - g_cut).abs().max().item()
            assert max_diff < 1e-6, f"Gradient mismatch on {name}: {max_diff}"


class TestSharding:
    """Task 1.4: Two-level active wave sharder and host ownership tests."""

    def test_snake_pair_banks(self) -> None:
        """Level 1 Snake-pairing distributes 64 banks to 4 nodes with balanced frequencies."""
        active_banks = list(range(64))
        # Simulated Zipf frequencies
        frequencies = [1.0 / (i + 1) for i in range(64)]

        node_banks = snake_pair_banks(active_banks, bank_frequencies=frequencies, num_nodes=4)

        assert len(node_banks) == 4
        all_assigned = []
        node_freq_sums = []
        for n in range(4):
            assert len(node_banks[n]) == 16
            all_assigned.extend(node_banks[n])
            # Compute total frequency for node n
            total_freq = sum(frequencies[b] for b in node_banks[n])
            node_freq_sums.append(total_freq)

        # All 64 banks assigned uniquely
        assert sorted(all_assigned) == list(range(64))

        # Balanced hot+cold traffic: proves massive skew reduction vs sequential placement
        max_f = max(node_freq_sums)
        min_f = min(node_freq_sums)
        assert max_f / min_f < 1.75, f"Imbalanced frequency sums: {node_freq_sums}"
        sequential_ratio = sum(frequencies[:16]) / sum(frequencies[48:64])
        assert (
            max_f / min_f
        ) < 0.25 * sequential_ratio, f"Expected >4x better balance than sequential: {sequential_ratio}"

    def test_intra_node_striping_zero_hotspot_skew(self) -> None:
        """Level 2 striping: 100% tokens hitting a single hot bank has equal rank slot counts."""
        tp_size = 8
        node_banks = list(range(16))
        slots_per_bank = 64
        hidden_size = 32

        unsharded_table = PeerSwiGLUMemoryTable(
            total_banks=16,
            slots_per_bank=slots_per_bank,
            hidden_size=hidden_size,
        )
        # Give non-zero values
        for b in range(16):
            unsharded_table.banks[b].v.data.normal_(0.0, 1.0)

        sharder = IntraNodeBankSharder(
            node_banks=node_banks,
            slots_per_bank=slots_per_bank,
            hidden_size=hidden_size,
            tp_size=tp_size,
        )
        sharder.load_from_unsharded(unsharded_table)

        # Construct batch where 100% of tokens hit the SAME single hot bank (Bank 3)
        batch_size = 10
        k = 64  # 64 slot activations
        x = torch.randn(batch_size, hidden_size)

        bank_ids = torch.full((batch_size, k), 3, dtype=torch.long)
        # All 64 slots in bank 3 activated
        local_slot_ids = torch.arange(k, dtype=torch.long).unsqueeze(0).expand(batch_size, k)
        slot_weights = F.softmax(torch.randn(batch_size, k), dim=-1)

        # 1. Unsharded reference
        ref_out = unsharded_table(x, bank_ids, local_slot_ids, slot_weights)

        # 2. Sharded multi-rank simulated execution
        sharded_out, slot_counts = sharder.forward_all_reduce(x, bank_ids, local_slot_ids, slot_weights)

        # Verify numerical equivalence
        assert torch.allclose(ref_out, sharded_out, atol=1e-5)

        # Verify zero hotspot skew: each rank processes exactly equal slots!
        # Deviation <= 1 slot per token
        for count in slot_counts:
            expected = batch_size * (k // tp_size)
            assert abs(count - expected) <= 1, f"Skew detected: {slot_counts} vs {expected}"

    def test_edp_host_ownership(self) -> None:
        """EDP=2 Host SparseAdamW half-ownership partition."""
        node_banks = list(range(16))

        owned_edp0 = get_edp_host_ownership(node_id=0, edp_rank=0, node_banks=node_banks)
        owned_edp1 = get_edp_host_ownership(node_id=0, edp_rank=1, node_banks=node_banks)

        assert len(owned_edp0) == 8
        assert len(owned_edp1) == 8
        assert sorted(owned_edp0 + owned_edp1) == list(range(16))
        assert set(owned_edp0).isdisjoint(set(owned_edp1))


def _model_with_dsa_indexer() -> IsomorphicKimiK31BlockAttnResModel:
    """The isomorphic model with a DSA Indexer under self_attention on every layer, as on the real MLA."""
    model = IsomorphicKimiK31BlockAttnResModel(
        hidden_size=32, num_layers=4, cutoff_layer=2, prm_mount_layers=(2, 3), total_banks=4
    )
    for layer in model.layers:
        layer.self_attention.indexer = nn.Linear(32, 4)
    return model


def _trainable(model: nn.Module) -> set[str]:
    return {name for name, param in model.named_parameters() if param.requires_grad}


def _centerers(model: nn.Module) -> list[CausalMeanCenterer]:
    return [module for module in model.modules() if isinstance(module, CausalMeanCenterer)]


class TestSealedDenseFreezeContract:
    """Scheme A: Wave 1 seals pre_attn + Reader + EMA; Waves 2-4 train banks only; the DSA Indexer never trains."""

    def test_dsa_indexer_is_never_unfrozen_nor_sealed(self) -> None:
        model = _model_with_dsa_indexer()
        for stage in ALL_STAGES:
            configure_prm_v6_trainable_stage(model, stage, active_bank_ids=[0, 2])
            assert not any("indexer" in name for name in _trainable(model)), stage
        # the control: in Polish the rest of self_attention does unfreeze on the mounted layers
        configure_prm_v6_trainable_stage(model, "wave1_polish", active_bank_ids=[0, 2])
        assert "layers.2.self_attention.weight" in _trainable(model)
        assert not model.layers[2].self_attention.indexer.weight.requires_grad

        pre_attn = compute_pre_attn_sha256(model)
        sealed = compute_sealed_dense_sha256(model)
        assert "layers.2.self_attention.weight" in pre_attn
        assert not any("indexer" in name for name in (*pre_attn, *sealed))
        # the Indexer is outside the seal: changing it does not break the seal
        with torch.no_grad():
            model.layers[2].self_attention.indexer.weight.add_(1.0)
        assert compute_sealed_dense_sha256(model) == sealed

        assert freeze_and_cutoff.is_dsa_indexer_param_name("self_attention.indexer.proj.weight")
        assert not freeze_and_cutoff.is_dsa_indexer_param_name("self_attention.q_a_proj.weight")

    def test_stage_matrix_of_reader_ema_and_pre_attn(self) -> None:
        model = _model_with_dsa_indexer()
        expected = {  # stage -> (Reader trainable and EMA moving, pre_attn trainable)
            "fill": (True, False),
            "wave1_polish": (True, True),
            "wave1_opd": (False, True),
            "wave2_4_cpt": (False, False),
            "wave2_4_opd": (False, False),
        }
        assert set(expected) == set(ALL_STAGES)
        for stage, (reader_ema, pre_attn) in expected.items():
            # start from the opposite EMA state: the stage must set it, not inherit it
            for centerer in _centerers(model):
                centerer.freeze_ema = reader_ema
            configure_prm_v6_trainable_stage(model, stage, active_bank_ids=[0, 2])
            trainable = _trainable(model)
            for layer_idx in (2, 3):
                for param in READER_PARAMS:
                    assert (f"layers.{layer_idx}.prm_module.reader.{param}" in trainable) == reader_ema, stage
                assert (f"layers.{layer_idx}.self_attention.weight" in trainable) == pre_attn, stage
                assert (f"layers.{layer_idx}.input_layernorm.weight" in trainable) == pre_attn, stage
            assert all(centerer.freeze_ema == (not reader_ema) for centerer in _centerers(model)), stage
            assert {name for name in trainable if ".banks." in name} == {
                f"shared_memory_table.banks.{bank_id}.{part}" for bank_id in (0, 2) for part in "uv"
            }, stage
            assert "layers.0.self_attention.weight" not in trainable

        # the legacy flag changes nothing: the Reader is frozen in OPD either way
        for flag in (False, True):
            configure_prm_v6_trainable_stage(model, "wave1_opd", active_bank_ids=[0], freeze_mem_dense_opd=flag)
            assert not any(".reader." in name for name in _trainable(model))

    @pytest.mark.parametrize("stage", ["wave2_4_cpt", "wave2_4_opd"])
    def test_wave2_4_training_step_leaves_the_sealed_dense_state_bit_exact(self, stage: str) -> None:
        torch.manual_seed(7)
        model = _model_with_dsa_indexer()
        model.train()
        for bank in model.shared_memory_table.banks:
            bank.v.data.normal_(0.0, 1.0)
        sealed = compute_sealed_dense_sha256(model)

        configure_prm_v6_trainable_stage(model, stage, active_bank_ids=[0])
        bank_before = model.shared_memory_table.banks[0].v.detach().clone()
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
        active_banks = torch.zeros(2, 2, dtype=torch.long)
        mask = torch.tensor([True, True])
        out = model(torch.randn(2, 32), active_banks, mask, use_cutoff=True)
        (out**2).sum().backward()
        optimizer.step()
        for centerer in _centerers(model):
            centerer.step_ema(torch.randn(5, 32), torch.ones(5, dtype=torch.bool))

        assert not torch.equal(model.shared_memory_table.banks[0].v, bank_before)  # the wave's bank did train
        assert compute_sealed_dense_sha256(model) == sealed

    def test_fill_moves_the_ema_so_the_seal_is_not_vacuous(self) -> None:
        model = _model_with_dsa_indexer()
        model.train()
        sealed = compute_sealed_dense_sha256(model)
        configure_prm_v6_trainable_stage(model, "fill", active_bank_ids=[0])
        model.layers[2].prm_module.centerer.step_ema(torch.ones(5, 32), torch.ones(5, dtype=torch.bool))
        drifted = compute_sealed_dense_sha256(model)
        assert {name for name in sealed if sealed[name] != drifted[name]} == {"layers.2.prm_module.centerer.ema_mean"}

    def test_sealed_dense_sha256_covers_pre_attn_reader_and_ema(self) -> None:
        model = _model_with_dsa_indexer()
        sealed = compute_sealed_dense_sha256(model)
        expected_names = set()
        for layer_idx in (2, 3):
            expected_names |= {f"layers.{layer_idx}.{child}.weight" for child in ("self_attention", "input_layernorm")}
            expected_names |= {f"layers.{layer_idx}.prm_module.reader.{param}" for param in READER_PARAMS}
            expected_names.add(f"layers.{layer_idx}.prm_module.centerer.ema_mean")
        assert set(sealed) == expected_names
        assert list(sealed) == sorted(sealed)
        assert all(len(digest) == 64 for digest in sealed.values())
        pre_attn = compute_pre_attn_sha256(model)
        assert {name: sealed[name] for name in pre_attn} == pre_attn
        assert compute_sealed_dense_sha256(model, mount_layers=[3]).keys() == {n for n in sealed if ".3." in n}

        # every sealed tensor is really hashed: tampering with one changes exactly its digest
        reader, centerer = model.layers[3].prm_module.reader, model.layers[3].prm_module.centerer
        tampered = {
            "layers.3.prm_module.reader.k1": reader.k1,
            "layers.3.prm_module.reader.gamma": reader.gamma,
            "layers.3.prm_module.reader.q_ln.weight": reader.q_ln.weight,
            "layers.3.prm_module.centerer.ema_mean": centerer.ema_mean,
            "layers.3.self_attention.weight": model.layers[3].self_attention.weight,
        }
        for name, tensor in tampered.items():
            original = tensor.detach().clone()
            with torch.no_grad():
                tensor.add_(0.5)
            current = compute_sealed_dense_sha256(model)
            assert {key for key in sealed if sealed[key] != current[key]} == {name}
            with torch.no_grad():
                tensor.copy_(original)
        assert compute_sealed_dense_sha256(model) == sealed

        # one normalizer, shared with the manifest side: a map and its digest are the same seal
        assert freeze_and_cutoff.normalize_sealed_dense_sha256 is quant_int4_g32.normalize_sealed_dense_sha256
        digest = normalize_sealed_dense_sha256(sealed)
        assert digest == normalize_sealed_dense_sha256(dict(reversed(sealed.items())))
        assert digest == normalize_sealed_dense_sha256(digest.upper())
        assert normalize_sealed_dense_sha256(None) is None and normalize_sealed_dense_sha256({}) is None
        with pytest.raises(ValueError, match="sealed_dense_sha256"):
            normalize_sealed_dense_sha256("not-a-digest")

    def test_sealing_a_model_without_mounted_layers_is_an_error(self) -> None:
        model = IsomorphicKimiK31BlockAttnResModel(hidden_size=32, num_layers=2, cutoff_layer=1, prm_mount_layers=())
        with pytest.raises(ValueError, match="No PRM-mounted transformer layer"):
            compute_sealed_dense_sha256(model)


EXPORT_HIDDEN = 32
EXPORT_SLOTS = 6
EXPORT_LAYERS = [27, 31]
SEAL_A = {"layers.27.prm_module.reader.k1": "ab" * 32, "layers.27.prm_module.centerer.ema_mean": "cd" * 32}
SEAL_B = {"layers.27.prm_module.reader.k1": "ab" * 32, "layers.27.prm_module.centerer.ema_mean": "ef" * 32}


def _well_conditioned_weights(seed: int) -> torch.Tensor:
    """Uniform weights: about 23 dB after int4_sym_g32, well above the 19.5 dB gate. Slots 0 and 1 are untrained."""
    generator = torch.Generator().manual_seed(seed)
    weights = torch.rand(EXPORT_SLOTS, 2 * EXPORT_HIDDEN, generator=generator) * 2.0 - 1.0
    weights[:2] = 0.0
    return weights


def _outlier_weights() -> torch.Tensor:
    """One 8.0 per 32-wide group forces a scale of 8/7, so every 0.5 around it rounds to 0: about 10 dB."""
    weights = torch.full((EXPORT_SLOTS, 2 * EXPORT_HIDDEN), 0.5)
    weights[:, ::32] = 8.0
    return weights


def _export(output_dir, wave_id: int, bank_ids: list[int], weights=None, **kwargs):
    if weights is None:
        weights = {
            (layer_idx, bank_id): _well_conditioned_weights(1000 * wave_id + 10 * layer_idx + bank_id)
            for layer_idx in EXPORT_LAYERS
            for bank_id in bank_ids
        }
    return export_prm_manifest_and_archive(
        output_dir=str(output_dir),
        wave_id=wave_id,
        hidden_size=EXPORT_HIDDEN,
        bank_weights=weights,
        active_bank_ids=bank_ids,
        mount_layers=EXPORT_LAYERS,
        pkm_grid_size=2,
        pkm_heads=2,
        total_banks=8,
        **kwargs,
    )


def _read_json(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _edit_manifest(wave_dir, edit) -> None:
    path = os.path.join(str(wave_dir), "prm_manifest.json")
    manifest = _read_json(path)
    edit(manifest)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)


class TestExportSqnrGate:
    """Task 6.1: the export refuses to sign a manifest below SQNR 19.5 dB and records the seal it was trained on."""

    def test_passing_export_records_sqnr_and_sealed_dense_seal(self, tmp_path) -> None:
        manifest_path, manifest = _export(tmp_path / "wave1", 1, [0, 1], sealed_dense_sha256=SEAL_A)
        assert _read_json(manifest_path) == manifest
        assert manifest["sealed_dense_sha256"] == SEAL_A and manifest["pre_attn_sha256"] is None

        summary = manifest["sqnr_summary"]
        assert summary["min_sqnr_db_threshold"] == 19.5 and summary["verified"] is True
        assert set(summary["per_layer_sqnr_db"]) == {"27", "31"}
        assert all(sqnr_db >= 19.5 for sqnr_db in summary["per_layer_sqnr_db"].values())
        assert summary["min_layer_sqnr_db"] == min(summary["per_layer_sqnr_db"].values())
        assert summary["global_mean_sqnr_db"] >= 19.5
        # the two all-zero slots of every shard are left out
        trained_slots = EXPORT_SLOTS - 2
        assert summary["per_layer_nonzero_slots"] == {"27": 2 * trained_slots, "31": 2 * trained_slots}
        assert summary["nonzero_slots"] == 4 * trained_slots
        for shard in manifest["shards"]:
            assert shard["nonzero_slots"] == trained_slots and shard["sqnr_db"] >= 19.5

    def test_all_zero_export_has_no_sqnr_and_passes(self, tmp_path) -> None:
        weights = {(layer_idx, 0): torch.zeros(EXPORT_SLOTS, 2 * EXPORT_HIDDEN) for layer_idx in EXPORT_LAYERS}
        _, manifest = _export(tmp_path / "zero", 1, [0], weights=weights)
        summary = manifest["sqnr_summary"]
        assert summary["nonzero_slots"] == 0
        assert summary["global_mean_sqnr_db"] is None and summary["min_layer_sqnr_db"] is None
        assert summary["per_layer_sqnr_db"] == {"27": None, "31": None}
        assert all(shard["sqnr_db"] is None and shard["nonzero_slots"] == 0 for shard in manifest["shards"])

    def test_outlier_layer_below_gate_writes_no_manifest(self, tmp_path) -> None:
        wave_dir = tmp_path / "wave1"
        manifest_path, _ = _export(wave_dir, 1, [0])  # an earlier, valid export of the same directory
        assert os.path.isfile(manifest_path)

        # layer 27 stays well conditioned; only layer 31 carries the outliers
        weights = {(27, 0): _well_conditioned_weights(1), (31, 0): _outlier_weights()}
        with pytest.raises(ValueError, match=r"below the SQNR gate of 19.5 dB.*'31'"):
            _export(wave_dir, 1, [0], weights=weights)
        assert not os.path.exists(manifest_path)  # the stale manifest is gone too: the directory is no archive
        assert not os.path.exists(manifest_path + ".partial")

        # the gate is configurable, and can be turned off without losing the record
        _, manifest = _export(wave_dir, 1, [0], weights=weights, min_sqnr_db=5.0)
        assert manifest["sqnr_summary"]["min_sqnr_db_threshold"] == 5.0
        assert 5.0 <= manifest["sqnr_summary"]["per_layer_sqnr_db"]["31"] < 19.5
        assert manifest["sqnr_summary"]["min_layer_sqnr_db"] == manifest["sqnr_summary"]["per_layer_sqnr_db"]["31"]
        _, manifest = _export(wave_dir, 1, [0], weights=weights, verify_sqnr=False)
        assert manifest["sqnr_summary"]["verified"] is False
        assert manifest["sqnr_summary"]["per_layer_sqnr_db"]["31"] < 19.5

    def test_pre_attn_only_seal_is_mapped_and_both_seals_are_validated(self, tmp_path) -> None:
        _, manifest = _export(tmp_path / "old_style", 1, [0], pre_attn_sha256=SEAL_A)
        assert manifest["pre_attn_sha256"] == SEAL_A and manifest["sealed_dense_sha256"] == SEAL_A
        _, manifest = _export(tmp_path / "both", 1, [0], pre_attn_sha256="12" * 32, sealed_dense_sha256=SEAL_A)
        assert manifest["pre_attn_sha256"] == "12" * 32 and manifest["sealed_dense_sha256"] == SEAL_A
        _, manifest = _export(tmp_path / "unsealed", 1, [0])
        assert manifest["pre_attn_sha256"] is None and manifest["sealed_dense_sha256"] is None

        for bad in ({"pre_attn_sha256": "xyz"}, {"sealed_dense_sha256": {"name": "xyz"}}):
            with pytest.raises(ValueError, match="not a SHA-256 hex digest"):
                _export(tmp_path / "malformed", 1, [0], **bad)
        assert not os.path.exists(tmp_path / "malformed")


def _export_four_waves(root, seals=(SEAL_A, SEAL_A, SEAL_A, SEAL_A)) -> list[str]:
    wave_dirs = []
    for wave_id, seal in zip((1, 2, 3, 4), seals, strict=True):
        wave_dir = root / f"wave{wave_id}"
        _export(wave_dir, wave_id, [2 * (wave_id - 1), 2 * (wave_id - 1) + 1], sealed_dense_sha256=seal)
        wave_dirs.append(str(wave_dir))
    return wave_dirs


class TestStage5MergeAuthority:
    """Task 7.1: merge_wave_int4_archives and its CLI are the one Stage 5 merge, strict on the sealed dense state."""

    def test_merge_checks_sealed_dense_seal_before_copying(self, tmp_path) -> None:
        wave_dirs = _export_four_waves(tmp_path)
        out_dir = tmp_path / "merged"
        manifest_path, merged = merge_wave_int4_archives(wave_dirs, str(out_dir), expected_sealed_dense_sha256=SEAL_A)
        assert _read_json(manifest_path) == merged
        assert merged["sealed_dense_sha256"] == SEAL_A and merged["covers_all_banks"] is True
        assert len(merged["shards"]) == 16 and all(len(shard["sha256"]) == 64 for shard in merged["shards"])
        summary = merged["sqnr_summary"]
        assert summary["verified"] is True and summary["waves_without_sqnr"] == []
        assert set(summary["per_wave"]) == {"1", "2", "3", "4"}
        assert summary["min_layer_sqnr_db"] == min(wave["min_layer_sqnr_db"] for wave in summary["per_wave"].values())
        assert summary["nonzero_slots"] == 16 * (EXPORT_SLOTS - 2) and summary["global_mean_sqnr_db"] >= 19.5

        # the digest of the map, or no expectation at all, is the same seal
        digest = normalize_sealed_dense_sha256(SEAL_A)
        _, by_digest = merge_wave_int4_archives(
            wave_dirs, str(tmp_path / "by_digest"), expected_sealed_dense_sha256=digest
        )
        assert by_digest["sealed_dense_sha256"] == digest
        _, implied = merge_wave_int4_archives(wave_dirs, str(tmp_path / "implied"))
        assert implied["sealed_dense_sha256"] == SEAL_A

        with pytest.raises(ValueError, match="different sealed dense state"):
            merge_wave_int4_archives(wave_dirs, str(tmp_path / "wrong"), expected_sealed_dense_sha256=SEAL_B)
        assert not os.path.exists(tmp_path / "wrong")

    def test_merge_rejects_a_drifted_or_unsealed_wave(self, tmp_path) -> None:
        drifted = _export_four_waves(tmp_path / "drifted", seals=(SEAL_A, SEAL_A, SEAL_B, SEAL_A))
        for expected in (None, SEAL_A):
            with pytest.raises(ValueError, match="different sealed dense state"):
                merge_wave_int4_archives(drifted, str(tmp_path / "out"), expected_sealed_dense_sha256=expected)
        with pytest.raises(ValueError, match="different sealed dense state"):
            merge_wave_int4_archives(drifted, str(tmp_path / "out"), require_pre_attn_seal=False)

        unsealed = _export_four_waves(tmp_path / "unsealed", seals=(SEAL_A, None, SEAL_A, SEAL_A))
        with pytest.raises(ValueError, match="records no sealed dense state"):
            merge_wave_int4_archives(unsealed, str(tmp_path / "out"))
        with pytest.raises(ValueError, match="records no sealed dense state"):
            merge_wave_int4_archives(
                unsealed, str(tmp_path / "out"), expected_sealed_dense_sha256=SEAL_A, require_pre_attn_seal=False
            )
        assert not os.path.exists(tmp_path / "out")
        _, merged = merge_wave_int4_archives(unsealed, str(tmp_path / "opt_out"), require_pre_attn_seal=False)
        assert merged["sealed_dense_sha256"] == SEAL_A

    def test_merge_accepts_a_manifest_from_before_the_sealed_dense_key(self, tmp_path) -> None:
        wave_dirs = _export_four_waves(tmp_path)

        def to_old_manifest(manifest: dict) -> None:
            manifest["pre_attn_sha256"] = manifest.pop("sealed_dense_sha256")
            del manifest["sqnr_summary"]

        _edit_manifest(wave_dirs[1], to_old_manifest)
        # mixed: wave 2 names a pre_attn seal, the others do not -> the pre_attn seal cannot be shown to be shared
        with pytest.raises(ValueError, match="records no sealed pre_attn"):
            merge_wave_int4_archives(wave_dirs, str(tmp_path / "mixed"), expected_sealed_dense_sha256=SEAL_A)
        for wave_dir in (wave_dirs[0], wave_dirs[2], wave_dirs[3]):
            _edit_manifest(wave_dir, to_old_manifest)
        _, merged = merge_wave_int4_archives(wave_dirs, str(tmp_path / "old"), expected_sealed_dense_sha256=SEAL_A)
        assert merged["sealed_dense_sha256"] == SEAL_A and merged["pre_attn_sha256"] == SEAL_A
        assert merged["sqnr_summary"]["waves_without_sqnr"] == [1, 2, 3, 4]
        assert merged["sqnr_summary"]["verified"] is False and merged["sqnr_summary"]["min_layer_sqnr_db"] is None

    def test_cli_merges_and_prints_the_report(self, tmp_path, capsys) -> None:
        wave_dirs = _export_four_waves(tmp_path)
        seal_file = tmp_path / "sealed_pre_attn_sha256.json"
        seal_file.write_text(json.dumps({"wave_id": 1, "sha256": SEAL_A}), encoding="utf-8")
        report_path = tmp_path / "reports" / "merge.json"

        exit_code = merge_waves.main(
            [
                "--wave-dirs",
                *reversed(wave_dirs),
                "--output-dir",
                str(tmp_path / "merged"),
                "--sealed-dense-sha256",
                str(seal_file),
                "--json-report",
                str(report_path),
            ]
        )
        assert exit_code == 0
        report = json.loads(capsys.readouterr().out)
        assert report == _read_json(report_path)
        assert report["status"] == "merged" and report["wave_ids"] == [1, 2, 3, 4]
        assert report["num_shards"] == 16 and report["covers_all_banks"] is True
        assert report["sealed_dense_sha256"] == normalize_sealed_dense_sha256(SEAL_A)
        assert report["sqnr_summary"]["min_layer_sqnr_db"] >= 19.5 and "per_wave" not in report["sqnr_summary"]
        manifest_path = tmp_path / "merged" / "prm_manifest.json"
        assert report["manifest_path"] == str(manifest_path)
        assert report["manifest_sha256"] == quant_int4_g32._sha256_file(str(manifest_path))

        # a bare map file and a hex digest name the same seal
        seal_file.write_text(json.dumps(SEAL_A), encoding="utf-8")
        for index, seal_arg in enumerate((str(seal_file), normalize_sealed_dense_sha256(SEAL_A).upper())):
            args = ["--wave-dirs", *wave_dirs, "--output-dir", str(tmp_path / f"again{index}")]
            assert merge_waves.main([*args, "--sealed-dense-sha256", seal_arg]) == 0
        capsys.readouterr()

    def test_cli_rejects_mismatch_and_missing_seal_with_nonzero_exit(self, tmp_path, capsys) -> None:
        wave_dirs = _export_four_waves(tmp_path / "ok")
        out_dir = tmp_path / "out"
        report_path = tmp_path / "rejected.json"
        base = ["--wave-dirs", *wave_dirs, "--output-dir", str(out_dir), "--json-report", str(report_path)]

        assert merge_waves.main([*base, "--sealed-dense-sha256", normalize_sealed_dense_sha256(SEAL_B)]) == 1
        captured = capsys.readouterr()
        assert captured.out == "" and "different sealed dense state" in captured.err
        assert _read_json(report_path)["status"] == "rejected"
        assert "different sealed dense state" in _read_json(report_path)["error"]
        assert not out_dir.exists()

        assert merge_waves.main([*base, "--sealed-dense-sha256", str(tmp_path / "no_such_seal.json")]) == 1
        assert "neither a SHA-256 hex digest nor an existing file" in capsys.readouterr().err
        empty_seal = tmp_path / "empty_seal.json"
        empty_seal.write_text(json.dumps({"wave_id": 1, "sha256": {}}), encoding="utf-8")
        assert merge_waves.main([*base, "--sealed-dense-sha256", str(empty_seal)]) == 1
        assert "empty seal" in capsys.readouterr().err

        # one wave drifted, one wave unsealed, one wave directory missing: all rejected, nothing merged
        drifted = _export_four_waves(tmp_path / "drifted", seals=(SEAL_A, SEAL_B, SEAL_A, SEAL_A))
        unsealed = _export_four_waves(tmp_path / "unsealed", seals=(SEAL_A, SEAL_A, SEAL_A, None))
        for dirs, reason in (
            (drifted, "different sealed dense state"),
            (unsealed, "records no sealed dense state"),
            ([*wave_dirs[:3], str(tmp_path / "wave9")], "Wave manifest not found"),
        ):
            assert merge_waves.main(["--wave-dirs", *dirs, "--output-dir", str(out_dir)]) == 1
            assert reason in capsys.readouterr().err
        assert not out_dir.exists()

        # --allow-unsealed lets the unsealed wave through, never the drifted one
        assert merge_waves.main(["--wave-dirs", *unsealed, "--output-dir", str(out_dir), "--allow-unsealed"]) == 0
        assert json.loads(capsys.readouterr().out)["sealed_dense_sha256"] == normalize_sealed_dense_sha256(SEAL_A)
        drift_args = ["--wave-dirs", *drifted, "--output-dir", str(tmp_path / "drift_out"), "--allow-unsealed"]
        assert merge_waves.main(drift_args) == 1
        capsys.readouterr()
