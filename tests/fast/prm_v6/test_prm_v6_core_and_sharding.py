import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from miles_plugins.models.kimi_k3.prm_v6 import (
    BankSlotTable,
    BlockAttnResCumulativeCap,
    CausalMeanCenterer,
    Hyb13Router,
    IntraNodeBankSharder,
    IsomorphicKimiK31BlockAttnResModel,
    PKMLookaheadReader,
    PRMV6Layer,
    PeerSwiGLUMemoryTable,
    apply_single_layer_softcap,
    compute_model_frozen_params_sha256,
    configure_prm_v6_trainable_stage,
    get_edp_host_ownership,
    snake_pair_banks,
)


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

        turn_banks_single, token_banks_single, _ = router.route_turns(
            hs_turn1, turns_single, system_prefix_len=0
        )

        # Now append Turn 2
        hs_turn2 = torch.randn(40, 64)
        hs_multi = torch.cat([hs_turn1, hs_turn2], dim=0)
        turns_multi = [(0, 30), (30, 70)]

        turn_banks_multi, token_banks_multi, _ = router.route_turns(
            hs_multi, turns_multi, system_prefix_len=0
        )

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
        for c in range(4):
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
            cum_prm_rms = torch.sqrt(torch.mean(block_cap.cum_prm ** 2, dim=-1) + 1e-6)
            cum_bb_rms = 0.50 * torch.sqrt(torch.mean(block_cap.cum_backbone ** 2, dim=-1) + 1e-6)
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
        loss = (out ** 2).sum()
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
        loss_full = (out_full ** 2).sum()
        loss_full.backward()

        # Run with L0..L1 cutoff
        out_cutoff = model_cutoff(x, active_banks, mask, use_cutoff=True)
        loss_cutoff = (out_cutoff ** 2).sum()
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
        assert (max_f / min_f) < 0.25 * sequential_ratio, f"Expected >4x better balance than sequential: {sequential_ratio}"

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
        sharded_out, slot_counts = sharder.forward_all_reduce(
            x, bank_ids, local_slot_ids, slot_weights
        )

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
