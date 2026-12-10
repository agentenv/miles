import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class Hyb13Router(nn.Module):
    """Deterministic Stage-1 Hyb1+3 semantic router.

    Combines token IDF weighting, SoftWhite covariance projection, and Sinkhorn-Knopp
    balanced bank clustering. Performs causal per-turn routing over content tokens while
    guaranteeing that system prefix tokens bypass PRM entirely and appending future turns
    never alters historical turns' bank allocations.
    """

    def __init__(
        self,
        hidden_size: int,
        total_banks: int = 256,
        top_m: int = 4,
        turn_window: int = 2048,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.total_banks = total_banks
        self.top_m = top_m
        self.turn_window = turn_window
        self.eps = eps

        # Whitening buffers: mean and whitening transformation matrix
        self.register_buffer("softwhite_mean", torch.zeros(hidden_size, dtype=torch.float32))
        self.register_buffer("softwhite_proj", torch.eye(hidden_size, dtype=torch.float32))

        # Balanced cluster centroids and calibrated log-priors
        self.register_buffer("centroids", torch.zeros(total_banks, hidden_size, dtype=torch.float32))
        self.register_buffer("log_priors", torch.zeros(total_banks, dtype=torch.float32))

        # Optional token IDF weights buffer
        self.register_buffer("idf_weights", torch.empty(0, dtype=torch.float32))

    def fit(
        self,
        hidden_states_list: Sequence[torch.Tensor],
        turn_boundaries_list: Sequence[Sequence[tuple[int, ...]]],
        token_ids_list: Sequence[torch.Tensor] | None = None,
        vocab_size: int | None = None,
        system_prefix_lens: Sequence[int] | None = None,
        num_iters: int = 20,
        sinkhorn_iters: int = 10,
        tau: float = 0.1,
        seed: int = 42,
    ) -> None:
        """Fit IDF weights, SoftWhite projection, and Sinkhorn-Knopp balanced centroids."""
        torch.manual_seed(seed)
        device = self.centroids.device

        # 1. Fit token IDF weights if token IDs are supplied
        if token_ids_list is not None and vocab_size is not None:
            doc_freq = torch.zeros(vocab_size, dtype=torch.float32, device=device)
            total_docs = len(token_ids_list)
            for token_ids in token_ids_list:
                unique_tokens = torch.unique(token_ids.to(device))
                valid_tokens = unique_tokens[(unique_tokens >= 0) & (unique_tokens < vocab_size)]
                doc_freq[valid_tokens] += 1.0
            idf = torch.log((float(total_docs) + 1.0) / (doc_freq + 1.0)) + 1.0
            self.idf_weights = idf

        # 2. Pool turn representations across valid content windows
        pooled_turns: list[torch.Tensor] = []
        for seq_idx, (hidden_states, turn_boundaries) in enumerate(
            zip(hidden_states_list, turn_boundaries_list, strict=False)
        ):
            sys_len = 0 if system_prefix_lens is None else system_prefix_lens[seq_idx]
            token_ids = None if token_ids_list is None else token_ids_list[seq_idx]
            hs_f32 = hidden_states.to(dtype=torch.float32, device=device)

            for span in turn_boundaries:
                turn_start, turn_end = span[0], span[1]
                anchor_end = span[2] if len(span) > 2 else turn_end
                content_start = max(sys_len, turn_start)
                content_end = anchor_end
                if content_end <= content_start:
                    continue

                pool_start = max(content_start, content_end - self.turn_window)
                span_hs = hs_f32[pool_start:content_end]

                if token_ids is not None and self.idf_weights.numel() > 0:
                    span_tokens = token_ids[pool_start:content_end].to(device)
                    weights = self.idf_weights[span_tokens].unsqueeze(-1)
                    weights = torch.clamp(weights, min=1e-5)
                    pooled = (span_hs * weights).sum(dim=0) / weights.sum(dim=0)
                else:
                    pooled = span_hs.mean(dim=0)

                pooled_turns.append(pooled)

        if not pooled_turns:
            raise ValueError("No valid content turns found to fit Hyb1+3 router.")

        h_matrix = torch.stack(pooled_turns, dim=0)  # [N, H]
        num_samples = h_matrix.shape[0]

        # 3. SoftWhite: Center and whiten covariance
        mean_vec = h_matrix.mean(dim=0)
        centered = h_matrix - mean_vec
        cov = torch.mm(centered.t(), centered) / float(max(1, num_samples - 1))
        cov = cov + torch.eye(self.hidden_size, device=device, dtype=torch.float32) * self.eps

        eigenvalues, eigenvectors = torch.linalg.eigh(cov)
        inv_sqrt_eigenvalues = torch.diag(1.0 / torch.sqrt(torch.clamp(eigenvalues, min=self.eps)))
        whitening_matrix = torch.mm(torch.mm(eigenvectors, inv_sqrt_eigenvalues), eigenvectors.t())

        whitened = torch.mm(centered, whitening_matrix.t())  # [N, H]

        # 4. Sinkhorn-Knopp balanced k-means clustering
        # Deterministically initialize centroids from whitened representations
        step = max(1, num_samples // self.total_banks)
        init_indices = [(i * step) % num_samples for i in range(self.total_banks)]
        centroids = whitened[init_indices].clone()
        centroids = F.normalize(centroids, p=2, dim=-1)

        target_col_sum = float(num_samples) / float(self.total_banks)
        for _ in range(num_iters):
            sim = torch.mm(whitened, centroids.t()) / max(tau, 1e-4)  # [N, M]
            sim_max, _ = sim.max(dim=-1, keepdim=True)
            p_matrix = torch.exp(sim - sim_max)

            # Sinkhorn balancing iterations
            for _ in range(sinkhorn_iters):
                row_sum = p_matrix.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                p_matrix = p_matrix / row_sum
                col_sum = p_matrix.sum(dim=0, keepdim=True).clamp(min=1e-8)
                p_matrix = p_matrix * (target_col_sum / col_sum)

            row_sum = p_matrix.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            p_matrix = p_matrix / row_sum

            # Update centroids with balanced soft assignments
            new_centroids = torch.mm(p_matrix.t(), whitened)
            centroids = F.normalize(new_centroids, p=2, dim=-1)

        # Calibrate log-priors
        empirical_counts = p_matrix.sum(dim=0).clamp(min=1e-6)
        log_priors = torch.log(empirical_counts / empirical_counts.sum())

        self.softwhite_mean.copy_(mean_vec)
        self.softwhite_proj.copy_(whitening_matrix)
        self.centroids.copy_(centroids)
        self.log_priors.copy_(log_priors)

    def route_turns(
        self,
        hidden_states: torch.Tensor,
        turn_boundaries: Sequence[tuple[int, ...]],
        token_ids: torch.Tensor | None = None,
        system_prefix_len: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute causal per-turn active bank allocations and token masks.

        Args:
            hidden_states: [seq_len, hidden_size] float or half tensor.
            turn_boundaries: list of (turn_start, turn_end) or (turn_start, turn_end, anchor_end).
            token_ids: optional [seq_len] token ID tensor for IDF weighting.
            system_prefix_len: tokens in [0, system_prefix_len) are forced inactive.

        Returns:
            turn_bank_ids: [num_turns, top_m] sorted ascending per turn.
            token_bank_ids: [seq_len, top_m] bank IDs per token.
            prm_active_mask: [seq_len] bool mask (False for system prefix tokens).
        """
        seq_len = hidden_states.shape[0]
        device = hidden_states.device
        num_turns = len(turn_boundaries)

        turn_bank_ids = torch.zeros(
            (num_turns, self.top_m), dtype=torch.long, device=device
        )
        token_bank_ids = torch.zeros(
            (seq_len, self.top_m), dtype=torch.long, device=device
        )
        prm_active_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)

        hs_f32 = hidden_states.to(dtype=torch.float32)

        for turn_idx, span in enumerate(turn_boundaries):
            turn_start = span[0]
            turn_end = span[1]
            anchor_end = span[2] if len(span) > 2 else turn_end

            content_start = max(system_prefix_len, turn_start)
            content_end = anchor_end

            if content_end <= content_start:
                # Turn lies entirely inside system/tool prefix; assign default dummy bank IDs
                dummy = torch.arange(self.top_m, dtype=torch.long, device=device)
                turn_bank_ids[turn_idx] = dummy
                continue

            # Pool only the last turn_window valid content tokens
            pool_start = max(content_start, content_end - self.turn_window)
            span_hs = hs_f32[pool_start:content_end]

            if token_ids is not None and self.idf_weights.numel() > 0:
                span_tokens = token_ids[pool_start:content_end].to(device)
                weights = self.idf_weights[span_tokens].unsqueeze(-1).clamp(min=1e-5)
                pooled = (span_hs * weights).sum(dim=0) / weights.sum(dim=0)
            else:
                pooled = span_hs.mean(dim=0)

            # SoftWhite centering and projection
            centered = pooled - self.softwhite_mean
            whitened = torch.matmul(self.softwhite_proj, centered)

            # Cosine similarity + calibrated log-priors
            scores = torch.matmul(self.centroids, whitened) + self.log_priors

            top_scores, top_indices = torch.topk(scores, k=min(self.top_m, self.total_banks))
            sorted_bank_ids, _ = torch.sort(top_indices)
            turn_bank_ids[turn_idx] = sorted_bank_ids

            # Mark tokens in this turn's valid content region as active
            token_valid_start = max(system_prefix_len, turn_start)
            token_valid_end = turn_end
            if token_valid_end > token_valid_start:
                prm_active_mask[token_valid_start:token_valid_end] = True
                token_bank_ids[token_valid_start:token_valid_end] = sorted_bank_ids

        # Enforce exact system + tool prefix PRM = OFF
        if system_prefix_len > 0:
            prm_active_mask[:system_prefix_len] = False
            token_bank_ids[:system_prefix_len] = 0

        return turn_bank_ids, token_bank_ids, prm_active_mask
