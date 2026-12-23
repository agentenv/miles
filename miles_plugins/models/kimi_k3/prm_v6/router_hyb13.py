import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# A fitted router must see many more content turns than it has banks, or Sinkhorn balancing has too few points per
# centroid and duplicates or degenerates them: fit_from_pooled_turns refuses fewer than this many turns per bank.
MIN_TURNS_PER_BANK = 16

# ``router_schema_version`` of the state dict below. Version 2: truncated power SoftWhite ``softwhite_proj
# [eff_dim, hidden]``, unit-sphere scoring, ``balance_bias`` (the Sinkhorn column dual) in place of ``log_priors``,
# banks ordered in NUM_WAVES semantic waves. The inference side loads the same schema.
ROUTER_SCHEMA_VERSION = 2
# Banks are trained in this many equal waves (``0..63 / 64..127 / 128..191 / 192..255`` for 256 banks).
NUM_WAVES = 4
# ``balance_bias`` is clamped to +-this, so it can re-rank banks of similar cosine but never override the cosine.
BALANCE_BIAS_CLAMP = 0.5
MIN_TAU = 1e-4


class InsufficientRouterTurnsError(ValueError):
    """Fewer pooled content turns than ``min_turns_per_bank * total_banks``: no router is fitted."""


def _spherical_kmeans_pp_init(points: torch.Tensor, num_clusters: int, generator: torch.Generator) -> torch.Tensor:
    """k-means++ seeding on the unit sphere: ``[num_clusters, D]`` rows of ``points`` ``[N, D]``, each drawn with
    probability proportional to its squared chordal distance ``2 * (1 - cos)`` to the nearest row already chosen.
    Every draw comes from ``generator`` (CPU), so the seeding depends on the seed and the points only, not on the
    global RNG or the order the corpus happened to be read in beyond the points themselves."""
    num_points = points.shape[0]
    chosen = [int(torch.randint(num_points, (1,), generator=generator))]
    min_dist = (1.0 - points @ points[chosen[0]]).clamp(min=0.0)
    for _ in range(1, num_clusters):
        cdf = min_dist.to(device="cpu", dtype=torch.float64).cumsum(dim=0)
        total = float(cdf[-1])
        if total > 0.0:
            target = torch.rand(1, generator=generator, dtype=torch.float64) * total
            index = min(int(torch.searchsorted(cdf, target, right=True)), num_points - 1)
        else:  # every point coincides with a chosen one (fewer distinct points than clusters)
            index = int(torch.randint(num_points, (1,), generator=generator))
        chosen.append(index)
        min_dist = torch.minimum(min_dist, (1.0 - points @ points[index]).clamp(min=0.0))
    return points[chosen].clone()


def _sinkhorn_log_col_potential(logits: torch.Tensor, sinkhorn_iters: int) -> torch.Tensor:
    """Log-domain Sinkhorn-Knopp over ``logits`` ``[N, K]``: the column dual potential ``log_v`` ``[K]`` of the plan
    ``softmax(logits + log_v, dim=1)`` whose rows sum to 1 and whose columns sum to ``N / K``. ``log_v`` is the
    accumulated log scaling of each column: negative for a column that attracts more than its share (hot), positive
    for a cold one. The log domain never exponentiates a raw logit, so no column can underflow to zero."""
    num_points, num_clusters = logits.shape
    log_target = math.log(num_points / num_clusters)
    log_v = torch.zeros(num_clusters, dtype=logits.dtype, device=logits.device)
    for _ in range(sinkhorn_iters):
        log_u = -torch.logsumexp(logits + log_v, dim=1)
        log_v = log_target - torch.logsumexp(logits + log_u.unsqueeze(1), dim=0)
    return log_v


def _balanced_spherical_kmeans(
    points: torch.Tensor,
    num_clusters: int,
    *,
    num_iters: int,
    sinkhorn_iters: int,
    tau: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sinkhorn-balanced spherical k-means over unit rows ``points`` ``[N, D]``: unit centroids ``[K, D]``."""
    centroids = F.normalize(_spherical_kmeans_pp_init(points, num_clusters, generator), p=2, dim=-1)
    for _ in range(num_iters):
        logits = (points @ centroids.t()) / tau  # both sides unit: within [-1 / tau, 1 / tau]
        plan = torch.softmax(logits + _sinkhorn_log_col_potential(logits, sinkhorn_iters), dim=1)
        updated = plan.t() @ points
        norms = updated.norm(dim=-1, keepdim=True)
        centroids = torch.where(norms > 1e-12, updated / norms.clamp(min=1e-12), centroids)
    return centroids


def _capacity_assignment(scores: torch.Tensor, capacity: int) -> list[int]:
    """Assign each row of ``scores`` ``[N, K]`` to one of K clusters holding exactly ``capacity`` rows each
    (``N == K * capacity``): rows in order of decreasing best-vs-worst margin take their best cluster with room."""
    scores = scores.to(device="cpu", dtype=torch.float64)
    num_rows, num_clusters = scores.shape
    if num_rows != num_clusters * capacity:
        raise ValueError(f"{num_rows} rows cannot fill {num_clusters} clusters of {capacity}")
    margin = scores.max(dim=1).values - scores.min(dim=1).values
    preferences = torch.argsort(scores, dim=1, descending=True, stable=True).tolist()
    room = [capacity] * num_clusters
    assignment = [0] * num_rows
    for row in torch.argsort(margin, descending=True, stable=True).tolist():
        cluster = next(c for c in preferences[row] if room[c] > 0)
        assignment[row] = cluster
        room[cluster] -= 1
    return assignment


def _semantic_wave_order(
    centroids: torch.Tensor,
    num_waves: int,
    *,
    num_iters: int,
    sinkhorn_iters: int,
    tau: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """The bank permutation ``[M]`` (new position -> old bank) that groups unit ``centroids`` ``[M, D]`` into
    ``num_waves`` semantically coherent runs of exactly ``M // num_waves`` banks: a balanced spherical k-means of
    the centroids themselves, then an exact-capacity assignment. Banks keep their relative order inside a wave."""
    wave_centroids = _balanced_spherical_kmeans(
        centroids, num_waves, num_iters=num_iters, sinkhorn_iters=sinkhorn_iters, tau=tau, generator=generator
    )
    logits = (centroids @ wave_centroids.t()) / tau
    scores = logits + _sinkhorn_log_col_potential(logits, sinkhorn_iters)
    wave_of_bank = _capacity_assignment(scores, centroids.shape[0] // num_waves)
    order = sorted(range(centroids.shape[0]), key=lambda bank: (wave_of_bank[bank], bank))
    return torch.tensor(order, dtype=torch.long, device=centroids.device)


class PooledTurns(NamedTuple):
    """The pooled content turns of one sequence: ``vectors`` ``[num_turns, hidden]`` float32, and per turn the
    number of PRM-active tokens ``route_turns`` marks for it (``active_tokens`` ``[num_turns]`` int64)."""

    vectors: torch.Tensor
    active_tokens: torch.Tensor


@dataclass(frozen=True)
class _DocSpan:
    """One packed document: tokens [start, end); its [System + Tools] prefix is [start, content_start)."""

    start: int
    end: int
    content_start: int


def _as_int_list(values: Sequence[int] | torch.Tensor) -> list[int]:
    if isinstance(values, torch.Tensor):
        return [int(v) for v in values.detach().cpu().view(-1).tolist()]
    return [int(v) for v in values]


def resolve_doc_spans(
    seq_len: int,
    system_prefix_len: int | Sequence[int] | torch.Tensor = 0,
    doc_boundaries: Sequence[tuple[int, int]] | None = None,
    cu_seqlens: Sequence[int] | torch.Tensor | None = None,
) -> list[_DocSpan] | None:
    """Resolve the documents packed into one sequence, or None for a single unpacked sequence.

    ``cu_seqlens`` is the Megatron PackedSeqParams layout ``[0, n0, n0 + n1, ...]``; ``doc_boundaries``
    lists ``(start, end)`` per document directly. ``system_prefix_len`` is one length applied to every
    document, or one length per document. Tokens outside every document (packing pad) stay inactive.
    """
    if doc_boundaries is not None and cu_seqlens is not None:
        raise ValueError("Pass doc_boundaries or cu_seqlens, not both")
    is_scalar_prefix = isinstance(system_prefix_len, int) or (
        isinstance(system_prefix_len, torch.Tensor) and system_prefix_len.dim() == 0
    )
    if doc_boundaries is None and cu_seqlens is None:
        if not is_scalar_prefix:
            raise ValueError("Per-document system_prefix_len needs doc_boundaries or cu_seqlens")
        return None

    if cu_seqlens is not None:
        cu = _as_int_list(cu_seqlens)
        if len(cu) < 2 or cu[0] != 0:
            raise ValueError(f"cu_seqlens must be [0, n0, n0 + n1, ...], got {cu}")
        bounds = list(zip(cu[:-1], cu[1:], strict=True))
    else:
        bounds = [(int(start), int(end)) for start, end in doc_boundaries]

    prefix_lens = [int(system_prefix_len)] * len(bounds) if is_scalar_prefix else _as_int_list(system_prefix_len)
    if len(prefix_lens) != len(bounds):
        raise ValueError(f"Got {len(prefix_lens)} system prefix lengths for {len(bounds)} documents")

    spans: list[_DocSpan] = []
    prev_end = 0
    for (start, end), prefix_len in zip(bounds, prefix_lens, strict=True):
        if not prev_end <= start <= end <= seq_len:
            raise ValueError(
                f"Document [{start}, {end}) must be ordered, non-overlapping and within the {seq_len}-token sequence"
            )
        if prefix_len < 0:
            raise ValueError(f"Negative system prefix length {prefix_len}")
        spans.append(_DocSpan(start=start, end=end, content_start=min(end, start + prefix_len)))
        prev_end = end
    return spans


def _active_start(span: tuple[int, ...], content_start: int, anchor_end: int) -> int:
    """First PRM-active position of a turn. A causal ``(turn_start, turn_end, anchor_end)`` turn activates only
    ``[anchor_end, turn_end)``: those tokens come after every token its bank ids were pooled from. A legacy
    ``(turn_start, turn_end)`` turn pools and activates its whole content (the anchor is the turn itself)."""
    return max(content_start, anchor_end) if len(span) > 2 else content_start


def _turn_content_bounds(
    span: tuple[int, ...],
    system_prefix_len: int | Sequence[int] | torch.Tensor,
    doc_spans: list[_DocSpan] | None,
) -> tuple[int, int, int]:
    """Return (content_start, anchor_end, turn_end) of a turn, confined to the document that holds it.

    A packed turn has to lie inside exactly one document; a turn (or its anchor) reaching over a
    document boundary would pool another document's tokens, so it is rejected instead of clipped.
    """
    turn_start, turn_end = int(span[0]), int(span[1])
    anchor_end = int(span[2]) if len(span) > 2 else turn_end
    if doc_spans is None:
        return max(int(system_prefix_len), turn_start), anchor_end, turn_end

    for doc in doc_spans:
        if doc.start <= turn_start and turn_end <= doc.end and turn_start < doc.end:
            if not turn_start <= anchor_end <= turn_end:
                raise ValueError(
                    f"Turn {tuple(span)} anchor_end leaves the turn inside document [{doc.start}, {doc.end})"
                )
            return max(doc.content_start, turn_start), anchor_end, turn_end
    if turn_end <= turn_start:
        return turn_start, turn_start, turn_start  # empty turn: nothing to pool or activate
    raise ValueError(f"Turn {tuple(span)} is not contained in a single packed document")


def content_turn_windows(
    turn_boundaries: Sequence[tuple[int, ...]], system_prefix_len: int = 0
) -> list[tuple[int, int]]:
    """``(content_start, content_end)`` of every turn of one unpacked sequence that has content to pool, in turn
    order: the turns ``fit`` / ``route_turns`` pool (a turn inside the ``[System + Tools]`` prefix has none). Its
    pooled vector reads only hidden states before ``content_end`` (the causal anchor), so a causal model's
    forward may stop at the largest ``content_end``."""
    windows = []
    for span in turn_boundaries:
        content_start, content_end, _ = _turn_content_bounds(span, system_prefix_len, None)
        if content_end > content_start:
            windows.append((content_start, content_end))
    return windows


class Hyb13Router(nn.Module):
    """Deterministic Stage-1 Hyb1+3 semantic router.

    Combines token IDF weighting, a truncated power SoftWhite projection onto the unit sphere, and Sinkhorn-Knopp
    balanced bank clustering. Performs causal per-turn routing over content tokens while
    guaranteeing that system prefix tokens bypass PRM entirely and appending future turns
    never alters historical turns' bank allocations.

    A pooled turn ``p`` scores bank ``j`` as ``cos(normalize(softwhite_proj @ (p - softwhite_mean)), centroids[j])
    + balance_bias[j]``. The state dict (``router_schema_version`` 2) is the contract the inference side loads:
    ``softwhite_mean [hidden]``, ``softwhite_proj [eff_dim, hidden]``, ``centroids [total_banks, eff_dim]``,
    ``balance_bias [total_banks]``, ``idf_weights [vocab]`` (empty until fitted), with
    ``eff_dim = min(whitening_dim, hidden_size)``.
    """

    def __init__(
        self,
        hidden_size: int,
        total_banks: int = 256,
        top_m: int = 4,
        turn_window: int = 2048,
        eps: float = 1e-4,
        whitening_dim: int = 256,
        softwhite_alpha: float = 0.5,
        eps_rel: float = 1e-2,
    ) -> None:
        super().__init__()
        if whitening_dim < 1:
            raise ValueError(f"whitening_dim must be positive, got {whitening_dim}")
        self.hidden_size = hidden_size
        self.total_banks = total_banks
        self.top_m = top_m
        self.turn_window = turn_window
        self.eps = eps
        self.whitening_dim = whitening_dim
        self.eff_dim = min(whitening_dim, hidden_size)
        self.softwhite_alpha = softwhite_alpha
        self.eps_rel = eps_rel
        # Diagnostics of the last fit_from_pooled_turns (not part of the state dict): pc1_variance_ratio,
        # retained_variance_ratio, eps_eff, eff_dim.
        self.fit_stats: dict[str, float] = {}

        self.register_buffer("router_schema_version", torch.tensor(ROUTER_SCHEMA_VERSION, dtype=torch.int64))

        # SoftWhite buffers: mean and the truncated power-whitening projection (identity rows until fitted)
        self.register_buffer("softwhite_mean", torch.zeros(hidden_size, dtype=torch.float32))
        self.register_buffer("softwhite_proj", torch.eye(self.eff_dim, hidden_size, dtype=torch.float32))

        # Balanced unit centroids and the Sinkhorn column-dual balance bias (hot banks < 0 < cold banks)
        self.register_buffer("centroids", torch.zeros(total_banks, self.eff_dim, dtype=torch.float32))
        self.register_buffer("balance_bias", torch.zeros(total_banks, dtype=torch.float32))

        # Optional token IDF weights buffer
        self.register_buffer("idf_weights", torch.empty(0, dtype=torch.float32))

    @property
    def log_priors(self) -> torch.Tensor:
        """The former name of ``balance_bias`` (same tensor, not a second buffer), for callers that still read it."""
        return self.balance_bias

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Refuse a state dict of another schema (e.g. a version-1 router with ``log_priors`` and a square
        ``softwhite_proj``) with one clear error instead of loading it partially or routing with it."""
        version = state_dict.get("router_schema_version")
        if version is None or int(version) != ROUTER_SCHEMA_VERSION:
            found = "no router_schema_version" if version is None else f"router_schema_version {int(version)}"
            raise RuntimeError(
                f"Hyb13Router state dict has {found}; this router loads version {ROUTER_SCHEMA_VERSION} only: "
                "refit the Stage-1 router (prm_fit_router)"
            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _pool_turn(
        self,
        hs_f32: torch.Tensor,
        token_ids: torch.Tensor | None,
        content_start: int,
        content_end: int,
    ) -> torch.Tensor:
        """Pool the last ``turn_window`` content tokens of [content_start, content_end), IDF-weighted if fitted."""
        pool_start = max(content_start, content_end - self.turn_window)
        # only the pooled window is cast (a no-op on float32 input): a bf16 sequence never becomes float32 whole
        span_hs = hs_f32[pool_start:content_end].to(dtype=torch.float32)
        if token_ids is None or self.idf_weights.numel() == 0:
            return span_hs.mean(dim=0)
        span_tokens = token_ids[pool_start:content_end].to(hs_f32.device)
        weights = self.idf_weights[span_tokens].unsqueeze(-1).clamp(min=1e-5)
        return (span_hs * weights).sum(dim=0) / weights.sum(dim=0)

    def _allowed_bank_ids(self, allowed_bank_ids: Sequence[int] | torch.Tensor | None) -> list[int] | None:
        """Validate a wave's bank set; returns it sorted and de-duplicated, or None for all banks."""
        if allowed_bank_ids is None:
            return None
        allowed = sorted(set(_as_int_list(allowed_bank_ids)))
        out_of_range = [bank_id for bank_id in allowed if not 0 <= bank_id < self.total_banks]
        if out_of_range:
            raise ValueError(f"allowed_bank_ids {out_of_range} are outside [0, {self.total_banks})")
        if len(allowed) < self.top_m:
            raise ValueError(f"allowed_bank_ids holds {len(allowed)} distinct banks, top_m={self.top_m} needs more")
        return allowed

    def fit(
        self,
        hidden_states_list: Sequence[torch.Tensor],
        turn_boundaries_list: Sequence[Sequence[tuple[int, ...]]],
        token_ids_list: Sequence[torch.Tensor] | None = None,
        vocab_size: int | None = None,
        system_prefix_lens: Sequence[int | Sequence[int]] | None = None,
        num_iters: int = 20,
        sinkhorn_iters: int = 10,
        tau: float = 0.1,
        seed: int = 42,
        doc_boundaries_list: Sequence[Sequence[tuple[int, int]] | None] | None = None,
        cu_seqlens_list: Sequence[Sequence[int] | torch.Tensor | None] | None = None,
    ) -> None:
        """Fit IDF weights, SoftWhite projection, and Sinkhorn-Knopp balanced centroids.

        For packed sequences pass per-sequence ``doc_boundaries_list`` or ``cu_seqlens_list``
        (see :func:`resolve_doc_spans`); pooling then never crosses a document boundary. ``seed`` drives the
        centroid seeding through its own generator; the global RNG is neither read nor written.
        """
        # 1. Fit token IDF weights if token IDs are supplied
        if token_ids_list is not None and vocab_size is not None:
            self.fit_idf(token_ids_list, vocab_size)

        # 2. Pool turn representations across valid content windows
        pooled_turns: list[torch.Tensor] = []
        for seq_idx, (hidden_states, turn_boundaries) in enumerate(
            zip(hidden_states_list, turn_boundaries_list, strict=True)
        ):
            pooled = self.pool_sequence_turns(
                hidden_states,
                turn_boundaries,
                token_ids=None if token_ids_list is None else token_ids_list[seq_idx],
                system_prefix_len=0 if system_prefix_lens is None else system_prefix_lens[seq_idx],
                doc_boundaries=None if doc_boundaries_list is None else doc_boundaries_list[seq_idx],
                cu_seqlens=None if cu_seqlens_list is None else cu_seqlens_list[seq_idx],
            )
            pooled_turns.append(pooled.vectors)

        # 3. + 4. SoftWhite and Sinkhorn-Knopp clustering; the legacy entry keeps accepting any turn count
        self.fit_from_pooled_turns(
            torch.cat(pooled_turns, dim=0) if pooled_turns else torch.zeros(0, self.hidden_size),
            num_iters=num_iters,
            sinkhorn_iters=sinkhorn_iters,
            tau=tau,
            seed=seed,
            min_turns_per_bank=0,
        )

    @torch.no_grad()
    def fit_idf(self, token_ids_docs: Iterable[torch.Tensor], vocab_size: int) -> int:
        """Fit the token IDF weights from a stream of documents (one token id tensor each; any iterable, so a
        corpus never has to be held in memory). ``idf = log((docs + 1) / (doc_freq + 1)) + 1``. Returns the number
        of documents seen. Every item counts as one document: a caller that reads a document in several pieces
        merges them into one item first, or a long document is counted once per piece."""
        device = self.centroids.device
        doc_freq = torch.zeros(vocab_size, dtype=torch.float32, device=device)
        total_docs = 0
        for token_ids in token_ids_docs:
            total_docs += 1
            unique_tokens = torch.unique(token_ids.to(device))
            valid_tokens = unique_tokens[(unique_tokens >= 0) & (unique_tokens < vocab_size)]
            doc_freq[valid_tokens] += 1.0
        self.idf_weights = torch.log((float(total_docs) + 1.0) / (doc_freq + 1.0)) + 1.0
        return total_docs

    @torch.no_grad()
    def pool_sequence_turns(
        self,
        hidden_states: torch.Tensor,
        turn_boundaries: Sequence[tuple[int, ...]],
        token_ids: torch.Tensor | None = None,
        system_prefix_len: int | Sequence[int] | torch.Tensor = 0,
        doc_boundaries: Sequence[tuple[int, int]] | None = None,
        cu_seqlens: Sequence[int] | torch.Tensor | None = None,
    ) -> PooledTurns:
        """Pool every content turn of one sequence exactly as ``fit`` and ``route_turns`` do (same arguments as
        ``route_turns``; IDF-weighted once :meth:`fit_idf` ran). Only one ``[hidden]`` float32 vector per turn is
        kept, so the caller can free the ``[seq_len, hidden]`` hidden states right away and a streaming fit holds
        memory proportional to the number of turns, not to the corpus length. ``hidden_states`` may stop after the
        last pooled position (the largest ``content_end`` of :func:`content_turn_windows`) when the turns carry no
        packed documents."""
        device = self.centroids.device
        hs = hidden_states if hidden_states.device == device else hidden_states.to(device)
        doc_spans = resolve_doc_spans(
            seq_len=hs.shape[0],
            system_prefix_len=system_prefix_len,
            doc_boundaries=doc_boundaries,
            cu_seqlens=cu_seqlens,
        )
        vectors: list[torch.Tensor] = []
        active_tokens: list[int] = []
        for span in turn_boundaries:
            content_start, content_end, turn_end = _turn_content_bounds(span, system_prefix_len, doc_spans)
            if content_end <= content_start:
                continue
            vectors.append(self._pool_turn(hs, token_ids, content_start, content_end))
            active_tokens.append(max(0, turn_end - _active_start(span, content_start, content_end)))
        if not vectors:
            return PooledTurns(
                vectors=torch.zeros(0, self.hidden_size, dtype=torch.float32, device=device),
                active_tokens=torch.zeros(0, dtype=torch.int64),
            )
        return PooledTurns(
            vectors=torch.stack(vectors, dim=0), active_tokens=torch.tensor(active_tokens, dtype=torch.int64)
        )

    @torch.no_grad()
    def fit_from_pooled_turns(
        self,
        pooled_turns: torch.Tensor,
        *,
        num_iters: int = 20,
        sinkhorn_iters: int = 10,
        tau: float = 0.1,
        seed: int = 42,
        min_turns_per_bank: int = MIN_TURNS_PER_BANK,
    ) -> None:
        """Fit the SoftWhite projection, the Sinkhorn-Knopp balanced centroids and the balance bias on already
        pooled turn vectors ``[N, hidden]`` (from :meth:`pool_sequence_turns`). The IDF weights are not touched: fit
        them with :meth:`fit_idf` before pooling.

        1. SoftWhite: the top ``eff_dim`` principal directions of the centered turns, each scaled by
           ``(eigenvalue + eps_eff) ** (-softwhite_alpha / 2)`` with ``eps_eff = max(eps, eps_rel * mean retained
           eigenvalue)``; the projected turns are L2-normalized (as :meth:`route_turns` does).
        2. Balanced spherical k-means, seeded by k-means++ from a generator of ``seed`` (the global RNG is neither
           read nor written).
        3. ``balance_bias``: the Sinkhorn column dual of the final centroids, ``tau * (log_v - mean(log_v))``
           clamped to ``+-BALANCE_BIAS_CLAMP``: banks that attract more than their share score lower.
        4. With ``total_banks`` a multiple of ``NUM_WAVES``, the banks are reordered into ``NUM_WAVES`` equal,
           semantically coherent runs (``0..63 / 64..127 / 128..191 / 192..255`` for 256 banks).

        Raises :class:`InsufficientRouterTurnsError` when ``N < min_turns_per_bank * total_banks`` (default
        ``16 * total_banks``): too few points per bank duplicate or degenerate centroids. Lowering
        ``min_turns_per_bank`` is for unit tests and the legacy :meth:`fit` only."""
        device = self.centroids.device
        h_matrix = pooled_turns.to(device=device, dtype=torch.float32)  # [N, H]
        num_samples = h_matrix.shape[0]
        if num_samples == 0:
            raise ValueError("No valid content turns found to fit Hyb1+3 router.")
        required = min_turns_per_bank * self.total_banks
        if num_samples < required:
            raise InsufficientRouterTurnsError(
                f"{num_samples} content turns cannot fit {self.total_banks} banks: at least "
                f"{min_turns_per_bank} x {self.total_banks} = {required} are required"
            )
        if h_matrix.shape[1] != self.hidden_size:
            raise ValueError(
                f"pooled turns are {h_matrix.shape[1]}-wide, the router's hidden size is {self.hidden_size}"
            )
        generator = torch.Generator(device="cpu").manual_seed(seed)
        tau = max(tau, MIN_TAU)

        mean_vec = h_matrix.mean(dim=0)
        centered = h_matrix - mean_vec
        proj, fit_stats = self._softwhite_projection(centered)
        whitened = F.normalize(centered @ proj.t(), p=2, dim=-1)  # [N, eff_dim], unit rows

        centroids = _balanced_spherical_kmeans(
            whitened,
            self.total_banks,
            num_iters=num_iters,
            sinkhorn_iters=sinkhorn_iters,
            tau=tau,
            generator=generator,
        )
        # the bias is the dual of the centroids that are saved, not of the ones before the last update
        log_v = _sinkhorn_log_col_potential((whitened @ centroids.t()) / tau, sinkhorn_iters)
        balance_bias = (tau * (log_v - log_v.mean())).clamp(min=-BALANCE_BIAS_CLAMP, max=BALANCE_BIAS_CLAMP)

        if self.total_banks >= NUM_WAVES and self.total_banks % NUM_WAVES == 0:
            order = _semantic_wave_order(
                centroids, NUM_WAVES, num_iters=num_iters, sinkhorn_iters=sinkhorn_iters, tau=tau, generator=generator
            )
            centroids, balance_bias = centroids[order], balance_bias[order]

        self.softwhite_mean.copy_(mean_vec)
        self.softwhite_proj.copy_(proj)
        self.centroids.copy_(centroids)
        self.balance_bias.copy_(balance_bias)
        self.fit_stats = fit_stats

    def _softwhite_projection(self, centered: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """The truncated power-whitening projection ``[eff_dim, hidden]`` of centered turns ``[N, hidden]`` and the
        spectrum diagnostics of the fit. Each eigenvector's sign is fixed (largest component positive), so the same
        turns give the same projection whatever sign the eigensolver returns."""
        num_samples = centered.shape[0]
        cov = (centered.t() @ centered) / float(max(1, num_samples - 1))
        all_eigenvalues, all_eigenvectors = torch.linalg.eigh(cov)  # ascending
        all_eigenvalues = all_eigenvalues.clamp(min=0.0)
        eigenvalues = all_eigenvalues[-self.eff_dim :].flip(0)  # the eff_dim largest, descending
        top_vecs = all_eigenvectors[:, -self.eff_dim :].flip(1)  # [hidden, eff_dim]
        largest = top_vecs.abs().argmax(dim=0, keepdim=True)
        top_vecs = top_vecs * torch.where(top_vecs.gather(0, largest) < 0, -1.0, 1.0)

        mean_eig = eigenvalues.mean().item()
        eps_eff = max(self.eps, self.eps_rel * mean_eig)
        scale = (eigenvalues + eps_eff).pow(-0.5 * self.softwhite_alpha)
        proj = scale.unsqueeze(1) * top_vecs.t()  # [eff_dim, hidden]

        total_variance = float(all_eigenvalues.sum())
        fit_stats = {
            "eff_dim": float(self.eff_dim),
            "eps_eff": float(eps_eff),
            "pc1_variance_ratio": float(eigenvalues[0]) / total_variance if total_variance > 0.0 else 0.0,
            "retained_variance_ratio": float(eigenvalues.sum()) / total_variance if total_variance > 0.0 else 0.0,
        }
        return proj, fit_stats

    def _disallowed_mask(self, allowed: list[int] | None) -> torch.Tensor | None:
        """``[total_banks]`` True for every bank outside the wave's ``allowed`` set; None routes over all banks."""
        if allowed is None:
            return None
        disallowed_mask = torch.ones(self.total_banks, dtype=torch.bool, device=self.centroids.device)
        disallowed_mask[torch.tensor(allowed, dtype=torch.long, device=self.centroids.device)] = False
        return disallowed_mask

    def _route_pooled(self, pooled: torch.Tensor, disallowed_mask: torch.Tensor | None) -> torch.Tensor:
        """The ``top_m`` banks of one pooled turn ``[hidden]``, sorted ascending: SoftWhite onto the unit sphere,
        then cosine scores plus the balance bias. ``route_turns`` and ``route_pooled_turns`` share it, so both route
        bit-identically.
        """
        # SoftWhite centering, projection and L2 normalization: the scores below are cosines in [-1, 1]
        z = torch.matmul(self.softwhite_proj, pooled - self.softwhite_mean)
        whitened = F.normalize(z, p=2, dim=-1)

        scores = torch.matmul(self.centroids, whitened) + self.balance_bias
        if disallowed_mask is not None:
            scores = scores.masked_fill(disallowed_mask, float("-inf"))

        _, top_indices = torch.topk(scores, k=min(self.top_m, self.total_banks))
        sorted_bank_ids, _ = torch.sort(top_indices)
        return sorted_bank_ids

    @torch.no_grad()
    def route_pooled_turns(
        self, pooled_turns: torch.Tensor, allowed_bank_ids: Sequence[int] | torch.Tensor | None = None
    ) -> torch.Tensor:
        """``[N, top_m]`` banks of pooled turns ``[N, hidden]`` (from :meth:`pool_sequence_turns`), each row
        element-wise equal to the ``turn_bank_ids`` row ``route_turns`` returns for the same turn."""
        disallowed_mask = self._disallowed_mask(self._allowed_bank_ids(allowed_bank_ids))
        bank_ids = torch.zeros((pooled_turns.shape[0], self.top_m), dtype=torch.long, device=pooled_turns.device)
        for row, pooled in enumerate(pooled_turns):
            bank_ids[row] = self._route_pooled(pooled.to(dtype=torch.float32), disallowed_mask)
        return bank_ids

    def route_turns(
        self,
        hidden_states: torch.Tensor,
        turn_boundaries: Sequence[tuple[int, ...]],
        token_ids: torch.Tensor | None = None,
        system_prefix_len: int | Sequence[int] | torch.Tensor = 0,
        doc_boundaries: Sequence[tuple[int, int]] | None = None,
        cu_seqlens: Sequence[int] | torch.Tensor | None = None,
        allowed_bank_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute causal per-turn active bank allocations and token masks.

        Args:
            hidden_states: [seq_len, hidden_size] float or half tensor.
            turn_boundaries: list of (turn_start, turn_end) or (turn_start, turn_end, anchor_end),
                in positions of the (packed) sequence. A turn's banks are pooled from its content up to
                anchor_end. With an explicit anchor_end only [anchor_end, turn_end) is PRM-active, so no
                active token's banks depend on itself or a later token (strictly causal, as at inference);
                a 2-tuple keeps the legacy behaviour: anchor_end = turn_end and the whole content is active.
            token_ids: optional [seq_len] token ID tensor for IDF weighting.
            system_prefix_len: tokens in [0, system_prefix_len) are forced inactive. With packed
                documents: one length for every document, or one length per document, each counted
                from its own document start.
            doc_boundaries: optional (start, end) per packed document.
            cu_seqlens: optional [0, n0, n0 + n1, ...] packed layout; alternative to doc_boundaries.
            allowed_bank_ids: the banks of the current wave (e.g. ``range(64, 128)`` for Wave 2). Every
                other bank's score is set to -inf before top-m, so every returned bank ID, including the
                placeholder IDs of inactive turns / tokens, lies in this set. Needs at least ``top_m``
                distinct IDs, all in [0, total_banks). None routes over all banks.

        With packed documents every turn is confined to its own document: the [System + Tools]
        prefix of each document is PRM-off, pooling reads only that document's tokens, and a turn
        crossing a document boundary raises ValueError.

        Returns:
            turn_bank_ids: [num_turns, top_m] sorted ascending per turn.
            token_bank_ids: [seq_len, top_m] bank IDs per token.
            prm_active_mask: [seq_len] bool mask (False for system prefix tokens).
        """
        seq_len = hidden_states.shape[0]
        device = hidden_states.device
        num_turns = len(turn_boundaries)
        doc_spans = resolve_doc_spans(seq_len, system_prefix_len, doc_boundaries, cu_seqlens)

        allowed = self._allowed_bank_ids(allowed_bank_ids)
        if allowed is None:
            disallowed_mask = None
            # placeholder IDs of PRM-off positions: banks 0..top_m-1 for a prefix-only turn, 0 for a token
            dummy_turn_bank_ids = torch.arange(self.top_m, dtype=torch.long, device=device)
            inactive_token_bank_ids = torch.zeros(self.top_m, dtype=torch.long, device=device)
        else:
            disallowed_mask = self._disallowed_mask(allowed)
            # placeholders stay inside the wave too, so a masked-off position never addresses a foreign bank
            dummy_turn_bank_ids = torch.tensor(allowed[: self.top_m], dtype=torch.long, device=device)
            inactive_token_bank_ids = dummy_turn_bank_ids

        turn_bank_ids = torch.zeros((num_turns, self.top_m), dtype=torch.long, device=device)
        token_bank_ids = inactive_token_bank_ids.repeat(seq_len, 1)
        prm_active_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)

        hs_f32 = hidden_states.to(dtype=torch.float32)

        for turn_idx, span in enumerate(turn_boundaries):
            content_start, content_end, turn_end = _turn_content_bounds(span, system_prefix_len, doc_spans)

            if content_end <= content_start:
                # Turn lies entirely inside system/tool prefix; assign default dummy bank IDs
                turn_bank_ids[turn_idx] = dummy_turn_bank_ids
                continue

            # Pool only the last turn_window valid content tokens
            pooled = self._pool_turn(hs_f32, token_ids, content_start, content_end)
            sorted_bank_ids = self._route_pooled(pooled, disallowed_mask)
            turn_bank_ids[turn_idx] = sorted_bank_ids

            # Mark the turn's tokens after its anchor (all of its content for a legacy 2-tuple) as active
            active_start = _active_start(span, content_start, content_end)
            if turn_end > active_start:
                prm_active_mask[active_start:turn_end] = True
                token_bank_ids[active_start:turn_end] = sorted_bank_ids

        # Enforce exact system + tool prefix PRM = OFF (per document when packed)
        prefix_ranges = (
            [(0, int(system_prefix_len))]
            if doc_spans is None
            else [(doc.start, doc.content_start) for doc in doc_spans]
        )
        for prefix_start, prefix_end in prefix_ranges:
            if prefix_end > prefix_start:
                prm_active_mask[prefix_start:prefix_end] = False
                token_bank_ids[prefix_start:prefix_end] = inactive_token_bank_ids

        return turn_bank_ids, token_bank_ids, prm_active_mask
