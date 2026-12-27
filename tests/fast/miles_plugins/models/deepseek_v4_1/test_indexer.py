import pytest
import torch

from miles_plugins.models.deepseek_v4_1.ops import indexer


@pytest.mark.parametrize("compact", [False, True], ids=["expanded", "compact"])
def test_segment_candidates_round_trip_across_a_byte_boundary(monkeypatch, compact):
    """Score earlier keys higher so the two winning blocks are the first and the last visible block."""

    def scores(q, k, weights, starts, lens, *, clean_logits):
        keys = torch.arange(k.size(0))
        return (-keys.float()).masked_fill(keys >= lens[:, None], -torch.inf).unsqueeze(0)

    monkeypatch.setattr(indexer, "indexer_logits_sbhd", scores)
    monkeypatch.setattr(indexer, "COMPACT_CANDIDATES", compact)
    spans = [indexer.SegmentSpan(0, 3, 0, 19), indexer.SegmentSpan(3, 5, 19, 24), indexer.SegmentSpan(5, 6, 24, 24)]
    options = dict(
        q=torch.zeros(1, 6, 1, 1),
        index_k=torch.zeros(1, 24, 1),
        weights=torch.zeros(1, 6, 1),
        compress_lens=torch.tensor([0, 16, 19, 2, 5, 0]),
        spans=spans,
        candidate_topk_blocks=2,
        candidate_block_size=2,
        topk=4,
        topk_fn=indexer.torch_dsa_topk,
        canonical_topk=False,
        allow_deep_select=False,
        query_chunk=2,
    )
    _, mask = indexer.indexer_select_segments(
        candidates=None, is_candidate_source=True, uses_candidates=False, **options
    )
    if compact:
        assert mask.dtype == torch.uint8
        assert mask.tolist() == [[[0, 0], [129, 0], [1, 2], [1, 0], [5, 0], [0, 0]]]
    else:
        assert mask.dtype == torch.bool and mask.shape == (1, 6, 19)
        assert mask[0, 2].nonzero().flatten().tolist() == [0, 1, 18]
        assert not mask[0, 3:, 5:].any()

    indices, _ = indexer.indexer_select_segments(
        candidates=mask, is_candidate_source=False, uses_candidates=True, **options
    )
    assert indices[0].tolist() == [
        [-1, -1, -1, -1],
        [0, 1, 14, 15],
        [-1, 0, 1, 18],
        [-1, -1, 19, 20],
        [-1, 19, 20, 23],
        [-1, -1, -1, -1],
    ]
