import math

import pytest

from metrics import hit_at_k, ndcg_at_k, precision_at_k, recall_at_k

RECS = ["a", "b", "c", "d"]


def test_precision_counts_hits_in_top_k():
    assert precision_at_k(RECS, {"a", "c", "z"}, 4) == pytest.approx(0.5)


def test_recall_divides_by_number_relevant():
    assert recall_at_k(RECS, {"a", "c", "z"}, 4) == pytest.approx(2 / 3)


def test_ndcg_is_one_for_perfect_ranking():
    assert ndcg_at_k(["a", "b", "x"], {"a", "b"}, 3) == pytest.approx(1.0)


def test_ndcg_rewards_earlier_hits():
    early = ndcg_at_k(["a", "x", "y"], {"a"}, 3)
    late = ndcg_at_k(["x", "y", "a"], {"a"}, 3)
    assert early == pytest.approx(1.0)
    assert late == pytest.approx(1 / math.log2(4))
    assert early > late


def test_no_hits_scores_zero():
    for metric in (precision_at_k, recall_at_k, ndcg_at_k, hit_at_k):
        assert metric(RECS, {"z"}, 4) == 0.0


def test_hit_at_k_respects_cutoff():
    assert hit_at_k(RECS, {"d"}, 3) == 0.0
    assert hit_at_k(RECS, {"d"}, 4) == 1.0
