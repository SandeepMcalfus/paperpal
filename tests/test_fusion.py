"""Hand-computed fusion examples."""
import pytest

from paperpal.fusion import convex, normalize, rrf, top


def test_rrf_hand_computed():
    # dense: a(1) b(2) c(3) | bm25: c(1) a(2) d(3), k=60
    f = rrf([["a", "b", "c"], ["c", "a", "d"]], k=60)
    assert f["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert f["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert f["b"] == pytest.approx(1 / 62)   # only in dense list: no term from bm25
    assert f["d"] == pytest.approx(1 / 63)
    assert [d for d, _ in top(f, 4)] == ["a", "c", "b", "d"]


def test_rrf_small_k_rewards_top_ranks_more():
    f10, f100 = rrf([["a", "b"]], k=10), rrf([["a", "b"]], k=100)
    assert f10["a"] / f10["b"] > f100["a"] / f100["b"]


def test_minmax_and_theoretical():
    s = {"a": 2.0, "b": 4.0, "c": 6.0}
    assert normalize(s, "minmax") == {"a": 0.0, "b": 0.5, "c": 1.0}
    assert normalize(s, "theoretical", (0, 8)) == {"a": 0.25, "b": 0.5, "c": 0.75}


def test_zscore():
    z = normalize({"a": 1.0, "b": 3.0}, "zscore")  # mean 2, pstdev 1
    assert z == {"a": -1.0, "b": 1.0}


def test_constant_scores_do_not_divide_by_zero():
    assert normalize({"a": 5.0, "b": 5.0}, "minmax") == {"a": 1.0, "b": 1.0}


def test_single_exact_match_beats_missing_docs():
    # BM25 found only "x"; it must outrank docs BM25 never returned
    f = convex({"x": 0.1, "y": 0.2}, {"x": 7.0}, alpha=0.0, norm="minmax")
    assert top(f, 1)[0][0] == "x"


def test_convex_hand_computed():
    dense = {"a": 0.9, "b": 0.7, "c": 0.5}     # minmax -> a 1, b .5, c 0
    sparse = {"c": 12.0, "d": 8.0, "a": 4.0}   # minmax -> c 1, d .5, a 0
    f = convex(dense, sparse, alpha=0.5, norm="minmax")
    assert f["a"] == pytest.approx(0.5 * 1 + 0.5 * 0)
    assert f["c"] == pytest.approx(0.5 * 0 + 0.5 * 1)
    assert f["b"] == pytest.approx(0.5 * 0.5 + 0.5 * 0)   # missing from bm25 -> filled with min (0)
    assert f["d"] == pytest.approx(0.5 * 0 + 0.5 * 0.5)   # missing from dense -> 0


def test_convex_alpha_extremes_reduce_to_single_retriever():
    dense, sparse = {"a": 0.9, "b": 0.1}, {"b": 10.0, "a": 1.0}
    assert top(convex(dense, sparse, alpha=1.0), 1)[0][0] == "a"
    assert top(convex(dense, sparse, alpha=0.0), 1)[0][0] == "b"
