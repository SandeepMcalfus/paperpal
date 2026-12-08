"""Hybrid fusion, implemented by hand (no EnsembleRetriever) so every step is visible.

RRF(d) = sum_r 1 / (k + rank_r(d))                      ranks only, 1-based
CC(d)  = alpha * norm(s_dense(d)) + (1 - alpha) * norm(s_bm25(d))

Docs that appear in only ONE list:
  * RRF: they simply get no term from the other retriever.
  * CC:  the missing side gets the floor of the normalized range: 0 for min-max/theoretical,
         the lowest observed value for z-score. Their true score is at most the lowest one
         returned, so this is a (slightly) optimistic fill.
"""
from __future__ import annotations

import statistics


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion of several ranked lists of doc ids: score(d) = sum 1 / (k + rank).
    Only ranks are used, never raw scores. Returns {doc_id: fused score} (unsorted).
    """
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return fused


def normalize(scores: dict[str, float], method: str = "minmax", bounds: tuple[float, float] | None = None) -> dict[str, float]:
    """Rescale one retriever's scores so dense and BM25 scores can be added.

    minmax: (s - min) / (max - min) using this query's scores; all 1.0 if every score is equal.
    theoretical: same formula with fixed bounds=(lo, hi) of the scoring function.
    zscore: (s - mean) / stdev; all 0.0 if every score is equal.
    """
    if not scores:
        return {}
    vals = list(scores.values())
    if method == "minmax":  # per-query observed range
        lo, hi = min(vals), max(vals)
    elif method == "theoretical":  # known bounds of the scoring function
        if bounds is None:
            raise ValueError("theoretical normalization needs bounds=(lo, hi)")
        lo, hi = bounds
    elif method == "zscore":
        mu = statistics.fmean(vals)
        sd = statistics.pstdev(vals)
        return {d: 0.0 if sd == 0 else (s - mu) / sd for d, s in scores.items()}
    else:
        raise ValueError(f"unknown normalization {method!r}")
    span = hi - lo
    # zero range (e.g. a single hit) -> treat as the best possible score, not the worst
    return {d: 1.0 if span == 0 else (s - lo) / span for d, s in scores.items()}


def convex(
    dense: dict[str, float],
    sparse: dict[str, float],
    alpha: float = 0.5,
    norm: str = "minmax",
    dense_bounds: tuple[float, float] = (-1.0, 1.0),
    sparse_bounds: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Convex-combination fusion: alpha * norm(dense) + (1 - alpha) * norm(bm25).
    A doc found by only one retriever gets the normalized floor for the other side
    (see module docstring). Returns {doc_id: fused score} (unsorted).
    """
    nd = normalize(dense, norm, dense_bounds)
    ns = normalize(sparse, norm, sparse_bounds)
    floor = lambda n: min(n.values(), default=0.0) if norm == "zscore" else 0.0
    fill_d, fill_s = floor(nd), floor(ns)
    return {
        doc: alpha * nd.get(doc, fill_d) + (1 - alpha) * ns.get(doc, fill_s)
        for doc in set(nd) | set(ns)
    }


def top(scores: dict[str, float], n: int) -> list[tuple[str, float]]:
    """Sort by score desc; ties broken by id so results are deterministic."""
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
