"""Retrieval metrics at the (paper, page) level, so chunkers with different boundaries are comparable.

A gold question has evidence units, e.g. [{"paper_id": "2210.11934", "pages": [5, 6]}, ...].
A retrieved chunk HITS a unit if it is from the same paper and shares at least one page.

Recall@k  = fraction of evidence units hit by the top-k chunks
MRR       = 1 / rank of the first chunk that hits any unit
nDCG@10   = binary gain for a chunk that hits a NOT-yet-covered unit (duplicates of the same
            evidence don't inflate the score); ideal = all units found at the top.
"""
from __future__ import annotations

import math

import numpy as np


def hits(meta: dict, ev: dict) -> bool:
    """True if a retrieved chunk (its metadata) is from the evidence paper and shares at least one page."""
    return meta.get("paper_id") == str(ev["paper_id"]) and bool(set(meta.get("pages", [])) & set(ev["pages"]))


def retrieval_metrics(metas: list[dict], evidence: list[dict], ks=(5, 10)) -> dict:
    """Recall@k for each k, MRR, and nDCG@10 for one question, given the ranked chunk metadata
    and the gold evidence units. Formulas are in the module docstring.
    """
    out = {}
    for k in ks:
        found = {j for m in metas[:k] for j, ev in enumerate(evidence) if hits(m, ev)}
        out[f"recall@{k}"] = len(found) / len(evidence)

    out["mrr"] = next((1 / r for r, m in enumerate(metas, 1) if any(hits(m, ev) for ev in evidence)), 0.0)

    covered, dcg = set(), 0.0
    for r, m in enumerate(metas[:10], 1):
        new = {j for j, ev in enumerate(evidence) if hits(m, ev)} - covered
        if new:
            covered |= new
            dcg += 1 / math.log2(r + 1)
    idcg = sum(1 / math.log2(r + 1) for r in range(1, min(len(evidence), 10) + 1))
    out["ndcg@10"] = dcg / idcg
    return out


def mean_metrics(rows: list[dict], keys=("recall@5", "recall@10", "mrr", "ndcg@10")) -> dict:
    """Average each metric over all questions, rounded to 4 decimals."""
    return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys if rows}


def latency_summary(ms: list[float]) -> dict:
    """Median (p50) and p95 latency in milliseconds; empty dict if there are no timings."""
    return {"p50_ms": round(float(np.percentile(ms, 50)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1)} if ms else {}
