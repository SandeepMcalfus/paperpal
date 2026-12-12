"""Evaluation harness. Everything is built from a config dict, and every run is logged
to runs/<timestamp>_<kind>_<name>.json together with the exact config that produced it."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from .chunkers import chunk_corpus, n_tokens
from .generate import IDK, format_context, generate_answer
from .indexing import build_index
from .ingest import load_corpus
from .metrics import latency_summary, mean_metrics, retrieval_metrics
from .models import make_embeddings, make_llm
from .retrieval import Retriever


# ---------------------------------------------------------------- gold set
def load_gold(path: str) -> list[dict]:
    """Load the gold question set from a JSONL file (one question per line).
    Prints a warning if any questions are not marked `verified` yet.
    """
    gold = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    unverified = sum(not q.get("verified") for q in gold)
    if unverified:
        print(f"[gold] WARNING: {unverified}/{len(gold)} questions are not hand-verified yet")
    return gold


# ---------------------------------------------------------------- build
def build_pipeline(cfg: dict, papers=None, embeddings=None, need_llm=False):
    """Build everything needed to answer questions from one config: papers -> chunks -> index -> Retriever.
    Pass `papers`/`embeddings` to reuse them across runs. An LLM is created only if `need_llm` is True
    or the config uses a query transform. Returns (papers, embeddings, index, retriever, stats),
    where stats holds build times, mean chunk size and index size.
    """
    papers = papers if papers is not None else load_corpus(cfg)
    emb = embeddings or make_embeddings(cfg["embeddings"]["model"], cfg["paths"]["emb_cache"])

    t0 = time.perf_counter()
    docs = chunk_corpus(papers, cfg, emb)
    chunk_s = time.perf_counter() - t0
    index = build_index(docs, cfg, emb)

    needs_llm = need_llm or cfg["retrieval"].get("query_transform", "none") != "none"
    llm = make_llm(cfg["llm"]["model"]) if needs_llm else None
    stats = {
        "chunk_seconds": round(chunk_s, 2),
        "index_seconds": round(index.build_seconds, 2),
        "mean_chunk_tokens": round(float(np.mean([d.metadata["n_tokens"] for d in docs])), 1),
        **index.size_info(),
    }
    return papers, emb, index, Retriever(index, cfg["retrieval"], llm), stats


# ---------------------------------------------------------------- retrieval eval
def eval_retrieval(retriever: Retriever, gold: list[dict]) -> tuple[dict, list[dict]]:
    """Score retrieval on every answerable gold question that has evidence (no LLM involved).
    Returns (summary, rows): mean Recall/MRR/nDCG, latency, context tokens and a by-type breakdown,
    plus one row of metrics per question.
    """
    rows = []
    for q in gold:
        if not q.get("answerable", True) or not q.get("evidence"):
            continue
        t0 = time.perf_counter()
        docs = retriever.search(q["question"])
        ms = (time.perf_counter() - t0) * 1000
        rows.append({
            "id": q["id"], "type": q.get("type", "?"),
            **retrieval_metrics([d.metadata for d in docs], q["evidence"]),
            "latency_ms": ms,
            "ctx_tokens@5": sum(n_tokens(d.page_content) for d in docs[:5]),
            "top3": [f"{d.metadata['paper_id']} p{d.metadata['pages']}" for d in docs[:3]],
        })
    summary = {
        **mean_metrics(rows),
        **latency_summary([r["latency_ms"] for r in rows]),
        "ctx_tokens@5": round(float(np.mean([r["ctx_tokens@5"] for r in rows])), 0) if rows else 0,
        "by_type": by_type(rows, ("recall@10", "ndcg@10")),
        "n_questions": len(rows),
    }
    return summary, rows


def by_type(rows: list[dict], keys) -> dict:
    """Group rows by question type and average the given metric keys within each group."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["type"]].append(r)
    return {t: {"n": len(g), **mean_metrics(g, keys)} for t, g in sorted(groups.items())}


# ---------------------------------------------------------------- generation eval (LLM judge)
# Structured output of the LLM judge for one answer.
# (No class docstring: LangChain sends it to the LLM as the schema description.)
class Judgement(BaseModel):
    faithful: bool = Field(description="Every claim in the answer is supported by the CONTEXT (ignore the reference).")
    correct: bool = Field(description="The answer matches the REFERENCE in substance. For unanswerable questions, "
                                      "correct means the answer declines / says it doesn't know.")
    reason: str = Field(description="One sentence.")


JUDGE_RUBRIC = """You grade a RAG system. Be strict and literal.
QUESTION: {question}
ANSWERABLE FROM CORPUS: {answerable}
REFERENCE ANSWER: {reference}
CONTEXT GIVEN TO THE SYSTEM:
{context}
SYSTEM ANSWER: {answer}"""


def judge(judge_llm, q: dict, answer: str, context: str) -> Judgement:
    """Ask the judge LLM (1 call) whether the answer is faithful to the context and correct versus the
    reference answer. Context is cut to 12,000 characters.
    """
    return judge_llm.with_structured_output(Judgement).invoke(JUDGE_RUBRIC.format(
        question=q["question"], answerable=q.get("answerable", True),
        reference=q.get("reference_answer", "(none)"), context=context[:12000], answer=answer,
    ))


def eval_generation(cfg: dict, retriever: Retriever, gold: list[dict]) -> tuple[dict, list[dict]]:
    """End-to-end answer quality: for each gold question, retrieve, generate an answer, and have the
    judge LLM grade it. Makes at least 2 LLM calls per question. Returns (summary, rows).
    """
    llm, judge_llm = make_llm(cfg["llm"]["model"]), make_llm(cfg["llm"]["judge_model"])
    rows = []
    for q in gold:
        t0 = time.perf_counter()
        docs = retriever.search(q["question"])
        msg = generate_answer(llm, q["question"], docs)
        ms = (time.perf_counter() - t0) * 1000
        j = judge(judge_llm, q, msg.content, format_context(docs))
        rows.append({
            "id": q["id"], "type": q.get("type", "?"), "answer": msg.content,
            "correct": j.correct, "faithful": j.faithful, "judge_reason": j.reason,
            "latency_ms": ms, "tokens": (msg.usage_metadata or {}).get("total_tokens", 0),
            "llm_calls": 1 + retriever.pop_llm_calls(), "abstained": IDK in msg.content,
        })
    return summarize_generation(rows), rows


def summarize_generation(rows: list[dict]) -> dict:
    """Average the per-question generation rows: correctness, faithfulness, tokens, LLM calls, latency, by type."""
    return {
        "correctness": round(float(np.mean([r["correct"] for r in rows])), 4),
        "faithfulness": round(float(np.mean([r["faithful"] for r in rows])), 4),
        "tokens_per_answer": round(float(np.mean([r["tokens"] for r in rows])), 0),
        "llm_calls_per_q": round(float(np.mean([r["llm_calls"] for r in rows])), 2),
        **latency_summary([r["latency_ms"] for r in rows]),
        "by_type": by_type([{**r, "correct": float(r["correct"]), "faithful": float(r["faithful"])} for r in rows],
                           ("correct", "faithful")),
    }


# ---------------------------------------------------------------- logging
def save_run(cfg: dict, kind: str, name: str, result: dict) -> Path:
    """Write a run's results plus the exact config to runs/<timestamp>_<kind>_<name>.json and return the path."""
    out = Path(cfg["paths"]["runs_dir"]) / f"{time.strftime('%Y%m%d-%H%M%S')}_{kind}_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"kind": kind, "name": name, "config": cfg, **result}, indent=2, default=str))
    return out


def print_table(rows: list[tuple[str, dict]], cols=("recall@5", "recall@10", "mrr", "ndcg@10", "p95_ms", "ctx_tokens@5")):
    """Print a fixed-width comparison table: one line per (name, summary) pair, one column per metric."""
    w = max(13, max(len(c) for c in cols) + 2)  # long metric names must not run into each other
    print("\n" + f"{'config':<22}" + "".join(f"{c:>{w}}" for c in cols))
    for name, s in rows:
        print(f"{name:<22}" + "".join(f"{s.get(c, ''):>{w}}" for c in cols))
    print()
