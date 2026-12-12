"""PaperPal CLI. Every number in the report comes from one of these commands.

  python run.py chunks     -c configs/base.yaml --paper 2210.11934   # SEE what each chunker produces
  python run.py parsers    -c configs/base.yaml --paper 2210.11934   # pymupdf vs pymupdf4llm on one paper
  python run.py eval       -c configs/base.yaml [--set key=value ...] # one config, one run
  python run.py chunking   -c configs/base.yaml                      # section 4 table
  python run.py retrieval  -c configs/base.yaml                      # section 5 table
  python run.py sweep      -c configs/base.yaml                      # alpha / k / depth / split-half plots
  python run.py agent      -c configs/base.yaml                      # plain pipeline vs LangGraph agent
  python run.py draft-gold -c configs/base.yaml --n 40               # LLM-drafted questions to hand-review
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from paperpal.config import load_config, with_overrides
from paperpal.evaluate import (build_pipeline, eval_generation, eval_retrieval, judge, load_gold, print_table,
                               save_run, summarize_generation)
from paperpal.fusion import convex, rrf, top
from paperpal.ingest import load_corpus, load_paper
from paperpal.metrics import mean_metrics, retrieval_metrics
from paperpal.models import make_embeddings, make_llm


# ------------------------------------------------------------------ chunk showcase
def cmd_chunks(cfg, args):
    """`run.py chunks`: show what every chunking strategy produces for one paper (--paper).

    Prints per-strategy stats and the first --n chunks of each, then writes
    reports/chunk_gallery_<paper>.md with chunk boundaries marked on page --page.
    --no-semantic skips the semantic strategy so no embedding calls are made.
    """
    from paperpal.chunk_view import DEFAULT_SHOWCASE, chunk_stats, gallery_markdown, overlap_chars, run_showcase

    paper = load_paper(args.paper, cfg)
    emb = None if args.no_semantic else make_embeddings(cfg["embeddings"]["model"], cfg["paths"]["emb_cache"])
    results = run_showcase(paper, DEFAULT_SHOWCASE, emb)

    print(f"\n{paper['title']}  ({len(paper['pages'])} pages, parser={cfg['parser']})\n")
    for name, docs in results.items():
        print(f"{name:<13}", "  ".join(f"{k}={v}" for k, v in chunk_stats(docs).items()))
    for name, docs in results.items():
        print(f"\n{'=' * 30} {name} {'=' * 30}")
        prev = None
        for d in docs[: args.n]:
            m = d.metadata
            ov = overlap_chars(prev, d)
            print(f"--- chunk #{m['chunk_index']} | pages {m['pages']} | section: {m['section']} | "
                  f"{m['n_tokens']} tok{' | overlap ' + str(ov) + ' chars' if ov else ''}")
            print(d.page_content[:400].strip() + (" …" if len(d.page_content) > 400 else ""))
            prev = d

    out = Path("reports") / f"chunk_gallery_{args.paper}.md"
    out.write_text(gallery_markdown(paper, results, page=args.page, params=DEFAULT_SHOWCASE))
    print(f"\nGallery with page-{args.page} boundary maps written to {out}")


def cmd_parsers(cfg, args):
    """`run.py parsers`: compare the pymupdf and pymupdf4llm parsers on one paper (--paper).

    For each parser prints text length, parse time, detected section headings and the start of page --page.
    """
    from paperpal.chunkers import find_headings

    for parser in ("pymupdf", "pymupdf4llm"):
        p = load_paper(args.paper, cfg, parser=parser)
        text = "\n\n".join(p["pages"])
        print(f"\n===== {parser}: {len(text):,} chars, parse {p['parse_seconds']}s, "
              f"{len(find_headings(text)) - 1} headings detected =====")
        print("headings:", [h for h, _ in find_headings(text)[1:15]])
        print(f"--- page {args.page} (first 1200 chars) ---")
        print(p["pages"][args.page - 1][:1200])


# ------------------------------------------------------------------ evaluation runs
def run_one(cfg, name, gold, papers=None, emb=None):
    """Build the pipeline for one config, evaluate retrieval on the gold set and log the run.

    Also evaluates answer generation when `eval.generation` is true. The result is saved as a JSON file
    under the runs directory. Returns (summary metrics merged with build stats, papers, embeddings);
    papers and embeddings are passed back so the next run in a loop can reuse them.
    """
    papers, emb, index, retriever, stats = build_pipeline(cfg, papers, emb)
    summary, rows = eval_retrieval(retriever, gold)
    result = {"build": stats, "retrieval": summary, "rows": rows}
    if cfg["eval"].get("generation"):
        result["generation"], result["generation_rows"] = eval_generation(cfg, retriever, gold)
    path = save_run(cfg, "eval", name, result)
    print(f"[{name}] logged -> {path}")
    return {**summary, **stats}, papers, emb


def cmd_eval(cfg, args):
    """`run.py eval`: evaluate the single config given (with any --set overrides) and print its metrics table."""
    s, *_ = run_one(cfg, cfg["run_name"], load_gold(cfg["paths"]["gold"]))
    print_table([(cfg["run_name"], s)])
    print(json.dumps(s["by_type"], indent=2))


def cmd_chunking(cfg, args):
    """`run.py chunking`: run every entry in `experiments.chunking` and print the comparison table.

    The retriever is held fixed (dense, no rerank, no query transform) so only the chunking changes.
    Prints overall metrics, then Recall@10 broken down by question type.
    """
    gold = load_gold(cfg["paths"]["gold"])
    papers, emb, table = None, None, []
    for exp in cfg["experiments"]["chunking"]:
        c = with_overrides(cfg, {"chunking.strategy": exp["strategy"], "chunking.params": exp["params"],
                                 "retrieval.method": "dense", "retrieval.rerank": None,
                                 "retrieval.query_transform": "none", "run_name": exp["name"]})
        s, papers, emb = run_one(c, exp["name"], gold, papers, emb)
        table.append((exp["name"], s))
    print_table(table, ("recall@5", "recall@10", "mrr", "ndcg@10", "n_chunks", "chunk_seconds", "ctx_tokens@5"))
    print("recall@10 by question type:")
    types = sorted({t for _, s in table for t in s["by_type"]})
    print(f"{'config':<22}" + "".join(f"{t[:14]:>15}" for t in types))
    for name, s in table:
        print(f"{name:<22}" + "".join(f"{s['by_type'].get(t, {}).get('recall@10', ''):>15}" for t in types))


def cmd_retrieval(cfg, args):
    """`run.py retrieval`: run every entry in `experiments.retrieval` and print the comparison table.

    Each entry is a set of config overrides (method, embedding model, rerank, query transform).
    Parsed papers are loaded once; the index is rebuilt per entry because embeddings may differ.
    """
    gold = load_gold(cfg["paths"]["gold"])
    papers, table = load_corpus(cfg), []
    for exp in cfg["experiments"]["retrieval"]:
        c = with_overrides(cfg, {**exp, "run_name": exp["name"]})
        s, *_ = run_one(c, exp["name"], gold, papers)  # embeddings may differ per entry -> rebuilt (cached on disk)
        table.append((exp["name"], s))
    print_table(table)


# ------------------------------------------------------------------ fusion sweeps (section 5.2)
def cmd_sweep(cfg, args):
    """`run.py sweep`: study how the hybrid fusion settings affect retrieval quality.

    Retrieves dense and BM25 lists once per question, then re-scores them for: convex combination (CC)
    over alpha 0.0-1.0 with three score normalisations, and RRF with k in {10, 30, 60, 100}, at depths 20
    and 100. Also tunes alpha on one half of the questions and tests on the other, and measures how many
    labelled queries it takes for the tuned alpha to stabilise. Saves alpha_sweep.png, rrf_k_sweep.png
    and alpha_stability.png to the figures directory and logs the run.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gold = [q for q in load_gold(cfg["paths"]["gold"]) if q.get("answerable", True) and q.get("evidence")]
    _, _, index, _, _ = build_pipeline(cfg)
    D = 100
    # Retrieve once per question at max depth; every fusion setting below re-uses these lists.
    pre = [(q, index.dense(q["question"], D), index.bm25_search(q["question"], D), index.bm25_upper_bound(q["question"]))
           for q in gold]

    def evaluate(fuse, items, depth=D):
        """Apply fusion function `fuse` to the cached lists in `items` (truncated to `depth`) and return mean metrics.

        Also reports one_sided@10: the share of the top 10 found by only one of dense or BM25.
        """
        rows, one_sided = [], []
        for q, d, s, ub in items:
            d, s = d[:depth], s[:depth]
            ranked = [i for i, _ in fuse(d, s, ub)][:10]
            rows.append(retrieval_metrics([index.docs[i].metadata for i in ranked], q["evidence"]))
            ds, ss = {i for i, _ in d}, {i for i, _ in s}
            one_sided.append(np.mean([(i in ds) != (i in ss) for i in ranked]) if ranked else 0)
        return {**mean_metrics(rows), "one_sided@10": round(float(np.mean(one_sided)), 3)}

    cc = lambda a, norm: (lambda d, s, ub: top(convex(dict(d), dict(s), a, norm, (-1, 1), (0, ub or 1)), 10))
    rr = lambda k: (lambda d, s, ub: top(rrf([[i for i, _ in d], [i for i, _ in s]], k), 10))
    alphas = [round(0.1 * i, 1) for i in range(11)]
    norms = ("minmax", "zscore", "theoretical")

    res = {"cc": {}, "rrf": {}}
    for depth in (20, 100):
        res["cc"][depth] = {n: {a: evaluate(cc(a, n), pre, depth) for a in alphas} for n in norms}
        res["rrf"][depth] = {k: evaluate(rr(k), pre, depth) for k in (10, 30, 60, 100)}

    # --- plots: alpha curves at depth 100, one panel per metric, RRF(60) as a reference line
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ("recall@10", "ndcg@10")):
        for n in norms:
            ax.plot(alphas, [res["cc"][D][n][a][metric] for a in alphas], marker="o", label=f"CC {n}")
        ax.axhline(res["rrf"][D][60][metric], ls="--", c="gray", label="RRF k=60")
        ax.set(xlabel="alpha (weight on dense)", ylabel=metric, title=f"{metric} vs alpha (depth {D})")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig_dir = Path(cfg["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "alpha_sweep.png", dpi=150)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for depth in (20, 100):
        ks = list(res["rrf"][depth])
        ax.plot(ks, [res["rrf"][depth][k]["ndcg@10"] for k in ks], marker="o", label=f"depth {depth}")
    ax.set(xlabel="RRF k", ylabel="nDCG@10", title="RRF sensitivity to k")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "rrf_k_sweep.png", dpi=150)

    # --- split-half: tune alpha on A, test on B; then how many queries until alpha is stable?
    best_norm = max(norms, key=lambda n: max(res["cc"][D][n][a]["ndcg@10"] for a in alphas))
    rng = random.Random(0)
    idx = list(range(len(pre)))
    rng.shuffle(idx)
    A, B = [pre[i] for i in idx[: len(idx) // 2]], [pre[i] for i in idx[len(idx) // 2:]]
    best_on = lambda items: max(alphas, key=lambda a: evaluate(cc(a, best_norm), items)["ndcg@10"])
    a_star = best_on(A)
    split = {"norm": best_norm, "alpha_tuned_on_A": a_star,
             "cc_on_B": evaluate(cc(a_star, best_norm), B), "rrf60_on_B": evaluate(rr(60), B)}

    stability = {}
    for n in range(4, len(A) + 1, 4):
        picks = [best_on(rng.sample(A, n)) for _ in range(20)]
        stability[n] = {"mean_alpha": round(float(np.mean(picks)), 3), "std_alpha": round(float(np.std(picks)), 3)}
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(list(stability), [v["std_alpha"] for v in stability.values()], marker="o")
    ax.set(xlabel="# labeled queries used to tune", ylabel="std of chosen alpha (20 resamples)",
           title="How fast does tuned alpha stabilise?")
    fig.tight_layout()
    fig.savefig(fig_dir / "alpha_stability.png", dpi=150)

    result = {"sweep": res, "split_half": split, "stability": stability}
    print(json.dumps({"split_half": split, "stability": stability}, indent=2))
    print_table([(f"RRF k={k} d={d}", res["rrf"][d][k]) for d in (20, 100) for k in res["rrf"][d]] +
                [(f"CC a={a} {n[:6]} d={D}", res["cc"][D][n][a]) for n in norms for a in (0.3, 0.5, 0.7)],
                ("recall@10", "ndcg@10", "mrr", "one_sided@10"))
    print(f"figures -> {fig_dir}/  |  run -> {save_run(cfg, 'sweep', cfg['run_name'], result)}")


# ------------------------------------------------------------------ agent vs pipeline (section 6)
def cmd_agent(cfg, args):
    """`run.py agent`: compare the plain pipeline (retrieve once, then answer) with the LangGraph agent.

    For every gold question, both answer and an LLM judge scores correctness and faithfulness. Records
    latency, LLM calls, tokens (every LLM call a system makes, judge excluded) and the agent's path,
    prints a line per question, a summary per system, a by-type comparison and the questions where
    only one system is correct, then logs the run.
    """
    from langchain_core.callbacks import get_usage_metadata_callback

    from paperpal.generate import IDK, format_context, generate_answer
    from paperpal.graph import build_agent, run_agent

    def total_tokens(cb) -> int:
        """Sum total_tokens over every model the callback saw (the agent and pipeline share one model)."""
        return sum(u.get("total_tokens", 0) for u in cb.usage_metadata.values())

    gold = load_gold(cfg["paths"]["gold"])
    _, emb, index, retriever, _ = build_pipeline(cfg, need_llm=True)
    llm, judge_llm = make_llm(cfg["llm"]["model"]), make_llm(cfg["llm"]["judge_model"])
    agent = build_agent(cfg, retriever, index, llm, emb)

    rows = {"pipeline": [], "agent": []}
    for q in gold:
        base = {"id": q["id"], "type": q.get("type", "?")}

        with get_usage_metadata_callback() as cb:  # counts query-transform calls too, not just the answer
            t0 = time.perf_counter()
            docs = retriever.search(q["question"])
            msg = generate_answer(llm, q["question"], docs)
            ms = (time.perf_counter() - t0) * 1000
        j = judge(judge_llm, q, msg.content, format_context(docs))
        rows["pipeline"].append({**base, "answer": msg.content, "correct": j.correct, "faithful": j.faithful,
                                 "judge_reason": j.reason, "abstained": IDK in msg.content, "latency_ms": ms,
                                 "llm_calls": 1 + retriever.pop_llm_calls(), "tokens": total_tokens(cb)})

        with get_usage_metadata_callback() as cb:  # router, graders, rewrites, generations, grounding checks
            t0 = time.perf_counter()
            out = run_agent(agent, q["question"])
            ms = (time.perf_counter() - t0) * 1000
        j = judge(judge_llm, q, out["answer"], format_context(out.get("relevant", [])))
        rows["agent"].append({**base, "answer": out["answer"], "correct": j.correct, "faithful": j.faithful,
                              "judge_reason": j.reason, "abstained": IDK in out["answer"], "latency_ms": ms,
                              "llm_calls": out["llm_calls"], "tokens": total_tokens(cb),
                              "source": out.get("source"), "grounded": out.get("grounded"), "path": out["path"]})
        print(f"{q['id']:<8} pipeline={'✓' if rows['pipeline'][-1]['correct'] else '✗'} "
              f"agent={'✓' if j.correct else '✗'}  path: {' → '.join(out['path'])}")

    result = {k: {"summary": summarize_generation(v), "rows": v} for k, v in rows.items()}
    print_table([(k, result[k]["summary"]) for k in rows],
                ("correctness", "faithfulness", "p50_ms", "p95_ms", "llm_calls_per_q", "tokens_per_answer"))

    types = sorted({r["type"] for r in rows["pipeline"]})
    print(f"{'type':<14}{'n':>4}{'pipe correct':>14}{'agent correct':>15}{'pipe faithful':>15}{'agent faithful':>16}")
    for t in types:
        p, a = result["pipeline"]["summary"]["by_type"][t], result["agent"]["summary"]["by_type"][t]
        print(f"{t:<14}{p['n']:>4}{p['correct']:>14}{a['correct']:>15}{p['faithful']:>15}{a['faithful']:>16}")

    pairs = list(zip(rows["pipeline"], rows["agent"]))
    result["agent_only_correct"] = [p["id"] for p, a in pairs if a["correct"] and not p["correct"]]
    result["pipeline_only_correct"] = [p["id"] for p, a in pairs if p["correct"] and not a["correct"]]
    print(f"\nagent correct, pipeline wrong: {result['agent_only_correct'] or '-'}")
    print(f"pipeline correct, agent wrong: {result['pipeline_only_correct'] or '-'}")
    print("run ->", save_run(cfg, "agent", cfg["run_name"], result))


# ------------------------------------------------------------------ gold set drafting
def cmd_draft_gold(cfg, args):
    """Draft single-page questions with (paper, page) labels. YOU must review every line,
    then add multi-paper, exact-term, paraphrased and unanswerable questions by hand."""
    from pydantic import BaseModel

    # Schema the LLM fills for each drafted question. No docstring on purpose: LangChain would send it
    # to the model as the schema description.
    class QA(BaseModel):
        question: str
        reference_answer: str
        type: str  # fact | exact_term | conceptual

    llm = make_llm(cfg["llm"]["model"]).with_structured_output(QA)
    rng = random.Random(args.seed)
    papers = load_corpus(cfg)
    out = Path("data/gold_draft.jsonl")
    with out.open("w") as f:
        for i in range(args.n):
            p = rng.choice(papers)
            page = rng.randint(1, max(1, min(len(p["pages"]) - 2, 10)))  # skip reference pages at the end
            qa = llm.invoke(
                "Write ONE question a researcher might ask that is answered by this page of a paper. "
                "type: 'fact' (single fact), 'exact_term' (needs a model/dataset name or number), or "
                "'conceptual' (phrase it in DIFFERENT words than the page). Give a short reference answer.\n\n"
                f"Paper: {p['title']}\nPage {page}:\n{p['pages'][page - 1][:6000]}")
            f.write(json.dumps({"id": f"d{i:03d}", "question": qa.question, "type": qa.type, "answerable": True,
                                "reference_answer": qa.reference_answer,
                                "evidence": [{"paper_id": p["paper_id"], "pages": [page]}], "verified": False}) + "\n")
    print(f"wrote {args.n} drafts to {out}. Review each, fix pages, set verified=true, then append to data/gold.jsonl")


# ------------------------------------------------------------------ main
def main():
    """Parse command-line arguments, load the config with --set overrides and run the chosen subcommand."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["chunks", "parsers", "eval", "chunking", "retrieval", "sweep", "agent", "draft-gold"])
    ap.add_argument("-c", "--config", default="configs/base.yaml")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. --set retrieval.alpha=0.3")
    ap.add_argument("--paper", default="2210.11934")
    ap.add_argument("--page", type=int, default=2)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-semantic", action="store_true", help="skip semantic chunking (no embedding calls)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    {"chunks": cmd_chunks, "parsers": cmd_parsers, "eval": cmd_eval, "chunking": cmd_chunking,
     "retrieval": cmd_retrieval, "sweep": cmd_sweep, "agent": cmd_agent, "draft-gold": cmd_draft_gold}[args.command](cfg, args)


if __name__ == "__main__":
    main()
