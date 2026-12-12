# PaperPal experiment report

*Corpus: N papers, parser X. Gold set: N questions (n fact / n exact_term / n conceptual / n multi_paper / n unanswerable), all hand-verified.*

## 1. Parsing
Which parser, and what broke with the other one (paste one before/after example from `run.py parsers`).

## 2. Chunking (dense retriever, embedding model fixed)
| Strategy | Chunks | Mean tokens | Recall@5 | Recall@10 | MRR | nDCG@10 | ctx tokens@5 | Build s |
|---|---|---|---|---|---|---|---|---|
| fixed-512-0 | | | | | | | | |
| fixed-512-10% | | | | | | | | |
| structure | | | | | | | | |
| semantic | | | | | | | | |
| hierarchical | | | | | | | | |

**By question type** (Recall@10): table from `run.py chunking`.
**What overlap buys:** …
**Failure examples:** 2–3 questions where the winner loses, with the chunk it returned (use the chunk explorer).

## 3. Retrieval (best chunker from section 2)
| Configuration | Recall@10 | MRR | nDCG@10 | p95 latency |
|---|---|---|---|---|
| Dense (model A) | | | | |
| Dense (model B) | | | | |
| BM25 | | | | |
| MMR | | | | |
| Hybrid: RRF (best k) | | | | |
| Hybrid: CC (best α, best norm) | | | | |
| Best hybrid + reranker | | | | |
| + multi-query / HyDE | | | | |

![alpha sweep](figures/alpha_sweep.png) ![rrf k](figures/rrf_k_sweep.png) ![stability](figures/alpha_stability.png)

- Peak α and how flat the curve is around it:
- Best normalization and why:
- RRF sensitivity to k; effect of depth 20 vs 100 (and `one_sided@10`):
- Split-half: α tuned on A = …, CC vs RRF on B = …; queries needed for a stable α ≈ …
- Does Bruch et al.'s finding hold here? Why / why not:

## 4. Agent vs plain pipeline
*Setup: `python run.py agent -c configs/base.yaml`, run `runs/20261230-101745_agent_base.json`. Both systems
share one index (structure chunking, max 1024 tokens; dense retrieval with text-embedding-3-small, k = 10) and
one model (gpt-4o-mini, temperature 0). gpt-4o-mini also judges. Latency, LLM calls and tokens cover the
system only; the judge call is excluded. No `TAVILY_API_KEY` was set, so the agent's web search was skipped.*

| System | Correct | Faithful | p50 latency | p95 latency | LLM calls / q | Tokens / q |
|---|---|---|---|---|---|---|
| Pipeline | 0.70 | 0.80 | 1.8 s | 3.1 s | 1.0 | 6,518 |
| Agent | 0.90 | 0.90 | 5.9 s | 11.2 s | 11.0 | 8,650 |

| Question type | n | Pipeline correct | Agent correct | Pipeline faithful | Agent faithful |
|---|---|---|---|---|---|
| conceptual | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| exact_term | 3 | 0.67 | 1.00 | 1.00 | 1.00 |
| fact | 2 | 0.50 | 0.50 | 0.50 | 0.50 |
| multi_paper | 1 | 0.00 | 1.00 | 0.00 | 1.00 |
| unanswerable | 2 | 1.00 | 1.00 | 1.00 | 1.00 |

**Where the agent helps.** It got two questions right that the pipeline got wrong, and none the other way:
- **q003 (exact_term, "which k is common in RRF?")**: the pipeline's context held "60", but buried in 10
  chunks the model answered "I don't know". The agent's grader kept 3 of 6 chunks, and with that smaller
  context it found the value.
- **q007 (multi_paper, CRAG vs Self-RAG)**: the pipeline described CRAG correctly but got Self-RAG wrong.
  The agent kept 3 of 6 chunks and answered both halves correctly.

Grading works as a context filter: the agent sends fewer, more relevant chunks to the generator. That is
also why it uses only about 33% more tokens than the pipeline despite making 11× as many calls.

**Where it only adds cost.**
- **The rewrite loop is expensive and didn't help here.** It ran on two questions. On q005 (fact) it
  made 23 calls in 12.1 s and was still wrong. On q009 (unanswerable) it made 22 calls in 10.1 s to give
  the same "I don't know" the pipeline gave in one call and 1.9 s. Those two questions set the p95.
  Each rewrite made the query longer, and one invented an expansion for CRAG ("Contextualized
  Retrieval-Augmented Generation", which is wrong). The rewrite prompt should ask for a short query and
  forbid expanding acronyms it isn't sure of.
- **The groundedness check never changed an answer.** It ran 8 times, returned grounded every time and
  never triggered a regeneration. On this set it is one extra call per question.
- **Conceptual and single-fact questions** were equal in quality, at about 3× the latency.
- **q010 (2026 MTEB leaderboard)** went to web search, which was skipped with no key, and ended in a
  cheap "I don't know" (2 calls, 240 tokens). The web fallback itself is still untested.

**Caveats.** There are only 10 questions, none hand-verified yet, so one question moves accuracy by
10 points; the +20-point gap is two questions. This was a single run, and the judge is the same model as the
generator. Retrieval used the base config, not the best one from section 3. Rerun after
verifying and growing the gold set, and with a Tavily key.

## 5. Recommendation
The configuration I'd ship, with the numbers that justify each choice, and where it still fails.
