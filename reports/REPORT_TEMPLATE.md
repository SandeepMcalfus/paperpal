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
| System | Correct | Faithful | p95 latency | LLM calls / q |
|---|---|---|---|---|
| Pipeline | | | | |
| Agent | | | | |

Where the agent helps (by question type), where it only adds cost.

## 5. Recommendation
The configuration I'd ship, with the numbers that justify each choice, and where it still fails.
