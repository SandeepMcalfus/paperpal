# PaperPal: Agentic RAG over research papers

A question-answering system over ~25 arXiv papers on retrieval, RAG and agents, built with
**LangChain** and **LangGraph**. The point is measurement: which chunking and retrieval
strategy wins on this corpus, by how much, and why. Every number in the report comes from
one command in `run.py`.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # needs Python >= 3.10 (LangChain 1.x)
pip install -r requirements.txt
cp .env.example .env          # add OPENAI_API_KEY, TAVILY_API_KEY, LANGSMITH_API_KEY
pytest -q                      # 29 offline tests: fusion, chunkers, metrics, indexes, agent flow
```

The first run downloads the PDFs into `data/pdfs/` and caches parsed pages and embeddings in
`data/cache/`, so later experiments are cheap.

## Architecture

```mermaid
flowchart LR
    A[arXiv PDFs] --> B[ingest.py<br/>PyMuPDF / pymupdf4llm]
    B --> C[chunkers.py<br/>5 strategies + page/section metadata]
    C --> D[indexing.py<br/>FAISS + BM25 + ParentDocumentRetriever]
    D --> E[retrieval.py<br/>dense · bm25 · mmr · RRF · CC<br/>rerank · multi-query · HyDE]
    F[fusion.py<br/>hand-written RRF + CC] --> E
    E --> G[graph.py<br/>LangGraph corrective-RAG agent]
    E --> H[evaluate.py + metrics.py<br/>gold set, Recall/MRR/nDCG, LLM judge]
    G --> H
    G --> I[app.py<br/>Streamlit UI]
    C --> I
```

| Module | What it does | Key LangChain pieces |
|---|---|---|
| `ingest.py` | download + parse page by page, cached as JSON | `PyMuPDFLoader`, `pymupdf4llm` |
| `chunkers.py` | 5 chunking strategies, every chunk gets `pages`, `section`, `n_tokens` | `TokenTextSplitter`, `RecursiveCharacterTextSplitter`, `SemanticChunker` |
| `chunk_view.py` | make chunking **visible**: stats, boundary maps, overlap highlighting | — |
| `indexing.py` | dense, BM25 (scientific tokenizer), MMR, small-to-big | `FAISS`, `BM25Retriever`, `ParentDocumentRetriever`, `CacheBackedEmbeddings` |
| `fusion.py` | RRF and convex combination written by hand | — |
| `retrieval.py` | one config-driven retriever: fusion, reranking, query transforms | `HuggingFaceCrossEncoder`, `with_structured_output` |
| `graph.py` | corrective-RAG agent | `StateGraph`, `@tool`, Pydantic structured output, `TavilySearch` |
| `evaluate.py` / `metrics.py` | harness, metrics, LLM judge, run logging | — |

## 1. See what each chunker does (start here)

```bash
streamlit run app.py                                      # "Chunk explorer" tab
python run.py chunks --paper 2210.11934 --page 3           # terminal version + markdown gallery
```

The explorer cuts the same paper with every strategy and shows a table of stats (chunk count,
token sizes, % of chunks that end mid-sentence or span two pages), the chosen page with each
chunk in its own color, overlap in yellow and `⟦#n⟧` where chunk *n* starts, a histogram of chunk
sizes, and each chunk's text with its pages and section. For hierarchical it shows the parent
(what the LLM gets) and its children (what gets embedded). `run.py chunks` also writes
`reports/chunk_gallery_<id>.md` that you can paste into the report.

| Strategy | How it cuts | What to look for in the explorer |
|---|---|---|
| `fixed` | every N tokens (`TokenTextSplitter`), optional overlap | cuts mid-word and mid-sentence; overlap shows as yellow |
| `structure` | one chunk per detected section; optional cap re-splits long ones | sizes vary a lot; References and Appendix become huge chunks |
| `semantic` | breaks where embedding similarity between neighbouring sentences drops | uneven sizes; "et al." and equations confuse its sentence splitter |
| `hierarchical` | embeds ~200-token children, returns their ~1500-token parent section | precise matching, but 5–7× more tokens sent to the LLM |

All sizes are in **tokens** (tiktoken `cl100k_base`), so sizes are comparable across strategies.

### Comparing parsers

```bash
python run.py parsers --paper 2210.11934 --page 1
```

Prints chars, parse time, detected headings and the raw text of one page for PyMuPDF and
pymupdf4llm. Things to look for: two-column text interleaved, ligatures (`ﬁ`), equations
flattened into noise, tables turned into number soup, and running headers repeated on every
page. pymupdf4llm emits markdown `#` headings, which the structure-aware chunker picks up directly.

## 2. Gold set

`data/gold.jsonl` has 10 starter questions covering every type (fact, exact_term, conceptual,
multi_paper, unanswerable). **They are marked `"verified": false`: check each page number
against the PDF.** Then grow it to 40–60:

```bash
python run.py draft-gold --n 40     # LLM drafts single-page questions -> data/gold_draft.jsonl
```

Review every draft, fix pages, set `"verified": true`, and append it. Write the multi-paper,
paraphrased and unanswerable questions yourself; LLMs tend to copy the wording of the page, which
makes dense retrieval look better than it is.

Relevance is judged at **(paper, page)** level: a chunk counts as a hit if it is from the right paper
and touches a gold page. That's what makes different chunkers comparable.

## 3. Reproduce every experiment

```bash
python run.py chunking      # section 4: every strategy in experiments.chunking, dense retriever fixed
python run.py retrieval     # section 5: every entry in experiments.retrieval (set the best chunker first)
python run.py sweep         # alpha sweep × 3 norms, RRF k sweep, depth 20 vs 100, split-half tuning
python run.py agent         # section 6: plain pipeline vs LangGraph agent on the whole gold set
python run.py eval --set retrieval.method=cc --set retrieval.alpha=0.3 --set eval.generation=true
```

Each run writes `runs/<time>_<kind>_<name>.json` containing the full config and every per-question
row, so any number can be traced back and re-run. Plots go to `reports/figures/`. Use
`--set key=value` to override anything in `configs/base.yaml`.

## 4. The agent

```mermaid
graph TD
    S([start]) --> route
    route -- corpus --> retrieve
    route -- "arXiv id not indexed" --> fetch_paper --> retrieve
    route -- web --> web_search
    route -- direct --> generate
    retrieve --> grade
    grade -- "≥ min_relevant" --> generate
    grade -- "too few, retries left" --> rewrite --> retrieve
    grade -- "still too few" --> web_search --> generate
    generate --> check_grounded
    check_grounded -- grounded --> E([end])
    check_grounded -- "not grounded (once)" --> generate
    check_grounded -- "still not grounded" --> E
```

Demo questions for the video:

| Should trigger | Example |
|---|---|
| query rewrite | "how do u mix keyword + vector search scores" (vague, no technical terms) |
| web fallback | "Which embedding model tops the MTEB leaderboard right now?" |
| fetch_paper tool | "What does 2312.10997 say about modular RAG?" (if you removed it from the corpus) |
| "I don't know" | "What latency did CRAG report on a TPU v5?" |

Set `LANGSMITH_TRACING=true` in `.env` to see every run's path in LangSmith. The UI also shows the
path, LLM call count, each chunk's score, its dense/BM25 ranks and whether the grader kept it.

## Notes and gotchas found while building this

- **`keep_separator="end"`** on the recursive splitter. The default puts `". "` at the *start* of the next chunk.
- **Okapi BM25 idf is 0** for a term in exactly half the chunks, and floored for more common ones. A tiny test corpus makes BM25 look broken; the real corpus is fine.
- **BM25 tokenization** matters for scientific text: `sci_tokenize` keeps `gpt-4`, `bge-reranker`, `28.4` whole *and* adds their parts.
- **CC with a single BM25 hit:** min-max gives a zero range; that hit is treated as the best (1.0), and docs missing from a list get the floor (0).
- `langchain-community` and `langchain-experimental` print deprecation warnings in recent versions; the classes used here still work.
- tiktoken downloads its encoding file on first use, so the first run needs internet.
