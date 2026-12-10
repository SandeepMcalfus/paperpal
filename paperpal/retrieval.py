"""One Retriever class, driven entirely by the `retrieval:` block of the config."""
from __future__ import annotations

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from .fusion import convex, rrf, top


# Structured output for multi-query: the LLM's alternative phrasings.
# (No class docstring: LangChain sends it to the LLM as the schema description.)
class Queries(BaseModel):
    queries: list[str] = Field(description="3 alternative phrasings of the question for searching research papers")


class Retriever:
    """Turns a question into a ranked list of chunks. Everything is driven by the `retrieval:` config:
    method (dense | bm25 | mmr | rrf | cc), optional query transform (multi_query | hyde) and optional reranker.
    """
    def __init__(self, index, rcfg: dict, llm=None):
        """Wrap an index with the `retrieval:` config block. `llm` is only needed for multi_query and hyde."""
        self.index, self.cfg, self.llm = index, rcfg, llm
        self._reranker = None
        self.llm_calls = 0          # LLM calls made by query transforms (for cost accounting)
        self.last_sources: dict = {}  # per-retriever ranks of the last query (shown in the UI)

    # ------------------------------------------------------------ one query -> ranked ids
    def candidates(self, query: str, dense_query: str | None = None, n: int | None = None) -> list[tuple[str, float]]:
        """Run one query through the configured method and return ranked (chunk_id, score) pairs.
        `dense_query` replaces the text sent to the dense side (used by HyDE); BM25 always uses `query`.
        For rrf/cc it fuses dense and BM25 results and stores each side's ranks in `last_sources`.
        Returns more than k candidates when a reranker is configured, so the reranker has a pool to reorder.
        """
        c = self.cfg
        n = n or (max(c["k"], c.get("rerank_top", 30)) if c.get("rerank") else c["k"])
        dq = dense_query or query
        method = c["method"]

        if method == "dense":
            return self.index.dense(dq, n)
        if method == "bm25":
            return self.index.bm25_search(query, n)
        if method == "mmr":
            return self.index.mmr(dq, n)
        if method in ("rrf", "cc"):
            depth = c.get("depth", 50)
            d = self.index.dense(dq, depth)
            s = self.index.bm25_search(query, depth)
            self.last_sources = {
                "dense_rank": {i: r for r, (i, _) in enumerate(d, 1)},
                "bm25_rank": {i: r for r, (i, _) in enumerate(s, 1)},
            }
            if method == "rrf":
                fused = rrf([[i for i, _ in d], [i for i, _ in s]], k=c.get("rrf_k", 60))
            else:
                fused = convex(
                    dict(d), dict(s), alpha=c.get("alpha", 0.5), norm=c.get("norm", "minmax"),
                    dense_bounds=(-1.0, 1.0), sparse_bounds=(0.0, self.index.bm25_upper_bound(query) or 1.0),
                )
            return top(fused, n)
        raise ValueError(f"unknown retrieval method {method!r}")

    # ------------------------------------------------------------ query transformations
    def _multi_query(self, question: str) -> list[str]:
        """Ask the LLM (1 call) for 3 rephrasings of the question; returns the original plus the rephrasings."""
        self.llm_calls += 1
        out = self.llm.with_structured_output(Queries).invoke(
            f"Rewrite this question in 3 different ways that would match wording in research papers "
            f"(use synonyms, expand acronyms, name likely methods/datasets).\nQuestion: {question}"
        )
        return [question] + out.queries[:3]

    def _hyde(self, question: str) -> str:
        """HyDE: ask the LLM (1 call) to write a fake answer paragraph, which is then embedded instead of the question."""
        self.llm_calls += 1
        return self.llm.invoke(
            f"Write a short, technical paragraph (about 100 words) from a research paper that answers:\n{question}"
        ).content

    # ------------------------------------------------------------ reranking
    def _rerank(self, question: str, ranked: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Re-score the top `rerank_top` candidates with a cross-encoder and sort by that score.
        The cross-encoder model is loaded lazily on first use and then reused.
        """
        if self._reranker is None:
            from langchain_community.cross_encoders import HuggingFaceCrossEncoder

            self._reranker = HuggingFaceCrossEncoder(model_name=self.cfg["rerank"])
        pool = ranked[: self.cfg.get("rerank_top", 30)]
        scores = self._reranker.score([(question, self.index.docs[i].page_content) for i, _ in pool])
        return sorted(zip([i for i, _ in pool], map(float, scores)), key=lambda x: -x[1])

    # ------------------------------------------------------------ public
    def search(self, question: str) -> list[Document]:
        """Full retrieval for one question: query transform -> candidates -> optional rerank -> top k.
        Returns copies of the chunks with `score`, `rank` and (for hybrid methods) per-retriever ranks in metadata.
        """
        qt = self.cfg.get("query_transform", "none")
        if qt == "multi_query":
            lists = [self.candidates(q) for q in self._multi_query(question)]
            ranked = top(rrf([[i for i, _ in l] for l in lists]), max(len(l) for l in lists))
        elif qt == "hyde":
            ranked = self.candidates(question, dense_query=self._hyde(question))
        else:
            ranked = self.candidates(question)

        if self.cfg.get("rerank"):
            ranked = self._rerank(question, ranked)

        out = []
        for rank, (cid, score) in enumerate(ranked[: self.cfg["k"]], 1):
            d = self.index.docs[cid]
            meta = {**d.metadata, "score": round(score, 4), "rank": rank}
            for src, ranks in self.last_sources.items():
                meta[src] = ranks.get(cid)  # None = this retriever didn't return it
            out.append(Document(page_content=d.page_content, metadata=meta))
        return out

    def pop_llm_calls(self) -> int:
        """Return how many LLM calls query transforms made since the last pop, and reset the counter."""
        n, self.llm_calls = self.llm_calls, 0
        return n
