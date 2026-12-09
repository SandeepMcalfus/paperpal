"""One Retriever class, driven entirely by the `retrieval:` block of the config."""
from __future__ import annotations

from langchain_core.documents import Document

from .fusion import convex, rrf, top


class Retriever:
    """Turns a question into a ranked list of chunks. Everything is driven by the `retrieval:` config:
    method (dense | bm25 | mmr | rrf | cc).
    """
    def __init__(self, index, rcfg: dict, llm=None):
        """Wrap an index with the `retrieval:` config block."""
        self.index, self.cfg, self.llm = index, rcfg, llm
        self.llm_calls = 0          # LLM calls made during retrieval (for cost accounting)
        self.last_sources: dict = {}  # per-retriever ranks of the last query (shown in the UI)

    # ------------------------------------------------------------ one query -> ranked ids
    def candidates(self, query: str, dense_query: str | None = None, n: int | None = None) -> list[tuple[str, float]]:
        """Run one query through the configured method and return ranked (chunk_id, score) pairs.
        `dense_query` replaces the text sent to the dense side; BM25 always uses `query`.
        For rrf/cc it fuses dense and BM25 results and stores each side's ranks in `last_sources`.
        """
        c = self.cfg
        n = n or c["k"]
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

    # ------------------------------------------------------------ public
    def search(self, question: str) -> list[Document]:
        """Full retrieval for one question: candidates -> top k.
        Returns copies of the chunks with `score`, `rank` and (for hybrid methods) per-retriever ranks in metadata.
        """
        ranked = self.candidates(question)

        out = []
        for rank, (cid, score) in enumerate(ranked[: self.cfg["k"]], 1):
            d = self.index.docs[cid]
            meta = {**d.metadata, "score": round(score, 4), "rank": rank}
            for src, ranks in self.last_sources.items():
                meta[src] = ranks.get(cid)  # None = this retriever didn't return it
            out.append(Document(page_content=d.page_content, metadata=meta))
        return out

    def pop_llm_calls(self) -> int:
        """Return how many LLM calls retrieval made since the last pop, and reset the counter."""
        n, self.llm_calls = self.llm_calls, 0
        return n
