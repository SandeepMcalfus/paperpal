"""One Retriever class, driven entirely by the `retrieval:` block of the config."""
from __future__ import annotations

from langchain_core.documents import Document


class Retriever:
    """Turns a question into a ranked list of chunks. Everything is driven by the `retrieval:` config:
    method (dense | bm25 | mmr).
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
