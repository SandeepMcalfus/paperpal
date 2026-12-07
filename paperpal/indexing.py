"""Indexes. Each exposes the same small interface the retriever uses:

    dense(q, n) / bm25_search(q, n) / mmr(q, n) -> [(chunk_id, score), ...]
    docs: {chunk_id: Document}, paper_ids, add(docs), size_info()
"""
from __future__ import annotations

import re
import time
import warnings

import numpy as np
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document

# ---------------------------------------------------------------- BM25 tokenizer
# Scientific text: keep "gpt-4", "bge-reranker", "28.4", "top-k" as tokens AND add their parts,
# so "BM25" matches "bm25" and "cross-encoder" matches "cross encoder".
_STOP = set(
    "a an and are as at be by can could do does did for from has have how i in is it its of on or "
    "that the their this to was were what when where which who why with vs versus".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")


def sci_tokenize(text: str) -> list[str]:
    """Lowercase BM25 tokenizer for scientific text: drops stopwords, keeps compound terms
    like "gpt-4" or "top-k" whole, and also adds their hyphen/slash-separated parts.
    """
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in _STOP:
            continue
        out.append(tok)
        if "-" in tok or "/" in tok:
            out.extend(p for p in re.split(r"[-/]", tok) if p and p not in _STOP)
    return out


# LangChain warns that normalize_L2 "is not applicable" for inner product, but it still normalizes,
# which turns inner product into cosine similarity. Silence the misleading warning.
warnings.filterwarnings("ignore", message="Normalizing L2 is not applicable")


class Index:
    """FAISS (cosine via normalized inner product) + LangChain BM25Retriever over the same chunks."""

    def __init__(self, docs: list[Document], embeddings):
        """Embed every chunk into FAISS (calls the embeddings model) and build BM25 over the same chunks.
        Records the total build time in `build_seconds`.
        """
        self.embeddings = embeddings
        self.docs = {d.metadata["chunk_id"]: d for d in docs}
        t0 = time.perf_counter()
        self.vs = FAISS.from_documents(
            docs,
            embeddings,
            ids=list(self.docs),
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
            normalize_L2=True,
        )
        self._build_bm25()
        self.build_seconds = time.perf_counter() - t0

    def _build_bm25(self):
        """(Re)build the BM25 retriever from all current chunks using `sci_tokenize`."""
        self.bm25 = BM25Retriever.from_documents(list(self.docs.values()), preprocess_func=sci_tokenize)

    @property
    def paper_ids(self) -> set[str]:
        """IDs of every paper that has at least one chunk in the index."""
        return {d.metadata["paper_id"] for d in self.docs.values()}

    def add(self, docs: list[Document]) -> None:
        """Add new chunks to FAISS (embeds them) and rebuild BM25 so both stay in sync."""
        self.vs.add_documents(docs, ids=[d.metadata["chunk_id"] for d in docs])
        self.docs.update({d.metadata["chunk_id"]: d for d in docs})
        self._build_bm25()  # rank_bm25 has no incremental add; rebuilding is cheap

    # ---- search
    def dense(self, query: str, n: int) -> list[tuple[str, float]]:
        """Top-n chunks by cosine similarity to the embedded query, as (chunk_id, score) pairs."""
        hits = self.vs.similarity_search_with_score(query, k=n)
        return [(d.metadata["chunk_id"], float(s)) for d, s in hits]

    def bm25_search(self, query: str, n: int) -> list[tuple[str, float]]:
        """Top-n chunks by BM25 score, as (chunk_id, score) pairs; chunks scoring 0 are dropped."""
        scores = self.bm25.vectorizer.get_scores(sci_tokenize(query))
        order = np.argsort(scores)[::-1][:n]
        return [(self.bm25.docs[i].metadata["chunk_id"], float(scores[i])) for i in order if scores[i] > 0]

    def bm25_upper_bound(self, query: str) -> float:
        """Theoretical max BM25 for this query: each term contributes at most idf * (k1 + 1)."""
        v = self.bm25.vectorizer
        return sum(v.idf.get(t, 0.0) for t in set(sci_tokenize(query))) * (v.k1 + 1)

    def mmr(self, query: str, n: int, lambda_mult: float = 0.5) -> list[tuple[str, float]]:
        """Maximal Marginal Relevance: n chunks that are relevant but not redundant with each other.
        MMR gives only an order, so the score is 1/rank. lambda_mult=1 is pure relevance, 0 pure diversity.
        """
        docs = self.vs.max_marginal_relevance_search(query, k=n, fetch_k=max(50, 4 * n), lambda_mult=lambda_mult)
        return [(d.metadata["chunk_id"], 1.0 / (r + 1)) for r, d in enumerate(docs)]  # MMR returns an order, not scores

    def size_info(self) -> dict:
        """Index size stats for reports: number of chunks, vector dimension, and approximate MB of vectors and text."""
        n, dim = self.vs.index.ntotal, self.vs.index.d
        return {
            "n_chunks": len(self.docs),
            "dim": dim,
            "vectors_mb": round(n * dim * 4 / 1e6, 2),
            "text_mb": round(sum(len(d.page_content) for d in self.docs.values()) / 1e6, 2),
        }


class ParentChildIndex:
    """Small-to-big with LangChain's ParentDocumentRetriever: search small child chunks,
    return the big parent section. Dense only (that's what the chunking study holds fixed)."""

    def __init__(self, parents: list[Document], embeddings, params: dict):
        """Set up an empty FAISS store for the children plus an in-memory store for the parents, then add
        the parents (each is split into children with `child_splitter(params)` and the children are embedded).
        """
        import faiss
        from langchain_classic.retrievers import ParentDocumentRetriever
        from langchain_classic.storage import InMemoryStore
        from langchain_community.docstore.in_memory import InMemoryDocstore

        from .chunkers import child_splitter

        self.embeddings = embeddings
        self.params = params
        t0 = time.perf_counter()
        dim = len(embeddings.embed_query("dimension probe"))
        vs = FAISS(
            embedding_function=embeddings,
            index=faiss.IndexFlatIP(dim),
            docstore=InMemoryDocstore(),
            index_to_docstore_id={},
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
            normalize_L2=True,
        )
        self.retriever = ParentDocumentRetriever(
            vectorstore=vs, docstore=InMemoryStore(), child_splitter=child_splitter(params)
        )
        self.docs: dict[str, Document] = {}
        self.add(parents)
        self.build_seconds = time.perf_counter() - t0

    @property
    def paper_ids(self) -> set[str]:
        """IDs of every paper that has at least one parent section in the index."""
        return {d.metadata["paper_id"] for d in self.docs.values()}

    def add(self, parents: list[Document]) -> None:
        """Split the parent sections into children, embed the children, and store the parents by chunk_id."""
        self.retriever.add_documents(parents, ids=[p.metadata["chunk_id"] for p in parents])
        self.docs.update({p.metadata["chunk_id"]: p for p in parents})

    def dense(self, query: str, n: int) -> list[tuple[str, float]]:
        """Search the children, return their top-n distinct parents as (chunk_id, 1/rank) pairs.
        Fetches extra children (4n, at least 20) because several children can share one parent.
        """
        self.retriever.search_kwargs = {"k": max(20, 4 * n)}  # several children may share a parent
        parents = self.retriever.invoke(query)[:n]
        return [(p.metadata["chunk_id"], 1.0 / (r + 1)) for r, p in enumerate(parents)]

    def bm25_search(self, query, n):
        """Not supported: this index is dense only. `mmr` and `bm25_upper_bound` raise the same error."""
        raise NotImplementedError("hierarchical is evaluated with dense retrieval only")

    mmr = bm25_search
    bm25_upper_bound = bm25_search

    def size_info(self) -> dict:
        """Index size stats: parents (n_chunks), embedded children, vector dimension, and approximate MB."""
        vs = self.retriever.vectorstore
        return {
            "n_chunks": len(self.docs),
            "n_children": vs.index.ntotal,
            "dim": vs.index.d,
            "vectors_mb": round(vs.index.ntotal * vs.index.d * 4 / 1e6, 2),
            "text_mb": round(sum(len(d.page_content) for d in self.docs.values()) / 1e6, 2),
        }


def build_index(docs: list[Document], cfg: dict, embeddings):
    """Build the right index for the configured chunking strategy: a ParentChildIndex for
    hierarchical (or its old name parent_child), otherwise a FAISS + BM25 `Index`.
    """
    if cfg["chunking"]["strategy"] in ("hierarchical", "parent_child"):
        return ParentChildIndex(docs, embeddings, cfg["chunking"].get("params") or {})
    return Index(docs, embeddings)
