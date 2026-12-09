"""BM25 tokenizer + Index + Retriever with offline fake embeddings."""
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from paperpal.indexing import Index, sci_tokenize
from paperpal.retrieval import Retriever

TEXTS = [
    "BM25 ranks documents by term frequency and inverse document frequency.",
    "Dense passage retrieval uses a dual encoder trained with in-batch negatives.",
    "Reciprocal rank fusion combines rankings using only ranks, with k = 60.",
    "The Transformer uses multi-head self-attention with 8 heads.",
    "Cross-encoder rerankers such as bge-reranker score query and passage jointly.",
    "HyDE embeds a hypothetical answer instead of the question.",
]
DOCS = [Document(page_content=t, metadata={"chunk_id": f"c{i}", "paper_id": "p", "pages": [i + 1]})
        for i, t in enumerate(TEXTS)]


def test_sci_tokenize_keeps_terms_and_parts():
    toks = sci_tokenize("Does the bge-reranker beat GPT-4 at 28.4 BLEU?")
    assert {"bge-reranker", "bge", "reranker", "gpt-4", "gpt", "4", "28.4", "bleu"} <= set(toks)
    assert "the" not in toks


def test_bm25_finds_exact_terms():
    idx = Index(DOCS, DeterministicFakeEmbedding(size=32))
    assert idx.bm25_search("in-batch negatives", 3)[0][0] == "c1"
    assert idx.bm25_search("bge reranker", 3)[0][0] == "c4"
    assert idx.bm25_upper_bound("in-batch negatives") > idx.bm25_search("in-batch negatives", 1)[0][1]


def test_hybrid_methods_return_k_docs_with_source_ranks():
    idx = Index(DOCS, DeterministicFakeEmbedding(size=32))
    for method in ("dense", "bm25", "mmr", "rrf", "cc"):
        r = Retriever(idx, {"method": method, "k": 3, "depth": 6, "alpha": 0.5, "norm": "theoretical"})
        docs = r.search("reciprocal rank fusion k")
        assert 1 <= len(docs) <= 3
        if method in ("rrf", "cc"):
            assert "dense_rank" in docs[0].metadata and "bm25_rank" in docs[0].metadata
    # with alpha=0 CC is pure BM25, so the exact-term doc must win
    r = Retriever(idx, {"method": "cc", "k": 1, "depth": 6, "alpha": 0.0, "norm": "minmax"})
    assert r.search("reciprocal rank fusion")[0].metadata["chunk_id"] == "c2"


def test_index_add():
    idx = Index(DOCS[:3], DeterministicFakeEmbedding(size=32))
    idx.add(DOCS[3:])
    assert len(idx.docs) == 6 and idx.bm25_search("Transformer heads", 1)[0][0] == "c3"
