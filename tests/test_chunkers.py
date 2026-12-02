"""Chunkers on a synthetic 3-page 'paper' (no PDF or API needed)."""
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from paperpal.chunkers import chunk_paper, find_headings, section_spans
from paperpal.ingest import paper_text
from paperpal.metrics import retrieval_metrics

SENT = "Hybrid retrieval combines lexical and semantic signals for better recall. "
PAPER = {
    "paper_id": "0000.00001",
    "title": "A Fake Paper",
    "pages": [
        "A Fake Paper\nJane Doe\nAbstract\n" + SENT * 20 + "\n1 Introduction\n" + SENT * 30,
        "2 Method\n" + "BM25 uses term frequency and inverse document frequency. " * 40,
        "3 Results\n" + "The convex combination reached 0.42 nDCG@10 on the test set. " * 40 + "\nReferences\n[1] X.",
    ],
}


@pytest.mark.parametrize("strategy,params", [
    ("fixed", {"chunk_size": 128, "chunk_overlap": 16}),
    ("structure", {"max_tokens": None}),
    ("structure", {"max_tokens": 200}),
    ("hierarchical", {"parent_tokens": 400}),
])
def test_chunks_cover_text_and_map_to_pages(strategy, params):
    docs = chunk_paper(PAPER, strategy, params)
    text, _ = paper_text(PAPER)
    assert docs, "no chunks produced"
    for d in docs:
        m = d.metadata
        assert m["strategy"] == strategy and m["paper_id"] == "0000.00001"
        assert 1 <= m["pages"][0] <= m["pages"][-1] <= 3
        assert d.page_content.strip()[:20] in text[m["start"]:m["end"] + 1]  # offsets point at the chunk
    assert docs[-1].metadata["pages"][-1] == 3  # last chunk reaches the last page


def test_fixed_respects_size_and_overlap():
    docs = chunk_paper(PAPER, "fixed", {"chunk_size": 128, "chunk_overlap": 16})
    assert max(d.metadata["n_tokens"] for d in docs) <= 130
    assert docs[1].metadata["start"] < docs[0].metadata["end"]  # overlap -> next chunk starts inside previous


def test_headings_detected_and_sections_attached():
    names = [h for h, _ in find_headings(paper_text(PAPER)[0])]
    assert {"Abstract", "1 Introduction", "2 Method", "3 Results", "References"} <= set(names)
    docs = chunk_paper(PAPER, "structure", {})
    assert any(d.metadata["section"] == "2 Method" for d in docs)


def test_structure_never_orphans_a_heading():
    docs = chunk_paper(PAPER, "structure", {"max_tokens": 200})
    assert min(d.metadata["n_tokens"] for d in docs) >= 20


def test_tiny_sections_are_merged():
    text = "1 Introduction\n" + SENT * 20 + "\n2 Table Row\nshort\n3 Method\n" + SENT * 20
    names = [n for n, _, _ in section_spans(text)]
    assert "2 Table Row" not in names


def test_semantic_with_fake_embeddings():
    docs = chunk_paper(PAPER, "semantic", {"threshold_amount": 80}, DeterministicFakeEmbedding(size=32))
    assert len(docs) >= 2 and all(d.metadata["pages"] for d in docs)


def test_page_level_metrics_are_chunker_independent():
    ev = [{"paper_id": "0000.00001", "pages": [2]}]
    for strategy in ("fixed", "structure"):
        docs = chunk_paper(PAPER, strategy, {"chunk_size": 128})
        hit = [d.metadata for d in docs if 2 in d.metadata["pages"]][:1]
        assert retrieval_metrics(hit, ev)["recall@5"] == 1.0
