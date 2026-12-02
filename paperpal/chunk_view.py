"""Make chunking visible: stats per strategy, chunk boundaries drawn on a page,
overlap highlighted, and a markdown gallery for the report."""
from __future__ import annotations

import html

import numpy as np
from langchain_core.documents import Document

from .chunkers import child_splitter, chunk_paper
from .ingest import paper_text

# Defaults used by the explorer when no config grid is given
DEFAULT_SHOWCASE = {
    "fixed": {"chunk_size": 256, "chunk_overlap": 25},
    "structure": {"max_tokens": None},
    "semantic": {"threshold_type": "percentile", "threshold_amount": 95, "min_chunk_size": 200},
    "hierarchical": {"parent_tokens": 1500, "child_tokens": 200},
}

PALETTE = ["#cfe8ff", "#d9f5d0", "#f3dcff", "#ffe1cc"]  # alternate chunk colors
OVERLAP = "#ffe066"                                       # text that belongs to 2+ chunks


def overlap_chars(prev: Document | None, cur: Document) -> int:
    """Number of characters at the start of `cur` that repeat the end of `prev` (0 if none)."""
    if prev is None:
        return 0
    return max(0, prev.metadata["end"] - cur.metadata["start"])


def chunk_stats(docs: list[Document]) -> dict:
    """Summary row for the explorer: chunk count, token size stats, and how often chunks span
    2+ pages or end mid-sentence (a rough sign the strategy cuts through natural units).
    """
    toks = np.array([d.metadata["n_tokens"] for d in docs])
    cross_page = sum(len(d.metadata["pages"]) > 1 for d in docs)
    ends_mid_sentence = sum(not d.page_content.rstrip().endswith((".", "?", "!", ":")) for d in docs)
    return {
        "chunks": len(docs),
        "mean_tokens": round(float(toks.mean()), 1),
        "median_tokens": int(np.median(toks)),
        "min_tokens": int(toks.min()),
        "max_tokens": int(toks.max()),
        "spans_2+_pages": f"{cross_page / len(docs):.0%}",
        "ends_mid_sentence": f"{ends_mid_sentence / len(docs):.0%}",
        "sections_seen": len({d.metadata["section"] for d in docs}),
    }


def children_of(parent: Document, params: dict) -> list[str]:
    """Child chunks the hierarchical strategy would embed for this parent, using the same splitter as indexing."""
    return child_splitter(params).split_text(parent.page_content)


def page_segments(docs: list[Document], text: str, page_starts: list[int], page: int):
    """Split one page into segments; each segment lists the chunk indexes covering it."""
    a = page_starts[page - 1]
    b = page_starts[page] - 2 if page < len(page_starts) else len(text)
    cuts = {a, b}
    for d in docs:
        for x in (d.metadata["start"], d.metadata["end"]):
            if a < x < b:
                cuts.add(x)
    cuts = sorted(cuts)
    segs = []
    for s, e in zip(cuts, cuts[1:]):
        covering = [d.metadata["chunk_index"] for d in docs if d.metadata["start"] < e and d.metadata["end"] > s]
        segs.append((s, e, covering))
    return segs


def page_html(docs, text, page_starts, page) -> str:
    """Page text with each chunk in its own color, overlaps in yellow, and a #n marker where a chunk starts."""
    starts = {d.metadata["start"]: d.metadata["chunk_index"] for d in docs}
    parts = []
    for s, e, cov in page_segments(docs, text, page_starts, page):
        if s in starts:
            parts.append(f'<b style="color:#c00;background:#fff">⟦#{starts[s]}⟧</b>')
        body = html.escape(text[s:e])
        if not cov:
            parts.append(f'<span style="color:#888">{body}</span>')  # not in any chunk (e.g. stripped whitespace)
        else:
            bg = OVERLAP if len(cov) > 1 else PALETTE[cov[0] % len(PALETTE)]
            parts.append(f'<span style="background:{bg};color:#111">{body}</span>')
    return ('<div style="white-space:pre-wrap;font-family:Georgia,serif;font-size:13px;line-height:1.55;'
            'max-height:520px;overflow:auto;padding:12px;border:1px solid #ccc;background:#fff;color:#111">'
            + "".join(parts) + "</div>")


def page_text_marked(docs, text, page_starts, page) -> str:
    """Terminal/markdown version: ⟦#3⟧ where chunk 3 starts, ⟦/#3⟧ where it ends."""
    marks: dict[int, list[str]] = {}
    for d in docs:
        i, s, e = d.metadata["chunk_index"], d.metadata["start"], d.metadata["end"]
        marks.setdefault(s, []).append(f"⟦#{i}⟧")
        marks.setdefault(e, []).insert(0, f"⟦/#{i}⟧")
    a = page_starts[page - 1]
    b = page_starts[page] - 2 if page < len(page_starts) else len(text)
    out, pos = [], a
    for x in sorted(k for k in marks if a <= k <= b):
        out.append(text[pos:x])
        out.append("".join(marks[x]))
        pos = x
    out.append(text[pos:b])
    return "".join(out)


def run_showcase(paper: dict, strategies: dict[str, dict], embeddings=None) -> dict[str, list[Document]]:
    """Chunk one paper with each strategy in `strategies` ({name: params}) and return {name: docs}.
    Semantic is skipped when no embeddings model is given.
    """
    out = {}
    for name, params in strategies.items():
        if name == "semantic" and embeddings is None:
            continue
        out[name] = chunk_paper(paper, name, params, embeddings)
    return out


def gallery_markdown(paper: dict, results: dict[str, list[Document]], page: int = 2, n_show: int = 3,
                     params: dict | None = None) -> str:
    """A markdown 'what does each chunker produce' page you can paste into the report."""
    text, starts = paper_text(paper)
    md = [f"# Chunk gallery: {paper['title']} ({paper['paper_id']}, parser={paper.get('parser')})\n"]
    md.append("| strategy | " + " | ".join(chunk_stats(next(iter(results.values()))).keys()) + " |")
    md.append("|---" * (len(chunk_stats(next(iter(results.values())))) + 1) + "|")
    for name, docs in results.items():
        md.append(f"| {name} | " + " | ".join(str(v) for v in chunk_stats(docs).values()) + " |")

    for name, docs in results.items():
        md.append(f"\n## {name}\n")
        prev = None
        for d in docs[:n_show]:
            m = d.metadata
            ov = overlap_chars(prev, d)
            md.append(f"**chunk #{m['chunk_index']}** · pages {m['pages']} · section *{m['section']}* · "
                      f"{m['n_tokens']} tokens" + (f" · overlaps previous by {ov} chars" if ov else ""))
            snippet = d.page_content[:600].replace("\n", " ")
            md.append(f"\n> {snippet}{' …' if len(d.page_content) > 600 else ''}\n")
            if name == "hierarchical" and params:
                kids = children_of(d, params.get("hierarchical", {}))
                md.append(f"  ↳ {len(kids)} child chunks are embedded for search; first child: "
                          f"\"{kids[0][:150].strip()}…\"\n")
            prev = d
        md.append(f"<details><summary>Boundaries on page {page}</summary>\n\n```text\n"
                  f"{page_text_marked(docs, text, starts, page)[:4000]}\n```\n</details>\n")
    return "\n".join(md)
