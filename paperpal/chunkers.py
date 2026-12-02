"""Four chunking strategies (fixed, structure, semantic, hierarchical) built on LangChain splitters.

Every strategy returns LangChain `Document`s with the same metadata:
    paper_id, title, strategy, chunk_index, chunk_id,
    start, end         -> char offsets in the paper's full text
    pages              -> list of 1-based pages the chunk touches
    section            -> detected section heading the chunk starts in
    n_tokens           -> tiktoken (cl100k) length

Because `pages` is computed from char offsets, a gold label like
"paper 2210.11934, page 5" scores every chunker fairly, whatever its boundaries.
"""
from __future__ import annotations

import re
from bisect import bisect_right

import tiktoken
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter

from .ingest import paper_text

STRATEGIES = ("fixed", "structure", "semantic", "hierarchical")
ALIASES = {"parent_child": "hierarchical"}  # old name, still accepted
ENC = tiktoken.get_encoding("cl100k_base")


def n_tokens(text: str) -> int:
    """Token count with tiktoken cl100k_base, the unit every chunk size in this project is measured in."""
    return len(ENC.encode(text, disallowed_special=()))


# --------------------------------------------------------------------------- sections
_KNOWN = (
    r"abstract|introduction|related work|background|preliminaries|methods?|methodology|approach|"
    r"experiments?|experimental setup|results|evaluation|analysis|discussion|conclusions?|"
    r"limitations|references|bibliography|acknowledge?ments?|appendix"
)
# "3 Method", "3.2 Hybrid Retrieval", "IV. RESULTS"
_NUMBERED = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,2}|[IVX]{1,4})\.?\s+[A-Z][A-Za-z\-:,&' ]{2,70}$")
_KEYWORD = re.compile(rf"^(?:\d{{1,2}}\.?\s+)?(?:{_KNOWN})$", re.I)


def find_headings(text: str) -> list[tuple[str, int]]:
    """Heuristic heading detector: markdown '#' lines (pymupdf4llm), numbered headings,
    or a known section name alone on a line. Returns (heading, char_offset)."""
    found, pos = [("Preamble", 0)], 0
    for line in text.splitlines(keepends=True):
        raw = line.strip()
        clean = raw.lstrip("#").replace("**", "").strip()
        if clean and len(clean.split()) <= 8:
            if raw.startswith("#") or _NUMBERED.match(clean) or _KEYWORD.match(clean):
                found.append((clean, pos))
        pos += len(line)
    return found


def section_spans(text: str, min_tokens: int = 40) -> list[tuple[str, int, int]]:
    """(name, start, end) per section. Tiny sections (usually false-positive headings
    such as a table row) are merged into the previous section."""
    marks = find_headings(text)
    spans = [(n, s, marks[i + 1][1] if i + 1 < len(marks) else len(text)) for i, (n, s) in enumerate(marks)]
    merged: list[tuple[str, int, int]] = []
    for name, s, e in spans:
        if merged and n_tokens(text[s:e]) < min_tokens:
            pname, ps, _ = merged[-1]
            merged[-1] = (pname, ps, e)
        else:
            merged.append((name, s, e))
    if len(merged) > 1 and n_tokens(text[merged[0][1] : merged[0][2]]) < min_tokens:
        _, s0, _ = merged.pop(0)
        n1, _, e1 = merged[0]
        merged[0] = (n1, s0, e1)
    return merged


# --------------------------------------------------------------------------- helpers
def locate(pieces: list[str], text: str) -> list[tuple[int, int]]:
    """Find each chunk's (start, end) in the source text. Splitters return strings,
    so we search forward from the previous chunk (works with overlap too)."""
    spans, cursor = [], 0
    for p in pieces:
        s = text.find(p, cursor)
        if s < 0:  # SemanticChunker re-joins sentences with spaces -> match on a prefix
            for probe_len in (60, 25):
                probe = p.strip()[:probe_len]
                s = text.find(probe, cursor) if probe else -1
                if s >= 0:
                    break
        if s < 0:
            s = cursor
        spans.append((s, min(s + len(p), len(text))))
        cursor = s + 1
    return spans


def recursive_splitter(chunk_tokens: int, overlap_tokens: int = 0) -> RecursiveCharacterTextSplitter:
    """Paragraph -> line -> sentence -> word, measured in tokens so it's comparable to `fixed`."""
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=chunk_tokens,
        chunk_overlap=overlap_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",  # keep the period with its sentence, not at the start of the next chunk
    )


def child_splitter(params: dict) -> RecursiveCharacterTextSplitter:
    """Splitter for the small child chunks of the hierarchical strategy (default 200 tokens, 20 overlap)."""
    return recursive_splitter(params.get("child_tokens", 200), params.get("child_overlap", 20))


def _split_sections(text, sections, max_tokens, overlap):
    """Turn detected sections into chunks; shared by the structure and hierarchical strategies.

    Each section becomes one chunk. If max_tokens is set and a section is longer, it is re-split
    with the recursive splitter, and any piece under 20 tokens (usually a lone heading) is merged
    into its neighbour. Returns (pieces, spans) with spans as char offsets into `text`.
    """
    pieces, spans = [], []
    for _, s, e in sections:
        body = text[s:e]
        lead = len(body) - len(body.lstrip())
        body = body.strip()
        s += lead
        if not body:
            continue
        if max_tokens and n_tokens(body) > max_tokens:
            sub = recursive_splitter(max_tokens, overlap).split_text(body)
            merged: list[tuple[int, int]] = []
            for a, b in locate(sub, body):  # don't leave a heading alone as a 2-token chunk
                if merged and n_tokens(body[merged[-1][0]:merged[-1][1]]) < 20:
                    merged[-1] = (merged[-1][0], b)
                else:
                    merged.append((a, b))
            if len(merged) > 1 and n_tokens(body[merged[-1][0]:merged[-1][1]]) < 20:
                tail = merged.pop()
                merged[-1] = (merged[-1][0], tail[1])
            for a, b in merged:
                pieces.append(body[a:b])
                spans.append((s + a, s + b))
        else:
            pieces.append(body)
            spans.append((s, s + len(body)))
    return pieces, spans


# --------------------------------------------------------------------------- main entry
def chunk_paper(paper: dict, strategy: str, params: dict | None = None, embeddings=None) -> list[Document]:
    """Split one paper with the given strategy and return Documents with the metadata listed above.

    strategy: fixed | structure | semantic | hierarchical ("parent_child" is accepted as an alias).
    params: strategy settings, e.g. {"chunk_size": 512} for fixed or {"max_tokens": 1024} for structure.
    embeddings: required only for semantic chunking. For hierarchical this returns the parent
    sections; the child split happens in indexing.py.
    """
    params = params or {}
    strategy = ALIASES.get(strategy, strategy)
    text, page_starts = paper_text(paper)
    sections = section_spans(text)

    if strategy == "fixed":
        splitter = TokenTextSplitter(
            encoding_name="cl100k_base",
            chunk_size=params.get("chunk_size", 512),
            chunk_overlap=params.get("chunk_overlap", 0),
        )
        pieces = splitter.split_text(text)
        spans = locate(pieces, text)

    elif strategy == "structure":
        pieces, spans = _split_sections(text, sections, params.get("max_tokens"), params.get("chunk_overlap", 0))

    elif strategy == "hierarchical":
        # Returns the PARENTS. The child split happens inside ParentDocumentRetriever (indexing.py).
        pieces, spans = _split_sections(text, sections, params.get("parent_tokens", 1500), 0)

    elif strategy == "semantic":
        if embeddings is None:
            raise ValueError("semantic chunking needs an embeddings model")
        from langchain_experimental.text_splitter import SemanticChunker

        splitter = SemanticChunker(
            embeddings,
            breakpoint_threshold_type=params.get("threshold_type", "percentile"),
            breakpoint_threshold_amount=params.get("threshold_amount"),
            min_chunk_size=params.get("min_chunk_size", 200),
        )
        pieces = splitter.split_text(text)
        spans = locate(pieces, text)
    else:
        raise ValueError(f"unknown strategy {strategy!r}, choose from {STRATEGIES}")

    sec_starts = [s for _, s, _ in sections]
    docs = []
    for i, (piece, (s, e)) in enumerate(zip(pieces, spans)):
        if not piece.strip():
            continue
        first = bisect_right(page_starts, s) - 1
        last = bisect_right(page_starts, max(s, e - 1)) - 1
        docs.append(
            Document(
                page_content=piece,
                metadata={
                    "paper_id": paper["paper_id"],
                    "title": paper["title"],
                    "strategy": strategy,
                    "chunk_index": len(docs),
                    "chunk_id": f"{paper['paper_id']}::{strategy}::{len(docs)}",
                    "start": s,
                    "end": e,
                    "pages": list(range(first + 1, last + 2)),
                    "section": sections[bisect_right(sec_starts, s) - 1][0],
                    "n_tokens": n_tokens(piece),
                },
            )
        )
    return docs


def add_context_headers(docs: list[Document]) -> list[Document]:
    """Optional extension: prepend 'title | section' so the embedding knows where the chunk came from."""
    return [
        Document(
            page_content=f"{d.metadata['title']} | {d.metadata['section']}\n{d.page_content}",
            metadata=d.metadata,
        )
        for d in docs
    ]


def chunk_corpus(papers: list[dict], cfg: dict, embeddings=None) -> list[Document]:
    """Chunk every paper with the strategy and params from cfg["chunking"], adding
    "title | section" headers when chunking.context_header is true.
    """
    c = cfg["chunking"]
    docs = [d for p in papers for d in chunk_paper(p, c["strategy"], c.get("params"), embeddings)]
    return add_context_headers(docs) if c.get("context_header") else docs
