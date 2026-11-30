"""Download arXiv PDFs and parse them page by page with one of two parsers (cached as JSON)."""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import yaml

PARSERS = ("pymupdf", "pymupdf4llm")


def download_pdf(arxiv_id: str, pdf_dir: str) -> Path:
    """Download arxiv.org/pdf/<id> into pdf_dir and return its path.
    Skips the download if the file already exists; sleeps 1s after a download to be polite to arXiv.
    """
    path = Path(pdf_dir) / f"{arxiv_id}.pdf"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(
            f"https://arxiv.org/pdf/{arxiv_id}", headers={"User-Agent": "PaperPal/0.1 (student project)"}
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
        time.sleep(1)  # be polite to arXiv
    return path


def parse_pdf(path: Path, parser: str) -> list[str]:
    """Return one string per page."""
    if parser == "pymupdf":  # fast, plain text in reading order of the PDF
        from langchain_community.document_loaders import PyMuPDFLoader

        return [d.page_content for d in PyMuPDFLoader(str(path)).load()]
    if parser == "pymupdf4llm":  # layout-aware: markdown headings, tables, column order
        import pymupdf4llm

        return [c["text"] for c in pymupdf4llm.to_markdown(str(path), page_chunks=True)]
    raise ValueError(f"unknown parser {parser!r}, choose from {PARSERS}")


def guess_title(pages: list[str]) -> str:
    """Fallback title: the first line on page 1 longer than 8 characters (markdown marks stripped)."""
    for line in pages[0].splitlines() if pages else []:
        line = line.strip().strip("#* ").strip()
        if len(line) > 8:
            return line[:150]
    return "Untitled"


def load_paper(arxiv_id: str, cfg: dict, title: str | None = None, parser: str | None = None) -> dict:
    """Return a parsed paper dict {paper_id, title, parser, pages, parse_seconds}.
    Results are cached as JSON under parsed_dir/<parser>/, so each PDF is downloaded and parsed only once.
    """
    arxiv_id = str(arxiv_id)
    parser = parser or cfg["parser"]
    cache = Path(cfg["paths"]["parsed_dir"]) / parser / f"{arxiv_id}.json"
    if cache.exists():
        return json.loads(cache.read_text())

    pdf = download_pdf(arxiv_id, cfg["paths"]["pdf_dir"])
    t0 = time.perf_counter()
    pages = parse_pdf(pdf, parser)
    paper = {
        "paper_id": arxiv_id,
        "title": title or guess_title(pages),
        "parser": parser,
        "pages": pages,
        "parse_seconds": round(time.perf_counter() - t0, 2),
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(paper))
    return paper


def load_corpus(cfg: dict, parser: str | None = None) -> list[dict]:
    """Load every paper listed in the corpus YAML. Papers that fail to download or parse are
    printed and skipped instead of stopping the run.
    """
    entries = yaml.safe_load(Path(cfg["paths"]["corpus"]).read_text())["papers"]
    papers = []
    for e in entries:
        try:
            papers.append(load_paper(e["id"], cfg, e.get("title"), parser))
        except Exception as exc:  # one broken PDF shouldn't kill the run
            print(f"[ingest] skipping {e['id']}: {exc}")
    return papers


def paper_text(paper: dict) -> tuple[str, list[int]]:
    """Join pages into one string and return the char offset where each page starts.
    Chunkers work on the full text; offsets let us map any chunk back to its pages."""
    starts, pos = [], 0
    for page in paper["pages"]:
        starts.append(pos)
        pos += len(page) + 2
    return "\n\n".join(paper["pages"]), starts
