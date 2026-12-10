"""PaperPal UI.  Run:  streamlit run app.py"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from paperpal.chunk_view import (DEFAULT_SHOWCASE, chunk_stats, children_of, overlap_chars, page_html)
from paperpal.chunkers import chunk_paper
from paperpal.config import load_config, with_overrides
from paperpal.generate import cite_label
from paperpal.ingest import load_paper, paper_text
from paperpal.models import make_embeddings

st.set_page_config(page_title="PaperPal", page_icon="📄", layout="wide")
CFG = load_config(os.getenv("PAPERPAL_CONFIG", "configs/base.yaml"))


@st.cache_resource
def embeddings():
    """Build the embedding model named in the config (disk-cached vectors).

    st.cache_resource keeps one shared instance for the whole Streamlit server, so it is
    created once and reused across reruns and browser sessions.
    """
    return make_embeddings(CFG["embeddings"]["model"], CFG["paths"]["emb_cache"])


@st.cache_data
def paper(pid: str, parser: str):
    """Load one paper's parsed pages (downloads and parses the PDF on first use).

    Cached with st.cache_data per (paper id, parser), so switching back to a paper is instant.
    """
    return load_paper(pid, CFG, parser=parser)


@st.cache_data(show_spinner="Chunking…")
def chunks(pid: str, parser: str, strategy: str, params_json: str):
    """Chunk one paper with one strategy for the Chunk explorer tab and return the chunk Documents.

    `params_json` is the strategy's settings as a JSON string so Streamlit can hash it as a cache
    key. Only the semantic strategy needs embeddings, so the model is loaded only for it.
    """
    emb = embeddings() if strategy == "semantic" else None
    return chunk_paper(paper(pid, parser), strategy, json.loads(params_json), emb)


STRATEGIES = ["fixed", "structure", "hierarchical", "semantic"]


@st.cache_resource(show_spinner="Building index and agent…")
def agent_bundle(strategy: str):
    """Build the full question-answering agent for one chunking strategy (used by the Ask tab).

    Chunks the whole corpus with the strategy's settings from `chunking.presets` in the config,
    builds the search index and retriever, and wires them into the LangGraph agent with the chat
    model. Cached per strategy, so each strategy's index is built only the first time it is picked.
    """
    from paperpal.evaluate import build_pipeline
    from paperpal.graph import build_agent
    from paperpal.models import make_llm

    params = CFG["chunking"].get("presets", {}).get(strategy, CFG["chunking"]["params"])
    cfg = with_overrides(CFG, {"chunking.strategy": strategy, "chunking.params": params})
    _, emb, index, retriever, _ = build_pipeline(cfg, need_llm=True)
    return build_agent(cfg, retriever, index, make_llm(cfg["llm"]["model"]), emb)


corpus = yaml.safe_load(Path(CFG["paths"]["corpus"]).read_text())["papers"]
tab_chunks, tab_ask, tab_runs = st.tabs(["Chunk explorer", "Ask PaperPal", "Experiment runs"])

# ====================================================================== chunk explorer
with tab_chunks:
    st.header("How each strategy cuts the same paper")
    c1, c2, c3 = st.columns([3, 1, 1])
    choice = c1.selectbox("Paper", corpus, format_func=lambda p: f"{p['id']} · {p['title']}")
    parser = c2.selectbox("Parser", ["pymupdf", "pymupdf4llm"])
    use_sem = c3.toggle("Include semantic", value=False, help="Semantic chunking embeds every sentence (API cost).")
    p = paper(choice["id"], parser)
    text, starts = paper_text(p)

    with st.expander("Strategy settings"):
        params = {}
        cols = st.columns(3)
        params["fixed"] = {"chunk_size": cols[0].number_input("fixed: tokens", 64, 2048, 256, 64),
                           "chunk_overlap": cols[0].number_input("fixed: overlap", 0, 512, 25, 5)}
        cap = cols[1].number_input("structure: max tokens (0 = none)", 0, 4096, 0, 128)
        params["structure"] = {"max_tokens": cap or None}
        params["hierarchical"] = {"parent_tokens": cols[2].number_input("hierarchical: parent tokens", 256, 4096, 1500, 128),
                                  "child_tokens": cols[2].number_input("hierarchical: child tokens", 64, 1024, 200, 32)}
        params["semantic"] = DEFAULT_SHOWCASE["semantic"]

    names = [n for n in STRATEGIES if use_sem or n != "semantic"]
    results = {n: chunks(p["paper_id"], parser, n, json.dumps(params[n])) for n in names}

    st.subheader("At a glance")
    st.dataframe(pd.DataFrame({n: chunk_stats(d) for n, d in results.items()}).T, width="stretch")
    st.caption("“ends mid sentence” and “spans 2+ pages” show how often a strategy cuts through natural units.")

    page = st.slider("Page to inspect", 1, len(p["pages"]), min(2, len(p["pages"])))
    for tab, (name, docs) in zip(st.tabs(names), results.items()):
        with tab:
            left, right = st.columns([3, 2])
            with left:
                st.markdown(f"**Page {page} with {name} boundaries.** Each color is one chunk, "
                            "yellow text belongs to two chunks (overlap), ⟦#n⟧ marks where chunk n starts.")
                st.html(page_html(docs, text, starts, page))
            with right:
                st.markdown("**Chunk size distribution (tokens)**")
                sizes = pd.Series([d.metadata["n_tokens"] for d in docs])
                counts = pd.cut(sizes, bins=12).value_counts(sort=False)
                counts.index = [int(i.mid) for i in counts.index]  # Interval labels aren't JSON-serializable
                st.bar_chart(counts)
                on_page = [d for d in docs if page in d.metadata["pages"]]
                st.markdown(f"**{len(on_page)} chunks touch page {page}**")
                for d in on_page:
                    m = d.metadata
                    prev = docs[m["chunk_index"] - 1] if m["chunk_index"] else None
                    ov = overlap_chars(prev, d)
                    with st.expander(f"#{m['chunk_index']} · pages {m['pages']} · {m['n_tokens']} tok · {m['section'][:40]}"):
                        if ov:
                            st.markdown(f"<mark>{d.page_content[:ov]}</mark>{d.page_content[ov:]}",
                                        unsafe_allow_html=True)
                            st.caption(f"Highlighted: {ov} chars repeated from chunk #{m['chunk_index'] - 1}")
                        else:
                            st.text(d.page_content)
                        if name == "hierarchical":
                            kids = children_of(d, params["hierarchical"])
                            st.markdown(f"**{len(kids)} children are embedded for search; the parent above "
                                        "is what the LLM receives.**")
                            for i, k in enumerate(kids):
                                st.caption(f"child {i}: {k[:200]}…")

# ====================================================================== agent
with tab_ask:
    st.header("Ask the papers")
    default = CFG["chunking"]["strategy"]
    strategy = st.selectbox("Chunking strategy", STRATEGIES,
                            index=STRATEGIES.index(default) if default in STRATEGIES else 0,
                            help="Each strategy builds its own index the first time it is used.")
    q = st.text_input("Question", placeholder="Why does a tuned convex combination beat RRF in Bruch et al.?")
    if st.button("Ask", type="primary") and q:
        from paperpal.graph import run_agent

        out = run_agent(agent_bundle(strategy), q)
        st.markdown("**Path through the graph:** " + "  →  ".join(f"`{s}`" for s in out["path"]))
        st.caption(f"source: {out.get('source')} · LLM calls: {out['llm_calls']} · grounded: {out.get('grounded')}")
        st.markdown(out["answer"])

        st.subheader("Retrieved chunks (last round)")
        for d, ok in zip(out.get("docs", []), out.get("grades", [])):
            m = d.metadata
            ranks = " · ".join(f"{k}={m[k]}" for k in ("dense_rank", "bm25_rank") if k in m)
            with st.expander(f"{'✅' if ok else '❌'} #{m.get('rank')} score={m.get('score')} {ranks} · {cite_label(m)}"):
                st.text(d.page_content)
        web = [d for d in out.get("relevant", []) if d.metadata.get("source") == "web"]
        for d in web:
            with st.expander(f"🌐 {cite_label(d.metadata)}"):
                st.text(d.page_content)

# ====================================================================== runs
with tab_runs:
    st.header("Logged runs")
    rows = []
    for f in sorted(Path(CFG["paths"]["runs_dir"]).glob("*.json"), reverse=True):
        r = json.loads(f.read_text())
        if r.get("kind") == "eval":
            rows.append({"run": f.stem, **{k: v for k, v in r["retrieval"].items() if k != "by_type"},
                         **{k: r["build"].get(k) for k in ("n_chunks", "chunk_seconds", "index_seconds")}})
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch")
    else:
        st.info("No runs yet. Run `python run.py chunking` to fill this table.")
    for fig in sorted(Path(CFG["paths"]["figures_dir"]).glob("*.png")):
        st.image(str(fig), caption=fig.stem)
