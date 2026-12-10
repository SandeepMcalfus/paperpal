"""Corrective-RAG agent as a LangGraph state graph.

    START -> route --corpus--> retrieve -> grade --enough--> generate -> check_grounded --ok--> END
               |                  ^          |                  ^             |
               |--fetch--> fetch_paper       |--weak--> rewrite |             '--fail--> generate (once) / "I don't know"
               |--web----> web_search -------|--still weak------'
               '--direct-> generate
"""
from __future__ import annotations

import operator
import os
import re
from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from .chunkers import chunk_corpus
from .generate import IDK, format_context, generate_answer
from .ingest import load_paper

ARXIV_ID = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")


# ---------------------------------------------------------------- structured outputs
# Structured output of the router LLM: where to send the question.
# (No class docstring: LangChain sends it to the LLM as the schema description.)
class Route(BaseModel):
    destination: Literal["corpus", "web", "direct"] = Field(
        description="corpus: about research papers on retrieval, RAG, LLMs, agents, transformers. "
                    "web: needs recent news, products, prices or anything after the papers. "
                    "direct: greetings, arithmetic, or questions needing no sources.")


# Structured output of the grader LLM: is one retrieved passage relevant?
# (No class docstring: LangChain sends it to the LLM as the schema description.)
class Grade(BaseModel):
    relevant: bool = Field(description="True if the passage contains information that helps answer the question.")


# Structured output of the rewriter LLM: a new search query.
# (No class docstring: LangChain sends it to the LLM as the schema description.)
class Rewrite(BaseModel):
    query: str = Field(description="A better search query.")


# Structured output of the grounding checker: is the answer supported, and which claims are not?
# (No class docstring: LangChain sends it to the LLM as the schema description.)
class Groundedness(BaseModel):
    grounded: bool = Field(description="True if every claim in the answer is supported by the context.")
    unsupported: list[str] = Field(default_factory=list, description="Claims not supported by the context.")


# ---------------------------------------------------------------- state
# State passed between graph nodes. `path` and `llm_calls` add up across nodes instead of being replaced.
# (No class docstring: LangChain sends it to the LLM as the schema description.)
class AgentState(TypedDict, total=False):
    question: str
    query: str
    route: str
    docs: list[Document]          # retrieved this round
    grades: list[bool]            # grade per retrieved doc (shown in UI)
    relevant: list[Document]      # context for generation
    rewrites: int
    generations: int
    feedback: str
    source: str                   # corpus | web | corpus+web | direct
    answer: str
    grounded: bool
    path: Annotated[list[str], operator.add]     # trace of nodes visited
    llm_calls: Annotated[int, operator.add]


# ---------------------------------------------------------------- tool
def make_fetch_tool(cfg: dict, index, embeddings):
    """Build a LangChain tool that downloads an arXiv paper, chunks it and adds it to `index` at runtime."""
    @tool
    def fetch_arxiv_paper(arxiv_id: str) -> str:
        """Download an arXiv paper by ID (e.g. 2312.10997), parse and chunk it, and add it to the PaperPal index."""
        paper = load_paper(arxiv_id, cfg)
        docs = chunk_corpus([paper], cfg, embeddings)
        index.add(docs)
        return f"Added '{paper['title']}' ({len(docs)} chunks) to the index."

    return fetch_arxiv_paper


# ---------------------------------------------------------------- graph
def build_agent(cfg: dict, retriever, index, llm, embeddings):
    """Build and compile the corrective-RAG LangGraph (see the diagram at the top of this file).
    The `agent:` config sets how many chunks to grade, when to rewrite, and the retry limits.
    Returns a compiled graph; run it with `run_agent`.
    """
    a = cfg["agent"]
    fetch_tool = make_fetch_tool(cfg, index, embeddings)
    router = llm.with_structured_output(Route)
    grader = llm.with_structured_output(Grade)
    rewriter = llm.with_structured_output(Rewrite)
    checker = llm.with_structured_output(Groundedness)

    def route(s: AgentState):
        """Decide where the question goes: 'fetch' if it names an arXiv ID not in the index (no LLM call),
        otherwise the router LLM picks corpus, web or direct. Also resets the per-question counters.
        Returns: query, rewrites, generations, relevant, feedback, route, source, path, llm_calls.
        """
        base = {"query": s["question"], "rewrites": 0, "generations": 0, "relevant": [], "feedback": ""}
        if any(i not in index.paper_ids for i in ARXIV_ID.findall(s["question"])):
            return {**base, "route": "fetch", "source": "corpus", "path": ["route:fetch"]}
        r = router.invoke(f"Route this question.\nQuestion: {s['question']}")
        return {**base, "route": r.destination, "source": r.destination, "path": [f"route:{r.destination}"], "llm_calls": 1}

    def fetch_paper(s: AgentState):
        """Download and index every arXiv paper the question mentions that is not indexed yet. Returns: path."""
        msgs = [fetch_tool.invoke({"arxiv_id": i}) for i in ARXIV_ID.findall(s["question"]) if i not in index.paper_ids]
        return {"path": [f"fetch_paper: {'; '.join(msgs)}"]}

    def retrieve(s: AgentState):
        """Search with the current query and keep the top `grade_top` chunks. Returns: docs, path, llm_calls."""
        docs = retriever.search(s["query"])[: a["grade_top"]]
        return {"docs": docs, "path": ["retrieve"], "llm_calls": retriever.pop_llm_calls()}

    def grade(s: AgentState):
        """Ask the grader LLM, one call per chunk (sent as a batch), whether each retrieved chunk helps answer
        the question. Returns: grades, relevant (the chunks graded relevant), path, llm_calls.
        """
        prompts = [f"Question: {s['question']}\n\nPassage:\n{d.page_content[:2500]}" for d in s["docs"]]
        grades = [g.relevant for g in grader.batch(prompts)]
        relevant = [d for d, ok in zip(s["docs"], grades) if ok]
        return {"grades": grades, "relevant": relevant,
                "path": [f"grade:{len(relevant)}/{len(grades)} relevant"], "llm_calls": len(prompts)}

    def after_grade(s: AgentState) -> str:
        """Next step after grading: generate if enough chunks are relevant, else rewrite the query,
        else (rewrites used up) fall back to web search.
        """
        if len(s["relevant"]) >= a["min_relevant"]:
            return "generate"
        return "rewrite" if s["rewrites"] < a["max_rewrites"] else "web_search"

    def rewrite(s: AgentState):
        """Ask the LLM for a better search query after a weak retrieval. Returns: query, rewrites, path, llm_calls."""
        r = rewriter.invoke(
            "The search below returned too few relevant passages from a corpus of research papers. "
            "Write a better query: use technical terms, expand acronyms, name likely methods or datasets.\n"
            f"Original question: {s['question']}\nLast query: {s['query']}")
        return {"query": r.query, "rewrites": s["rewrites"] + 1, "path": [f"rewrite: {r.query}"], "llm_calls": 1}

    def web_search(s: AgentState):
        """Search the web with Tavily and append the results to the relevant chunks. Skipped (not an error)
        when there is no TAVILY_API_KEY or the call fails. Returns: relevant, source, path (only path if skipped).
        """
        key = os.getenv("TAVILY_API_KEY", "")
        if not key or key.endswith("..."):  # missing or still the .env.example placeholder
            return {"path": ["web_search:skipped (no TAVILY_API_KEY)"]}
        from langchain_tavily import TavilySearch

        try:
            res = TavilySearch(max_results=a["web_results"]).invoke({"query": s["question"]})
        except Exception as e:  # bad key, rate limit, network: answer from the corpus instead of crashing
            return {"path": [f"web_search:failed ({type(e).__name__})"]}
        results = res.get("results", []) if isinstance(res, dict) else []
        web_docs = [Document(page_content=r.get("content", ""),
                             metadata={"source": "web", "title": r.get("title", "web"), "url": r.get("url", "")})
                    for r in results]
        source = "corpus+web" if s.get("relevant") else "web"
        return {"relevant": s.get("relevant", []) + web_docs, "source": source, "path": [f"web_search:{len(web_docs)}"]}

    def generate(s: AgentState):
        """Write the answer: straight from the LLM for direct questions, otherwise from the relevant chunks
        (plus feedback from a failed grounding check). Web-based answers get a label in front.
        Returns: answer, generations, path, llm_calls.
        """
        if s["route"] == "direct":
            msg = llm.invoke(s["question"])
        else:
            msg = generate_answer(llm, s["question"], s["relevant"], s.get("feedback", ""))
        answer = msg.content
        if "web" in s.get("source", "") and IDK not in answer:
            answer = "🌐 Externally sourced (web search)\n\n" + answer
        return {"answer": answer, "generations": s["generations"] + 1, "path": ["generate"], "llm_calls": 1}

    def check_grounded(s: AgentState):
        """Ask the checker LLM whether every claim in the answer is supported by the context (skipped for
        direct answers and "I don't know"). If not, add feedback for one retry, or replace the answer with
        "I don't know" once regenerations are used up. Returns: grounded, path, llm_calls, and answer or feedback.
        """
        if s["route"] == "direct" or IDK in s["answer"]:
            return {"grounded": True, "path": ["grounded:skipped"]}
        g = checker.invoke(f"CONTEXT:\n{format_context(s['relevant'])}\n\nANSWER:\n{s['answer']}\n\n"
                           "Is every claim in the ANSWER supported by the CONTEXT?")
        out = {"grounded": g.grounded, "path": [f"grounded:{g.grounded}"], "llm_calls": 1}
        if not g.grounded:
            if s["generations"] > a["max_regenerations"]:
                out["answer"] = IDK
            else:
                out["feedback"] = "Your previous answer had unsupported claims; drop them: " + "; ".join(g.unsupported)
        return out

    def after_check(s: AgentState) -> str:
        """Stop if the answer is grounded or is "I don't know"; otherwise go back and regenerate."""
        return END if s["grounded"] or s["answer"] == IDK else "generate"

    g = StateGraph(AgentState)
    for name, fn in [("route", route), ("fetch_paper", fetch_paper), ("retrieve", retrieve), ("grade", grade),
                     ("rewrite", rewrite), ("web_search", web_search), ("generate", generate),
                     ("check_grounded", check_grounded)]:
        g.add_node(name, fn)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", lambda s: s["route"],
                            {"fetch": "fetch_paper", "corpus": "retrieve", "web": "web_search", "direct": "generate"})
    g.add_edge("fetch_paper", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "web_search"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("web_search", "generate")
    g.add_edge("generate", "check_grounded")
    g.add_conditional_edges("check_grounded", after_check, ["generate", END])
    return g.compile()


def run_agent(agent, question: str) -> dict:
    """Run one question through a compiled agent and return the final state (answer, path, docs, llm_calls, ...)."""
    return agent.invoke({"question": question, "path": [], "llm_calls": 0})
