"""Agent control flow with a scripted fake LLM and fake web search (no API keys needed)."""
import sys
import types

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from paperpal.generate import IDK
from paperpal.graph import Grade, Groundedness, Rewrite, Route, build_agent, run_agent
from paperpal.indexing import Index
from paperpal.retrieval import Retriever

CFG = {"agent": {"grade_top": 3, "min_relevant": 2, "max_rewrites": 2, "max_regenerations": 1, "web_results": 2}}
DOCS = [Document(page_content=f"passage {i} about retrieval", metadata={
    "chunk_id": f"c{i}", "paper_id": "0000.00001", "title": "Fake", "pages": [i + 1], "section": "Method"})
    for i in range(5)]


class FakeLLM(RunnableLambda):
    def __init__(self, route="corpus", relevant=True, grounded=True):
        super().__init__(lambda _: AIMessage(content="An answer [Fake, p. 1]"))
        self.script = {Route: Route(destination=route), Grade: Grade(relevant=relevant),
                       Rewrite: Rewrite(query="rewritten query"),
                       Groundedness: Groundedness(grounded=grounded, unsupported=["claim"])}

    def with_structured_output(self, schema):
        return RunnableLambda(lambda _: self.script[schema])


def fake_tavily(monkeypatch):
    mod = types.ModuleType("langchain_tavily")

    class TavilySearch:
        def __init__(self, max_results=3):
            pass

        def invoke(self, _):
            return {"results": [{"title": "Web page", "url": "https://example.com", "content": "web text"}]}

    mod.TavilySearch = TavilySearch
    monkeypatch.setitem(sys.modules, "langchain_tavily", mod)
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")


def agent(llm):
    idx = Index(DOCS, DeterministicFakeEmbedding(size=16))
    return build_agent(CFG, Retriever(idx, {"method": "dense", "k": 3}), idx, llm, idx.embeddings)


def test_happy_path():
    out = run_agent(agent(FakeLLM()), "what is retrieval?")
    assert [p.split(":")[0] for p in out["path"]] == ["route", "retrieve", "grade", "generate", "grounded"]
    assert out["llm_calls"] == 1 + 3 + 1 + 1  # route + 3 grades + generate + grounded check


def test_rewrites_are_capped_then_web_fallback(monkeypatch):
    fake_tavily(monkeypatch)
    out = run_agent(agent(FakeLLM(relevant=False)), "something obscure")
    steps = [p.split(":")[0] for p in out["path"]]
    assert steps.count("rewrite") == 2 and "web_search" in steps
    assert out["answer"].startswith("🌐 Externally sourced")


def test_ungrounded_answer_becomes_i_dont_know():
    out = run_agent(agent(FakeLLM(grounded=False)), "what is retrieval?")
    assert [p for p in out["path"] if p == "generate"] == ["generate", "generate"]  # one regeneration
    assert out["answer"] == IDK


def test_direct_route_skips_retrieval():
    out = run_agent(agent(FakeLLM(route="direct")), "hi!")
    assert "retrieve" not in out["path"]
