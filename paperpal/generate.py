"""Answer generation with [Title, p. N] citations."""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

IDK = "I don't know based on the available sources."

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are PaperPal, a research assistant. Answer ONLY from the context below.\n"
     "After every claim, cite its source exactly as it is labelled in the context, e.g. "
     "[Attention Is All You Need, p. 5] or [Page title, https://...].\n"
     "If the context does not contain the answer, reply exactly: " + IDK + "\n{feedback}"),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def pages_str(meta: dict) -> str:
    """Page label for a citation: "5", "5-7", or "?" when the page is unknown."""
    p = meta.get("pages") or []
    return str(p[0]) if len(p) == 1 else f"{p[0]}-{p[-1]}" if p else "?"


def cite_label(meta: dict) -> str:
    """Citation label shown to the LLM and the user: [Title, p. 5] for papers, [Title, url] for web results."""
    if meta.get("source") == "web":
        return f"[{meta.get('title', 'web')}, {meta.get('url', '')}]"
    return f"[{meta['title']}, p. {pages_str(meta)}]"


def format_context(docs: list[Document]) -> str:
    """Join retrieved chunks into the prompt context, each headed by its citation label and section."""
    return "\n\n".join(
        f"{cite_label(d.metadata)} (section: {d.metadata.get('section', '-')})\n{d.page_content}" for d in docs
    )


def generate_answer(llm, question: str, docs: list[Document], feedback: str = ""):
    """Returns the AIMessage (so callers can read .usage_metadata for token counts)."""
    return (PROMPT | llm).invoke({"context": format_context(docs), "question": question, "feedback": feedback})
