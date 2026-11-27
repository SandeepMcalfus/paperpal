"""Embedding + chat model factories. Embeddings are cached on disk so reruns are free."""
from __future__ import annotations

import re
from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.embeddings import DeterministicFakeEmbedding


def make_embeddings(model: str, cache_dir: str):
    """model looks like 'openai:text-embedding-3-small', 'huggingface:BAAI/bge-small-en-v1.5' or 'fake:256'."""
    provider, name = model.split(":", 1)
    if provider == "fake":  # offline tests / smoke runs
        base = DeterministicFakeEmbedding(size=int(name))
    elif provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        base = HuggingFaceEmbeddings(model_name=name, encode_kwargs={"normalize_embeddings": True})
    else:
        base = init_embeddings(model)

    slug = re.sub(r"[^\w.-]", "_", model)  # LocalFileStore keys can't contain ':' or '/'
    store = LocalFileStore(str(Path(cache_dir) / slug))
    return CacheBackedEmbeddings.from_bytes_store(
        base, store, namespace=slug, query_embedding_cache=True, key_encoder="sha256"
    )


def make_llm(model: str):
    """Create a chat model from a 'provider:name' string, e.g. 'openai:gpt-4o-mini', with temperature 0.
    Groq models get a subclass that uses JSON-schema structured output and retries rate limits.
    """
    provider, name = model.split(":", 1)
    if provider == "groq":
        from langchain_groq import ChatGroq

        class GroqJSON(ChatGroq):
            """ChatGroq whose structured output defaults to json_schema mode instead of a forced tool call."""
            # Groq's default (forced tool call) fails with 400 tool_use_failed when gpt-oss answers in
            # plain text instead; json_schema mode constrains decoding to the schema, so it can't.
            def with_structured_output(self, schema, *, method="json_schema", **kwargs):
                """Same as ChatGroq.with_structured_output, but defaults `method` to 'json_schema'."""
                return super().with_structured_output(schema, method=method, **kwargs)

        return GroqJSON(model=name, temperature=0, max_retries=8)  # free tier is 8k tokens/min; client backs off on 429
    return init_chat_model(model, temperature=0)
