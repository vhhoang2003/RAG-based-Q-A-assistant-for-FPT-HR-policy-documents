"""Embedding model factory (portal OpenAI API or local Hugging Face)."""

from __future__ import annotations

import os

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from .openai_config import langchain_openai_kwargs


def embedding_provider() -> str:
    """Return ``openai`` or ``huggingface`` (see ``EMBEDDING_PROVIDER`` env)."""
    return (os.getenv("EMBEDDING_PROVIDER") or "openai").strip().lower()


def build_embeddings() -> Embeddings:
    """
    Build the LangChain embeddings implementation.

    * ``EMBEDDING_PROVIDER=openai`` (default): OpenAI-compatible HTTP API (portal or
      ``api.openai.com``), using ``OPENAI_EMBEDDING_MODEL``.
    * ``EMBEDDING_PROVIDER=huggingface``: local ``sentence-transformers`` model
      (no portal embedding permission required). Use when the gateway key only
      allows chat models (e.g. ``key_model_access_denied`` for embeddings).

    Returns:
        An ``Embeddings`` instance.

    Raises:
        ValueError: If ``EMBEDDING_PROVIDER`` is unknown.
    """
    provider = embedding_provider()
    if provider in ("huggingface", "hf", "local"):
        from langchain_community.embeddings import HuggingFaceEmbeddings

        model = (
            os.getenv("HUGGINGFACE_EMBEDDING_MODEL") or "sentence-transformers/all-MiniLM-L6-v2"
        ).strip()
        return HuggingFaceEmbeddings(model_name=model)
    if provider in ("openai", "oai", ""):
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()
        return OpenAIEmbeddings(model=model, **langchain_openai_kwargs())
    raise ValueError(
        f"Unknown EMBEDDING_PROVIDER={provider!r}. Use openai or huggingface.",
    )
