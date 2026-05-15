"""Tests for :mod:`src.embeddings`."""

import pytest
from src.embeddings import build_embeddings, embedding_provider


def test_embedding_provider_default(monkeypatch):
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    assert embedding_provider() == "openai"


def test_embedding_provider_huggingface(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "huggingface")
    assert embedding_provider() == "huggingface"


def test_build_embeddings_unknown_provider(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "not-a-real-provider")
    with pytest.raises(ValueError, match="Unknown EMBEDDING_PROVIDER"):
        build_embeddings()
