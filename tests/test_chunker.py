"""Tests for :mod:`src.chunker`."""

from langchain_core.documents import Document
from src.chunker import chunk_documents


def test_chunk_documents_preserves_metadata():
    docs = [
        Document(
            page_content="A" * 2000,
            metadata={"source": "/policy.pdf", "page": 1},
        )
    ]
    chunks = chunk_documents(docs, chunk_size=800, chunk_overlap=120)
    assert len(chunks) >= 2
    for c in chunks:
        assert c.metadata.get("source") == "/policy.pdf"
        assert c.metadata.get("page") == 1
