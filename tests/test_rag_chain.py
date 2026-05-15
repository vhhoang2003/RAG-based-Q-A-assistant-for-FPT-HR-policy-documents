"""Tests for :mod:`src.rag_chain`."""

from langchain_core.documents import Document
from src.rag_chain import format_docs_with_citations


def test_format_docs_empty():
    assert "No matching" in format_docs_with_citations([])


def test_format_docs_citation_pages_are_one_based():
    docs = [
        Document(page_content="Hello policy text.", metadata={"source": "/x/a.pdf", "page": 0}),
        Document(page_content="More.", metadata={"source": "/x/a.pdf", "page": 2}),
    ]
    out = format_docs_with_citations(docs)
    assert "Page: 1" in out
    assert "Page: 3" in out
    assert "Hello policy" in out
    assert "---" in out
