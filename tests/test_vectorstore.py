"""Tests for :mod:`src.vectorstore` using fake embeddings (no network)."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
from src.vectorstore import build_faiss_index, load_faiss_index, save_faiss_index


def test_faiss_roundtrip(tmp_path: Path):
    emb = FakeEmbeddings(size=8)
    docs = [
        Document(page_content="alpha beta gamma", metadata={"source": "t.pdf", "page": 0}),
        Document(page_content="delta epsilon", metadata={"source": "t.pdf", "page": 1}),
    ]
    store = build_faiss_index(docs, emb)
    out_dir = tmp_path / "idx"
    save_faiss_index(store, directory=out_dir)
    loaded = load_faiss_index(emb, directory=out_dir)
    hits = loaded.similarity_search("alpha", k=2)
    texts = {h.page_content for h in hits}
    assert "alpha beta gamma" in texts or "delta epsilon" in texts
