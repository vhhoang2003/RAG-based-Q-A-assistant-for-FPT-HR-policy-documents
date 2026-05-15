"""Retriever configuration (Top-K similarity search)."""

from langchain_core.vectorstores import VectorStore


def build_retriever(vectorstore: VectorStore, k: int = 4):
    """
    Create a similarity retriever with fixed Top-K.

    Args:
        vectorstore: Any LangChain vector store exposing ``as_retriever``.
        k: Number of documents to retrieve (default 4 per assignment).

    Returns:
        A retriever runnable.
    """
    return vectorstore.as_retriever(search_kwargs={"k": k})
