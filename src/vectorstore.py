"""FAISS vector store build, persist, and load."""

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def default_index_dir() -> Path:
    """Directory used to persist the FAISS index (under project root)."""
    return Path(__file__).resolve().parent.parent / ".vectorstore"


def build_faiss_index(
    documents: list[Document],
    embeddings: Embeddings,
) -> FAISS:
    """
    Embed documents and build an in-memory FAISS index.

    Args:
        documents: Chunked documents with embeddings-compatible content.
        embeddings: LangChain embeddings model.

    Returns:
        A ``FAISS`` vector store instance.
    """
    if not documents:
        raise ValueError("Cannot build FAISS index from an empty document list.")
    return FAISS.from_documents(documents, embeddings)


def save_faiss_index(store: FAISS, directory: str | Path | None = None) -> Path:
    """
    Persist a FAISS store and its embedding configuration to disk.

    Args:
        store: FAISS instance to save.
        directory: Target folder. Defaults to ``.vectorstore`` under the project root.

    Returns:
        Path to the directory written.
    """
    path = Path(directory) if directory is not None else default_index_dir()
    path.mkdir(parents=True, exist_ok=True)
    store.save_local(str(path))
    return path.resolve()


def load_faiss_index(
    embeddings: Embeddings,
    directory: str | Path | None = None,
) -> FAISS:
    """
    Load a FAISS index from disk.

    Args:
        embeddings: Same embeddings class/model used when the index was built.
        directory: Folder previously passed to :func:`save_faiss_index`.

    Returns:
        Loaded ``FAISS`` instance.

    Raises:
        FileNotFoundError: If the index directory is missing required files.
    """
    path = Path(directory) if directory is not None else default_index_dir()
    if not path.is_dir():
        raise FileNotFoundError(f"FAISS index directory not found: {path}")
    return FAISS.load_local(
        str(path),
        embeddings,
        allow_dangerous_deserialization=True,
    )
