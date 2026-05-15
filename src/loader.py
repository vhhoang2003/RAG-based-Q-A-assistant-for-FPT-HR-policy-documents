"""PDF document loading for the RAG pipeline."""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def default_pdf_path() -> Path:
    """Return the path to the bundled HR policy PDF relative to the project root."""
    return Path(__file__).resolve().parent.parent / "data" / "FSoft_HR.pdf"


def load_pdf(pdf_path: str | Path | None = None) -> list[Document]:
    """
    Load a PDF as LangChain Documents (one document per page).

    Each document includes metadata ``source`` (file path) and ``page`` (0-based page index
    from PyPDFLoader).

    Args:
        pdf_path: Path to the PDF. Defaults to ``data/FSoft_HR.pdf`` under the project root.

    Returns:
        List of loaded documents.

    Raises:
        FileNotFoundError: If the PDF does not exist.
    """
    path = Path(pdf_path) if pdf_path is not None else default_pdf_path()
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    loader = PyPDFLoader(str(path))
    documents = loader.load()
    for doc in documents:
        doc.metadata.setdefault("source", str(path))
    return documents
