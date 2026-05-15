"""Text splitting with metadata preservation."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def build_text_splitter(
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> RecursiveCharacterTextSplitter:
    """
    Create a recursive character text splitter tuned for policy documents.

    Chunk overlap is set to a fraction of chunk size so boundaries stay coherent
    without excessive duplication.

    Args:
        chunk_size: Target maximum chunk size in characters (~800 per assignment).
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        Configured ``RecursiveCharacterTextSplitter`` instance.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[Document]:
    """
    Split documents into smaller chunks while preserving ``source`` and ``page`` metadata.

    Args:
        documents: Input documents (e.g. from :func:`loader.load_pdf`).
        chunk_size: Maximum chunk size in characters.
        chunk_overlap: Overlap between chunks.

    Returns:
        Chunked documents with inherited metadata.
    """
    splitter = build_text_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)
