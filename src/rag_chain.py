"""LCEL RAG chain: retrieve, format context with citations, generate."""

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from .prompts import build_rag_prompt


def format_docs_with_citations(docs: list[Document]) -> str:
    """
    Render retrieved documents as a single context string with source and page headers.

    Args:
        docs: Retrieved documents.

    Returns:
        Formatted context for the LLM.
    """
    blocks: list[str] = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page_raw = doc.metadata.get("page", "?")
        if isinstance(page_raw, int):
            page_label = str(page_raw + 1)
        else:
            page_label = str(page_raw)
        blocks.append(f"Source: {source}\nPage: {page_label}\n\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(blocks) if blocks else "(No matching passages were retrieved.)"


def build_rag_chain(llm: BaseChatModel, retriever: Runnable) -> Runnable:
    """
    Assemble the end-to-end RAG chain using LCEL.

    Flow:
        question → retrieve Top-K → format (Source/Page) → prompt → LLM → string.

    Args:
        llm: Chat model for generation.
        retriever: A retriever runnable (e.g. from :func:`retriever.build_retriever`).

    Returns:
        Runnable that accepts a question string and returns the assistant answer string.
    """
    prompt = build_rag_prompt()
    return (
        {
            "context": retriever | RunnableLambda(format_docs_with_citations),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
