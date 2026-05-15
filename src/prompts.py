"""Prompt templates for grounded, citation-aware RAG."""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """You are a precise assistant for FPT Software policy questions.

Rules:
- Answer ONLY using information present in the Context blocks below. Do not use outside knowledge.
- If the context does not contain enough information to answer safely, reply exactly with: \
"I don't have information about this in the provided policy documents."
- Do not guess, speculate, or invent policies, numbers, or processes not explicitly \
supported by the context.
- When you use facts from the context, cite them using the Source path and Page \
shown in that block (e.g. "Source: ... Page: 2").
- Keep answers concise and structured. If multiple sections apply, synthesize them clearly."""

HUMAN_PROMPT = """Context (each block lists Source and Page, then excerpt):

{context}

Question: {question}"""


def build_rag_prompt() -> ChatPromptTemplate:
    """
    Build the chat prompt used by the RAG chain.

    Returns:
        ``ChatPromptTemplate`` with system + human messages.
    """
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", HUMAN_PROMPT),
        ]
    )
