"""
Modern Streamlit chat UI for the FPT HR Policy RAG system.

Run from the project root:

    streamlit run streamlit_app.py
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from langchain_openai import ChatOpenAI

from src.app import ensure_vectorstore
from src.embeddings import build_embeddings, embedding_provider
from src.loader import default_pdf_path
from src.openai_config import langchain_openai_kwargs, load_dotenv_files
from src.rag_chain import build_rag_chain
from src.retriever import build_retriever
from src.vectorstore import default_index_dir

logging.basicConfig(level=logging.WARNING)


def _project_root() -> Path:
    return ROOT


def _get_llm() -> ChatOpenAI:
    model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    temperature = float(os.getenv("OPENAI_TEMPERATURE", "0"))
    return ChatOpenAI(model=model, temperature=temperature, **langchain_openai_kwargs())


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
          html, body, [class*="css"]  { font-family: 'Plus Jakarta Sans', system-ui, sans-serif; }
          .block-container { padding-top: 1.25rem; padding-bottom: 3rem; max-width: 880px; }
          div[data-testid="stChatMessage"] { border-radius: 14px; }
          section[data-testid="stSidebar"] > div {
            background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
            color: #e2e8f0;
          }
          section[data-testid="stSidebar"] label { color: #cbd5e1 !important; }
          section[data-testid="stSidebar"] .stMarkdown { color: #94a3b8; }
          section[data-testid="stSidebar"] hr { border-color: #334155; }
          .rag-hero {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #1d4ed8 100%);
            padding: 1.35rem 1.5rem;
            border-radius: 16px;
            color: #f8fafc;
            margin-bottom: 1.25rem;
            box-shadow: 0 12px 40px rgba(15, 23, 42, 0.25);
          }
          .rag-hero h1 { margin: 0; font-size: 1.55rem; font-weight: 700; letter-spacing: -0.03em; }
          .rag-hero p { margin: 0.5rem 0 0; opacity: 0.88; font-size: 0.95rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _build_chain(*, pdf_path: Path, index_dir: Path, rebuild: bool):
    embeddings = build_embeddings()
    store = ensure_vectorstore(
        embeddings,
        pdf_path=pdf_path,
        index_dir=index_dir,
        rebuild=rebuild,
    )
    retriever = build_retriever(store, k=4)
    llm = _get_llm()
    return build_rag_chain(llm, retriever)


def main() -> None:
    load_dotenv_files(project_root=_project_root())

    st.set_page_config(
        page_title="FPT Policy RAG",
        page_icon="📋",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    st.markdown(
        """
        <div class="rag-hero">
          <h1>FPT Software · HR Policy Assistant</h1>
          <p>Grounded answers from <code style="background:rgba(255,255,255,0.12);padding:2px 8px;border-radius:6px;">FSoft_HR.pdf</code> — citations from retrieved context only.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Settings")
        pdf_default = str(default_pdf_path())
        pdf_path = Path(
            st.text_input("PDF path", value=pdf_default, help="Path to the policy PDF on disk.")
        ).expanduser()
        idx_default = str(default_index_dir())
        index_dir = Path(
            st.text_input("FAISS index folder", value=idx_default, help="Where the vector index is stored.")
        ).expanduser()

        st.caption(f"Embeddings: **{embedding_provider()}**")
        st.caption(f"Chat model: `{os.getenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini')}`")

        if st.button("🔄 Rebuild FAISS index", use_container_width=True):
            st.session_state["rebuild_flag"] = True
            st.session_state.pop("chain", None)
            st.rerun()

        if st.button("🗑️ Clear conversation", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

        st.divider()
        st.markdown(
            "Configure `OPENAI_API_KEY` and optional `OPENAI_BASE_URL` in `.env`. "
            "Use `python -m src.app --diagnose` if the app fails to connect."
        )

    if not os.getenv("OPENAI_API_KEY", "").strip():
        st.error(
            "Missing **OPENAI_API_KEY**. Copy `.env.example` to `.env` in the project root and add your key."
        )
        st.stop()

    rebuild = st.session_state.pop("rebuild_flag", False)

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    if "chain" not in st.session_state:
        try:
            with st.spinner("Loading vector index and models…"):
                st.session_state["chain"] = _build_chain(
                    pdf_path=pdf_path.resolve(),
                    index_dir=index_dir.resolve(),
                    rebuild=rebuild,
                )
        except FileNotFoundError as exc:
            st.error(f"Could not find PDF or index: {exc}")
            st.stop()
        except Exception as exc:
            st.error(f"Failed to initialize RAG: `{type(exc).__name__}` — {exc}")
            st.info("Try **Rebuild FAISS index** in the sidebar, or run `python -m src.app --diagnose`.")
            st.stop()

    chain = st.session_state["chain"]

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask about the HR / Human Rights policy…"):
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving context and generating…"):
                try:
                    answer = chain.invoke(prompt)
                except Exception as exc:
                    answer = f"**Error:** `{type(exc).__name__}` — {exc}"
            st.markdown(answer)
        st.session_state["messages"].append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
