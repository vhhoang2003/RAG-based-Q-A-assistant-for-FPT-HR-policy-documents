"""CLI entry point: build or load FAISS index and run grounded RAG over the HR policy PDF."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI
from openai import AuthenticationError, OpenAI

from .chunker import chunk_documents
from .embeddings import build_embeddings, embedding_provider
from .loader import default_pdf_path, load_pdf
from .openai_config import (
    langchain_openai_kwargs,
    load_dotenv_files,
    openai_api_base,
    openai_client_kwargs,
    openai_organization,
    openai_project_id,
)
from .rag_chain import build_rag_chain
from .retriever import build_retriever
from .vectorstore import (
    build_faiss_index,
    default_index_dir,
    load_faiss_index,
    save_faiss_index,
)

logger = logging.getLogger(__name__)


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_env() -> None:
    """Load ``.env`` files and normalize API key (see :mod:`src.openai_config`)."""
    load_dotenv_files(project_root=_project_root())


def _get_llm() -> ChatOpenAI:
    model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    temperature = float(os.getenv("OPENAI_TEMPERATURE", "0"))
    return ChatOpenAI(model=model, temperature=temperature, **langchain_openai_kwargs())


def ensure_vectorstore(
    embeddings: Embeddings,
    *,
    pdf_path: Path,
    index_dir: Path,
    rebuild: bool,
):
    """
    Return a FAISS store, building from PDF when needed or when ``rebuild`` is True.

    Args:
        embeddings: Embeddings model used for indexing and query.
        pdf_path: Path to the policy PDF.
        index_dir: Directory for persisted FAISS files.
        rebuild: If True, ignore any existing index on disk.

    Returns:
        FAISS vector store instance.
    """
    if not rebuild and index_dir.is_dir() and any(index_dir.iterdir()):
        try:
            store = load_faiss_index(embeddings, directory=index_dir)
            logger.info("Loaded FAISS index from %s", index_dir)
            return store
        except OSError:
            pass

    documents = load_pdf(pdf_path)
    splits = chunk_documents(documents, chunk_size=800, chunk_overlap=120)
    logger.info(
        "Building FAISS: %d pages -> %d chunks -> %s",
        len(documents),
        len(splits),
        index_dir,
    )
    store = build_faiss_index(splits, embeddings)
    save_faiss_index(store, directory=index_dir)
    logger.info("Saved FAISS index to %s", index_dir)
    return store


def run_once(chain, question: str) -> str:
    """Invoke the RAG chain with a single question string."""
    return chain.invoke(question)


def run_interactive(chain) -> None:
    """Simple REPL for ad-hoc questions."""
    print("RAG ready. Type a question (empty line to exit).")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            break
        answer = run_once(chain, line)
        print(answer)
        print()


def _mask_secret(value: str, prefix_len: int = 10) -> str:
    """Return a non-secret fingerprint for user verification (never log full keys)."""
    v = value.strip()
    if len(v) <= prefix_len + 4:
        return "(too short to mask safely)"
    return f"{v[:prefix_len]}...{v[-4:]}"


def run_diagnose() -> int:
    """
    Print environment paths, which ``.env`` files exist, a masked key fingerprint,
    and perform a minimal OpenAI API call. Never prints the full API key.
    """
    root = _project_root()
    cwd_env = Path.cwd() / ".env"
    root_env = root / ".env"
    print("--- OpenAI / .env diagnose ---")
    print(f"  cwd:              {Path.cwd()}")
    print(f"  project root:     {root}")
    print(f"  cwd .env exists:  {cwd_env.is_file()}  ({cwd_env})")
    print(f"  root .env exists: {root_env.is_file()}  ({root_env})")

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("  OPENAI_API_KEY:   (missing or empty after load)")
        print("  Fix: set OPENAI_API_KEY in the project root .env file.")
        return 1

    bad_chars = [repr(ch) for ch in api_key if ord(ch) < 32 or ch in "\r\n\t"]
    if bad_chars:
        print(f"  WARNING: key contains control/whitespace chars: {bad_chars[:5]}")
    print(f"  key fingerprint:  {_mask_secret(api_key)}")
    print(f"  starts with sk-:  {api_key.startswith('sk-')}")
    if len(api_key) < 40:
        print(
            "  NOTE: Key is shorter than typical OpenAI Platform secrets. "
            "If you use a school gateway, you usually still need OPENAI_BASE_URL.",
        )

    base_url = openai_api_base()
    if base_url:
        print(f"  OPENAI_BASE_URL:  {base_url}")
    else:
        print("  OPENAI_BASE_URL:  (unset — requests go to https://api.openai.com/v1)")
        print(
            "  If your key only works on a school/org gateway, set OPENAI_BASE_URL in .env "
            "(see .env.example).",
        )
    org = openai_organization()
    if org:
        print(f"  OPENAI_ORG_ID:      {org}")
    proj = openai_project_id()
    if proj:
        print(f"  OPENAI_PROJECT_ID: {proj}")

    chat_model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    emb_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    prov = embedding_provider()
    print(f"  EMBEDDING_PROVIDER: {prov}")

    print("  Testing API (chat + embeddings)...")
    try:
        client = OpenAI(**openai_client_kwargs())
    except AuthenticationError as exc:
        print(f"  Result: 401 when creating client: {exc}")
        return 1

    try:
        client.chat.completions.create(
            model=chat_model,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=3,
            temperature=0,
        )
        print(f"  Chat OK (model={chat_model!r}).")
    except AuthenticationError as exc:
        print(f"  Chat: 401 — {exc}")
        if not base_url:
            env_file = root / ".env"
            print(
                "\n  >>> NEXT STEP: OPENAI_BASE_URL is unset, so requests go to api.openai.com. "
                "Campus / org keys only work when you point the client at your gateway.\n"
                f"  Add to {env_file} (same URL as in your working openai.OpenAI(base_url=...)):\n"
                "\n"
                "    OPENAI_BASE_URL=https://YOUR-HOST/PATH\n"
                "\n"
                "  Example from a typical student portal (replace if yours differs):\n"
                "    OPENAI_BASE_URL=https://aiportalapi.stu-platform.live/jpe\n"
                "\n"
                "  Then run: python -m src.app --diagnose\n",
            )
        return 1
    except Exception as exc:
        print(f"  Chat: failed ({type(exc).__name__}): {exc}")
        return 1

    if prov in ("huggingface", "hf", "local"):
        try:
            emb = build_embeddings()
            emb.embed_query("ping")
            print(f"  Local embeddings OK ({type(emb).__name__}).")
        except Exception as exc:
            print(
                f"  Local embeddings failed ({type(exc).__name__}): {exc}\n"
                "  Install: pip install sentence-transformers\n"
                "  First run downloads the model; ensure disk space and network.",
            )
            return 1
    else:
        try:
            client.embeddings.create(model=emb_model, input="ping")
            print(f"  Embeddings OK (model={emb_model!r}).")
        except AuthenticationError as exc:
            print(f"  Embeddings: 401 — {exc}")
            if not base_url:
                print(
                    "  >>> Same as chat: set OPENAI_BASE_URL to your gateway, "
                    "then run --diagnose again.",
                )
            else:
                print(
                    "\n  >>> Your gateway key may not allow any embedding model (chat-only key).\n"
                    "  Use local vectors instead — add to .env:\n"
                    "\n"
                    "    EMBEDDING_PROVIDER=huggingface\n"
                    "    HUGGINGFACE_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2\n"
                    "\n"
                    "  Then: pip install sentence-transformers\n"
                    "  Chat still uses OPENAI_* / portal; only indexing uses the local model.\n",
                )
            return 1
        except Exception as exc:
            msg = str(exc)
            print(f"  Embeddings: failed ({type(exc).__name__}): {exc}")
            if "key_model_access_denied" in msg or "key not allowed" in msg:
                print(
                    "\n  >>> Portal rejected embedding access. Set EMBEDDING_PROVIDER=huggingface "
                    "in .env (see message above).\n",
                )
            else:
                print(
                    "  Fix OPENAI_EMBEDDING_MODEL to a name your gateway supports, "
                    "or switch to EMBEDDING_PROVIDER=huggingface.",
                )
            return 1

    print("  Result: OK — chat and embedding paths configured successfully.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FPT HR policy RAG (FAISS + LangChain LCEL).")
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help=(
            "Show which .env is used, masked key fingerprint, "
            "and test the key with OpenAI (no RAG run)."
        ),
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="Path to PDF (default: data/FSoft_HR.pdf under project root).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="FAISS persistence directory (default: .vectorstore under project root).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild FAISS index from PDF even if a saved index exists.",
    )
    parser.add_argument(
        "-q",
        "--query",
        type=str,
        default=None,
        help="Single question to answer (non-interactive).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _load_env()
    args = parse_args(argv)
    if not args.diagnose:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.diagnose:
        return run_diagnose()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        root = _project_root()
        print(
            "Error: OPENAI_API_KEY is not set or is empty after loading .env.\n"
            f"  Expected a file at: {root / '.env'}\n"
            "  Use a single line with no spaces around '=': OPENAI_API_KEY=sk-...\n"
            "  Do not wrap the key in quotes unless your key itself contains spaces.",
            file=sys.stderr,
        )
        return 1
    pdf_path = (args.pdf or default_pdf_path()).resolve()
    index_dir = (args.index_dir or default_index_dir()).resolve()

    embeddings = build_embeddings()
    llm = _get_llm()

    try:
        store = ensure_vectorstore(
            embeddings,
            pdf_path=pdf_path,
            index_dir=index_dir,
            rebuild=args.rebuild,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except AuthenticationError as exc:
        base_hint = ""
        if not openai_api_base():
            base_hint = (
                "\n  If your key works with a custom base_url in Python (school/org gateway), "
                "set OPENAI_BASE_URL in .env to that same URL (no trailing /v1 required; "
                "the client adds paths under it)."
            )
        print(
            "Error: API returned 401 (authentication failed).\n"
            "  For api.openai.com: create a Platform secret key at "
            "https://platform.openai.com/account/api-keys\n"
            "  For a campus/org proxy: set OPENAI_BASE_URL and OPENAI_CHAT_MODEL / "
            "OPENAI_EMBEDDING_MODEL to the names your portal documents."
            f"{base_hint}\n"
            f"  Details: {exc}",
            file=sys.stderr,
        )
        return 1

    retriever = build_retriever(store, k=4)
    chain = build_rag_chain(llm, retriever)

    if args.query:
        print(run_once(chain, args.query))
        return 0

    run_interactive(chain)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
