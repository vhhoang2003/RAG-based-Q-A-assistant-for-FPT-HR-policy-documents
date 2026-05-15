# FPT Software — HR Policy RAG Agent

Retrieval-augmented question answering over the **FPT Software Human Rights & Employment Policy** PDF (`data/FSoft_HR.pdf`). The pipeline loads the document, chunks it with metadata, builds a **FAISS** vector index, retrieves the top matching passages, and answers with a **LangChain LCEL** chain grounded in that context. You can use the **CLI** (`src/app.py`) or a **Streamlit** web chat (`streamlit_app.py`) on top of the same RAG chain.

**Course context:** Basic AI Fundamentals — RAG Agent for FPT Policy Document Q&A (`fpt-policy-rag-agent`).

---

## Features (assignment mapping)

| Requirement | Implementation |
|-------------|----------------|
| PDF loading | `PyPDFLoader`; corpus `data/FSoft_HR.pdf` |
| Chunking | `RecursiveCharacterTextSplitter` (~800 characters, 120 overlap) |
| Metadata | `source` (file path) and `page` on each chunk |
| Embeddings | OpenAI-compatible API **or** local Hugging Face (see Configuration) |
| Vector store | **FAISS** (local), persisted under `.vectorstore/` |
| Retrieval | Similarity search, **Top-K = 4** |
| Generation | **LCEL** chain; prompts enforce context-only answers, citations, and explicit refusal when context is insufficient |
| Configuration | Environment variables via `.env` (no secrets in code) |
| Web UI *(optional)* | **Streamlit** — `streamlit run streamlit_app.py`; same chain, sidebar paths / rebuild / clear chat |

---

## Requirements

- **Python** 3.10 or newer  
- **Dependencies:** `pip install -r requirements.txt` (includes **LangChain**, **FAISS**, **Streamlit**, optional **sentence-transformers** for local embeddings)  
- **API access:** An OpenAI-compatible HTTP API for **chat** (and optionally **embeddings**). See Configuration.

---

## Quick start

1. **Clone or copy** this repository and open a terminal in the project root.

2. **Create a virtual environment** (recommended):

   ```bash
   python -m venv .venv
   ```

   Activate it:

   - Windows (cmd): `.venv\Scripts\activate.bat`
   - Windows (PowerShell): `.venv\Scripts\Activate.ps1`
   - macOS / Linux: `source .venv/bin/activate`

3. **Install packages:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables** — copy the example file and edit:

   ```bash
   copy .env.example .env
   ```

   On Windows **cmd**, run `copy` and `notepad` as **separate** lines (comments with `#` cannot follow `copy` on the same line).

5. **Validate connectivity** (recommended before first index build):

   ```bash
   python -m src.app --diagnose
   ```

6. **Build the vector index** and persist it:

   ```bash
   python -m src.app --rebuild
   ```

7. **Ask a question:**

   ```bash
   python -m src.app -q "What are the overtime limits mentioned in the policy?"
   ```

   Or run **interactive** mode (empty line to exit):

   ```bash
   python -m src.app
   ```

8. **Optional — Streamlit chat UI** (same `.env`, browser interface):

   ```bash
   streamlit run streamlit_app.py
   ```

   The repo ships **`.streamlit/config.toml`** with `fileWatcherType = "none"`. That avoids a known issue: with **`EMBEDDING_PROVIDER=huggingface`**, Streamlit’s file watcher can probe the **`transformers`** package and trigger lazy imports that expect **`torchvision`** (vision models you do not use for text embeddings), flooding the terminal with `ModuleNotFoundError: No module named 'torchvision'`. If you want **hot reload on save** instead, either install a matching **`torchvision`** (and usually **PyTorch**) for your Python version, or run once with the watcher off:  
   `STREAMLIT_SERVER_FILE_WATCHER_TYPE=none streamlit run streamlit_app.py` (same effect as the committed config).

---

## Configuration (`.env`)

Copy `.env.example` to `.env` and set at least:

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Secret key for your OpenAI-compatible API |
| `OPENAI_BASE_URL` | *(Optional)* Base URL for a **gateway** (student portal, Azure OpenAI-style proxy, etc.). Omit to use the default OpenAI API host. |
| `OPENAI_CHAT_MODEL` | Chat model name accepted by your endpoint (e.g. `gpt-4o-mini` or portal-specific names) |
| `OPENAI_EMBEDDING_MODEL` | Embedding model when using API embeddings (e.g. `text-embedding-3-small`) |
| `OPENAI_TEMPERATURE` | Chat temperature (default `0`) |

**ChatGPT vs API keys:** A ChatGPT Plus subscription does not provide a developer API key. Create a **platform** secret key at [OpenAI API keys](https://platform.openai.com/api-keys) when using the public API, or use the key issued by your institution’s gateway.

### Portal keys that only allow chat (no embedding API)

If your gateway returns an error that the key may only access a chat model (e.g. no embedding permission), set:

```env
EMBEDDING_PROVIDER=huggingface
HUGGINGFACE_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Chat still uses your gateway; **indexing** uses the local embedding model. After changing embedding settings, run **`python -m src.app --rebuild`** so FAISS is rebuilt with the correct vector size.

### Optional (advanced)

`OPENAI_ORG_ID`, `OPENAI_ORGANIZATION`, and `OPENAI_PROJECT_ID` are supported for organization- or project-scoped OpenAI usage. Most coursework setups leave these unset.

---

## Command-line reference

| Command | Purpose |
|---------|---------|
| `python -m src.app --diagnose` | Check `.env` loading, print a masked key fingerprint, and probe chat (and embedding path per your config) without building the index |
| `python -m src.app --rebuild` | Re-chunk, re-embed, and overwrite the FAISS store under `.vectorstore/` |
| `python -m src.app -q "..."` | Single non-interactive question |
| `python -m src.app` | Interactive REPL |
| `python -m src.app --pdf PATH --index-dir DIR` | Use a different PDF and/or index directory |
| `streamlit run streamlit_app.py` | Web chat UI (sidebar: paths, rebuild index, clear chat) |

---

## Project structure

```
data/
  FSoft_HR.pdf          # Policy corpus (assignment dataset)
src/
  app.py                # CLI entry point
  loader.py             # PDF loading
  chunker.py            # Text splitting
  embeddings.py         # Embedding backend factory (API or Hugging Face)
  vectorstore.py        # FAISS build / save / load
  retriever.py          # Top-K retriever
  prompts.py            # System + human prompts (grounding, citations, refusal)
  rag_chain.py          # LCEL RAG chain
  openai_config.py      # Shared OpenAI / gateway environment handling
streamlit_app.py        # Streamlit chat UI (run: streamlit run streamlit_app.py)
tests/                  # Pytest tests (optional for graders)
```

---

## Submission checklist (course)

Use this list against your course handout:

- [ ] Project runs without errors from a clean clone (`pip install -r requirements.txt`, `.env`, `--rebuild`).
- [ ] Vector index builds successfully.
- [ ] RAG answers are grounded in retrieved context; unknown questions are handled gracefully.
- [ ] Code is organized and documented (module layout + docstrings).
- [ ] **README** (this file) explains setup and usage.
- [ ] **Screenshots** of working Q&A (CLI, Streamlit, or both—follow the handout).
- [ ] **Sample Q&A:** at least five question–answer pairs (include one out-of-scope or “not in document” case).

---

## Optional: development tools

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
ruff check src tests
```

`pyproject.toml` configures pytest and Ruff. `.gitignore` excludes `.env`, `.vectorstore`, and common caches—**do not commit secrets or API keys**.

---

## Optional documentation artifacts

- **`docs/FPT_Policy_RAG_Consultant_Brief.html`** — Executive-style brief: assignment mapping, architecture (including CLI + Streamlit), quality framework, and ops table. Open in a browser; use **Print → Save as PDF** if you need a PDF export.
- **`scripts/generate_consultant_brief_pdf.py`** — Generates `docs/FPT_Policy_RAG_Consultant_Brief.pdf` after `pip install -r requirements-docs.txt`.

These are **supplementary**; they are not substitutes for the course submission items above unless your instructor allows them.

---

## Security and data notes

- **FAISS** persistence uses local pickle-based files. `load_local` is called with `allow_dangerous_deserialization=True` **only** for indexes you created yourself—do not load untrusted index folders.
- Treat `.env` as **secret**: keep it out of version control and screenshots.

---

## Course extension (AWS)

The official assignment may specify **Amazon Bedrock** (Nova embedding + Nova Pro) and **Amazon S3 Vector**. This repository uses **FAISS** and OpenAI-compatible clients for local and gateway-based development. The modular layout (`vectorstore.py`, `embeddings.py`) is intended to make a later swap to Bedrock + S3 Vector straightforward without rewriting prompts or the LCEL chain.

---

## License

Educational / internal use unless otherwise stated by the copyright holder.
