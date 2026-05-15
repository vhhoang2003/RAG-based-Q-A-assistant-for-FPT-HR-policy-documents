"""OpenAI-compatible API configuration from environment variables (shared by app and embeddings)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


def normalize_openai_api_key() -> None:
    """
    Normalize ``OPENAI_API_KEY`` after ``load_dotenv``.

    Strips whitespace and surrounding quotes, strips a mistaken ``export `` prefix,
    and writes the cleaned value back to ``os.environ``.
    """
    raw = os.environ.get("OPENAI_API_KEY")
    if raw is None:
        return
    key = raw.strip().strip('"').strip("'")
    if key.lower().startswith("export "):
        parts = key.split(None, 1)
        if len(parts) > 1:
            key = parts[1].strip().strip('"').strip("'")
    if key != raw:
        os.environ["OPENAI_API_KEY"] = key


def openai_api_base() -> str | None:
    """Return ``OPENAI_BASE_URL`` or ``OPENAI_API_BASE`` if set."""
    v = (os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or "").strip()
    return v or None


def openai_organization() -> str | None:
    """Return optional OpenAI organization id (``org-...``)."""
    v = (os.getenv("OPENAI_ORG_ID") or os.getenv("OPENAI_ORGANIZATION") or "").strip()
    return v or None


def openai_project_id() -> str | None:
    """Return optional project id (``proj_...``)."""
    v = (os.getenv("OPENAI_PROJECT_ID") or "").strip()
    return v or None


def openai_default_headers() -> dict[str, str] | None:
    """Headers for project-scoped keys when ``OPENAI_PROJECT_ID`` is set."""
    pid = openai_project_id()
    if not pid:
        return None
    return {"OpenAI-Project": pid}


def langchain_openai_kwargs() -> dict:
    """Kwargs for ``ChatOpenAI`` / ``OpenAIEmbeddings`` (uses ``openai_api_base``)."""
    out: dict = {"api_key": os.getenv("OPENAI_API_KEY")}
    base = openai_api_base()
    if base:
        out["openai_api_base"] = base
    org = openai_organization()
    if org:
        out["openai_organization"] = org
    headers = openai_default_headers()
    if headers:
        out["default_headers"] = headers
    return out


def openai_client_kwargs() -> dict:
    """Kwargs for ``openai.OpenAI()`` (uses ``base_url``)."""
    api_key = os.getenv("OPENAI_API_KEY")
    kwargs: dict = {"api_key": api_key}
    base = openai_api_base()
    if base:
        kwargs["base_url"] = base
    org = openai_organization()
    if org:
        kwargs["organization"] = org
    proj = openai_project_id()
    if proj:
        kwargs["project"] = proj
    return kwargs


def load_dotenv_files(*, project_root: Path) -> None:
    """
    Load ``.env`` from the current working directory, then project root (override).

    ``override=True`` ensures values in ``.env`` replace stale OS-level variables.
    """
    cwd_env = Path.cwd() / ".env"
    root_env = project_root / ".env"
    if cwd_env.is_file():
        load_dotenv(cwd_env, encoding="utf-8-sig", override=True)
    if root_env.is_file():
        load_dotenv(root_env, encoding="utf-8-sig", override=True)
    normalize_openai_api_key()
