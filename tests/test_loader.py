"""Tests for :mod:`src.loader` (optional PDF)."""

from pathlib import Path

import pytest
from src.loader import default_pdf_path, load_pdf


@pytest.mark.skipif(not default_pdf_path().is_file(), reason="data/FSoft_HR.pdf not present")
def test_load_default_pdf():
    docs = load_pdf()
    assert len(docs) >= 1
    assert all("source" in d.metadata for d in docs)
    assert all("page" in d.metadata for d in docs)


def test_load_pdf_missing_raises(tmp_path: Path):
    missing = tmp_path / "nope.pdf"
    with pytest.raises(FileNotFoundError):
        load_pdf(missing)
