"""Shared fixtures: tiny PDFs generated with PyMuPDF (no real papers needed)."""

from pathlib import Path

import pymupdf
import pytest


def make_pdf(path: Path, pages: int = 1, text: str = "Hello research world.", **save_kwargs) -> Path:
    doc = pymupdf.open()
    for _ in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(path, **save_kwargs)
    doc.close()
    return path


@pytest.fixture
def pdf_factory(tmp_path):
    def factory(name="ok.pdf", **kwargs):
        return make_pdf(tmp_path / name, **kwargs)

    return factory


@pytest.fixture(autouse=True)
def rules_router_by_default(monkeypatch):
    """Most tests count LLM calls per workflow; the LLM router is tested explicitly in test_llm_router."""
    monkeypatch.setenv("ROUTER_MODE", "rules")
