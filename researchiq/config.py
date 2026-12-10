"""Settings and paths. Secrets come from the environment (.env via python-dotenv) only."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
FIGURE_DIR = DATA_DIR / "figures"
INDEX_DIR = DATA_DIR / "index"
CATALOGUE_PATH = DATA_DIR / "catalogue.csv"
LOG_DIR = ROOT / "logs"
EVAL_DIR = ROOT / "eval"

TEXT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
IMAGE_EMBED_MODEL = "clip-ViT-B-32"

# Limits from the PRD (FR-1, FR-5) and the agreed LLM call budget.
MAX_PDF_BYTES = 50 * 1024 * 1024
MAX_PDF_PAGES = 100
MAX_QUESTION_CHARS = 1000
MAX_LLM_CALLS_PER_QUESTION = 5
ROUTER_MIN_CONFIDENCE = 0.6


@dataclass(frozen=True)
class LLMSettings:
    """LLM provider settings. `api_key` is never logged or shown."""

    provider: str
    model: str
    vision_model: str
    api_key: str
    timeout_s: float

    def __repr__(self) -> str:  # keep the key out of any accidental print/log
        return f"LLMSettings(provider={self.provider!r}, model={self.model!r}, vision_model={self.vision_model!r})"


def llm_settings() -> LLMSettings:
    """Read LLM settings from the environment at call time (so tests can patch env vars)."""
    model = os.getenv("LLM_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
    return LLMSettings(
        provider=os.getenv("LLM_PROVIDER", "groq"),
        model=model,
        vision_model=os.getenv("LLM_VISION_MODEL", model),
        api_key=os.getenv("LLM_API_KEY", ""),
        timeout_s=float(os.getenv("LLM_TIMEOUT_S", "60")),
    )
