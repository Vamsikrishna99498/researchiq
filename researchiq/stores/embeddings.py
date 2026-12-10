"""Local embedding models (loaded once, lazily). No network calls after the first download."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from researchiq.config import IMAGE_EMBED_MODEL, TEXT_EMBED_MODEL

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _load(name: str):
    """Load from the local HF cache first (avoids slow hub checks); download only if missing."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(name, device="cpu", local_files_only=True)
    except Exception:
        return SentenceTransformer(name, device="cpu")


@lru_cache(maxsize=1)
def _text_model():
    return _load(TEXT_EMBED_MODEL)


@lru_cache(maxsize=1)
def _clip_model():
    return _load(IMAGE_EMBED_MODEL)


def embed_passages(texts: list[str]) -> np.ndarray:
    """bge-small embeddings for documents (normalised)."""
    return _text_model().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)


def embed_query(text: str) -> np.ndarray:
    """bge-small embedding for a search query (uses bge's retrieval instruction)."""
    return _text_model().encode([BGE_QUERY_PREFIX + text], normalize_embeddings=True)[0]


def embed_images(paths: list[str]) -> np.ndarray:
    """CLIP image embeddings for figure crops (normalised)."""
    from PIL import Image

    images = []
    for p in paths:
        with Image.open(p) as im:
            images.append(im.convert("RGB"))
    return _clip_model().encode(images, batch_size=16, normalize_embeddings=True, show_progress_bar=False)


def embed_clip_text(text: str) -> np.ndarray:
    """CLIP text embedding, used to search figure images with a text query (CLIP caps at 77 tokens)."""
    model = _clip_model()
    words = text.split()[:50]
    return model.encode([" ".join(words)], normalize_embeddings=True)[0]
