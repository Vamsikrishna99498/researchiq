"""Chunking (PRD FR-3): section-aware text chunks that never cross a page, plus one chunk
per figure/table card (caption + referring text + text found inside the region).

Chunks stay on one page so every citation points at a single page. Text inside figure/table
regions and the reference list is excluded from body chunks.
"""

from __future__ import annotations

from researchiq.ingest.file_gate import looks_like_injection
from researchiq.ingest.parse import ParsedDoc, TextBlock
from researchiq.schemas import Chunk, FigureCard

MAX_WORDS = 380  # ~500 tokens
OVERLAP_WORDS = 40
MIN_WORDS = 40


def _inside(block: TextBlock, card: FigureCard) -> bool:
    if block.page != card.page:
        return False
    bx0, by0, bx1, by1 = block.bbox
    cx0, cy0, cx1, cy1 = card.bbox
    ix = max(0.0, min(bx1, cx1) - max(bx0, cx0))
    iy = max(0.0, min(by1, cy1) - max(by0, cy0))
    area = max((bx1 - bx0) * (by1 - by0), 1e-6)
    return ix * iy / area > 0.6


def _split(words: list[str]) -> list[list[str]]:
    if len(words) <= MAX_WORDS:
        return [words]
    out, start = [], 0
    while start < len(words):
        out.append(words[start : start + MAX_WORDS])
        if start + MAX_WORDS >= len(words):
            break
        start += MAX_WORDS - OVERLAP_WORDS
    return out


def embed_text(chunk: Chunk, title: str) -> str:
    """Text used for embeddings/BM25: a context prefix keeps short chunks self-explanatory."""
    return f"[Paper: {title} | Section: {chunk.section or 'n/a'}] {chunk.text}"


def chunk_document(doc: ParsedDoc, cards: list[FigureCard]) -> list[Chunk]:
    """Turn a parsed paper and its figure cards into retrievable chunks."""
    chunks: list[Chunk] = []
    groups: list[tuple[int, str | None, list[str]]] = []  # (page, section, words)
    for b in doc.blocks:
        if b.is_caption or b.is_heading or b.in_references or any(_inside(b, c) for c in cards):
            continue
        words = b.text.split()
        if groups and groups[-1][0] == b.page and groups[-1][1] == b.section:
            groups[-1][2].extend(words)
        else:
            groups.append((b.page, b.section, list(words)))

    per_page: dict[int, int] = {}
    for page, section, words in groups:
        for piece in _split(words):
            # Merge a tiny fragment into the previous chunk on the same page and section.
            if len(piece) < MIN_WORDS and chunks and chunks[-1].page == page and chunks[-1].section == section:
                prev = chunks[-1]
                prev.text = f"{prev.text} {' '.join(piece)}"
                prev.suspicious = prev.suspicious or looks_like_injection(prev.text)
                continue
            i = per_page.get(page, 0)
            per_page[page] = i + 1
            text = " ".join(piece)
            chunks.append(
                Chunk(
                    id=f"{doc.paper_id}-p{page}-c{i}",
                    paper_id=doc.paper_id,
                    page=page,
                    section=section,
                    type="text",
                    text=text,
                    suspicious=looks_like_injection(text),
                )
            )

    for card in cards:
        parts = [card.caption]
        if card.kind == "table" and card.region_text:
            parts.append(f"Table content: {card.region_text[:1500]}")
        if card.referring_paragraphs:
            parts.append("Referenced in text: " + " ... ".join(p[:400] for p in card.referring_paragraphs))
        chunks.append(
            Chunk(
                id=card.id,
                paper_id=card.paper_id,
                page=card.page,
                section=card.label,
                type="table" if card.kind == "table" else "figure",
                text="\n".join(parts),
                suspicious=card.suspicious,
            )
        )
    return chunks
