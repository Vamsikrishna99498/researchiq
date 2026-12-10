"""The loaded paper collection: catalogue + chunk index + figure store, opened once per process."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from researchiq.config import INDEX_DIR
from researchiq.schemas import EvidenceItem, FigureCard, Paper
from researchiq.stores.figure_store import FigureStore
from researchiq.stores.index import ChunkIndex
from researchiq.stores.retriever import HybridRetriever, document_to_evidence


@dataclass(eq=False)  # hashable by identity, so the compiled graph can be cached per library
class Library:
    papers: list[Paper]
    index: ChunkIndex
    figures: FigureStore

    @classmethod
    def load(cls, index_dir: Path = INDEX_DIR) -> "Library":
        papers_json = index_dir / "papers.json"
        papers = (
            [Paper.model_validate(p) for p in json.loads(papers_json.read_text(encoding="utf-8"))]
            if papers_json.exists()
            else []
        )
        return cls(papers, ChunkIndex(index_dir), FigureStore(index_dir))

    @property
    def is_empty(self) -> bool:
        return not self.index.chunks

    def paper(self, paper_id: str) -> Paper | None:
        return next((p for p in self.papers if p.paper_id == paper_id), None)

    def title(self, paper_id: str) -> str:
        p = self.paper(paper_id)
        return p.title if p else paper_id

    def find_figure(self, paper_id: str, label: str) -> FigureCard | None:
        return self.figures.find(paper_id, label)

    def retriever(self, k: int = 8, candidates: int = 20, paper_ids: list[str] | None = None,
                  types: list[str] | None = None) -> HybridRetriever:
        """A LangChain retriever over the hybrid index with the given filters."""
        return HybridRetriever(index=self.index, k=k, candidates=candidates, paper_ids=paper_ids, types=types)

    def retrieve(self, query: str, k: int = 8, candidates: int = 20, paper_ids: list[str] | None = None,
                 types: list[str] | None = None) -> list[EvidenceItem]:
        """Retrieve through the LangChain retriever and return citable evidence (score = dense similarity)."""
        docs = self.retriever(k, candidates, paper_ids, types).invoke(query)
        return [document_to_evidence(d) for d in docs]


def card_to_evidence(card: FigureCard) -> EvidenceItem:
    """A figure/table card as citable evidence (caption + text inside the region + referring text)."""
    parts = [f"{card.label} (kind: {card.kind}). Caption: {card.caption}"]
    if card.region_text:
        parts.append(f"Text found inside the {'table' if card.kind == 'table' else 'figure'}: {card.region_text[:2000]}")
    for i, para in enumerate(card.referring_paragraphs, start=1):
        parts.append(f"Paragraph referring to it ({i}): {para}")
    return EvidenceItem(id=card.id, paper_id=card.paper_id, page=card.page,
                        type="table" if card.kind == "table" else "figure", text="\n".join(parts),
                        image_path=card.image_path, suspicious=card.suspicious, score=1.0)
