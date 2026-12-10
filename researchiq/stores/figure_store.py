"""Figure store: CLIP image vectors of every figure/table crop in Chroma (with card metadata),
plus the full FigureCard JSON for lookup by paper + label."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from researchiq.schemas import FigureCard
from researchiq.stores.embeddings import embed_clip_text, embed_images
from researchiq.stores.index import chroma_client

IMAGE_COLLECTION = "figure_images"


@dataclass
class FigureHit:
    card: FigureCard
    similarity: float


class FigureStore:
    def __init__(self, index_dir: Path):
        self.index_dir = index_dir
        self.client = chroma_client(index_dir)
        self.collection = self.client.get_or_create_collection(IMAGE_COLLECTION, metadata={"hnsw:space": "cosine"})
        self.cards: dict[str, FigureCard] = {}
        if self._json.exists():
            for row in json.loads(self._json.read_text(encoding="utf-8")):
                card = FigureCard.model_validate(row)
                self.cards[card.id] = card

    @property
    def _json(self) -> Path:
        return self.index_dir / "figures.json"

    def reset(self) -> None:
        self.client.delete_collection(IMAGE_COLLECTION)
        self.collection = self.client.get_or_create_collection(IMAGE_COLLECTION, metadata={"hnsw:space": "cosine"})
        self.cards.clear()
        self._json.unlink(missing_ok=True)

    def add(self, cards: list[FigureCard]) -> None:
        """Embed figure crops with CLIP and store them with their metadata."""
        cards = [c for c in cards if Path(c.image_path).exists()]
        if not cards:
            return
        vectors = embed_images([c.image_path for c in cards])
        self.collection.upsert(
            ids=[c.id for c in cards],
            embeddings=[v.tolist() for v in vectors],
            metadatas=[
                {
                    "paper_id": c.paper_id,
                    "page": c.page,
                    "kind": c.kind,
                    "label": c.label,
                    "number": c.number,
                    "image_path": c.image_path,
                    "readable": c.readable,
                    "suspicious": c.suspicious,
                }
                for c in cards
            ],
            documents=[c.caption for c in cards],
        )
        for c in cards:
            self.cards[c.id] = c
        self._json.write_text(json.dumps([c.model_dump() for c in self.cards.values()], indent=1), encoding="utf-8")

    def get(self, figure_id: str) -> FigureCard | None:
        return self.cards.get(figure_id)

    def find(self, paper_id: str, label: str) -> FigureCard | None:
        """Look up a figure by paper and label, e.g. ("P3", "Figure 2")."""
        for c in self.cards.values():
            if c.paper_id == paper_id and c.label.lower() == label.lower():
                return c
        return None

    def by_paper(self, paper_id: str) -> list[FigureCard]:
        return [c for c in self.cards.values() if c.paper_id == paper_id]

    def search_images(self, query: str, k: int = 5, paper_ids: list[str] | None = None) -> list[FigureHit]:
        """Text-to-image search over figure crops with CLIP."""
        n = min(k, self.collection.count())
        if n == 0:
            return []
        where = {"paper_id": {"$in": list(paper_ids)}} if paper_ids else None
        res = self.collection.query(query_embeddings=[embed_clip_text(query).tolist()], n_results=n, where=where)
        return [
            FigureHit(self.cards[fid], 1.0 - float(d))
            for fid, d in zip(res["ids"][0], res["distances"][0])
            if fid in self.cards
        ]
