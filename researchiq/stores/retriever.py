"""LangChain retriever over our hybrid index (Chroma bge-small vectors + BM25, fused with RRF).

The search itself stays in `stores/index.py` so it can be tested and explained on its own;
this adapter exposes it through LangChain's standard `BaseRetriever` / `Document` interface.
"""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from researchiq.schemas import EvidenceItem
from researchiq.stores.index import ChunkIndex


class HybridRetriever(BaseRetriever):
    """Hybrid retriever with optional paper/type filters. Returns one Document per chunk."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: Any  # ChunkIndex (Any keeps pydantic from inspecting it)
    k: int = 8
    candidates: int = 20
    paper_ids: list[str] | None = None
    types: list[str] | None = None

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        index: ChunkIndex = self.index
        hits = index.search(query, k=self.k, candidates=self.candidates, paper_ids=self.paper_ids, types=self.types)
        return [
            Document(
                id=h.chunk.id,
                page_content=h.chunk.text,
                metadata={
                    "id": h.chunk.id,
                    "paper_id": h.chunk.paper_id,
                    "page": h.chunk.page,
                    "section": h.chunk.section,
                    "type": h.chunk.type,
                    "suspicious": h.chunk.suspicious,
                    "rrf_score": h.score,
                    "dense_similarity": h.dense,
                },
            )
            for h in hits
        ]


def document_to_evidence(doc: Document) -> EvidenceItem:
    """A retrieved Document as citable evidence (score = dense cosine similarity)."""
    m = doc.metadata
    return EvidenceItem(id=m["id"], paper_id=m["paper_id"], page=m["page"], type=m["type"], text=doc.page_content,
                        suspicious=m["suspicious"], score=round(float(m["dense_similarity"]), 3))
