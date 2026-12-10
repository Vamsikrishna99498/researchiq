"""Hybrid chunk index: Chroma (bge-small vectors) + BM25, merged with reciprocal rank fusion.

Chunks are also kept as JSON lines so BM25 can be rebuilt and chunks looked up by ID.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from researchiq.schemas import Chunk
from researchiq.stores.embeddings import embed_passages, embed_query

RRF_K = 60
CHUNK_COLLECTION = "chunks"
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def chroma_client(index_dir: Path) -> chromadb.ClientAPI:
    index_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(index_dir / "chroma"), settings=Settings(anonymized_telemetry=False))


@dataclass
class SearchHit:
    chunk: Chunk
    score: float  # fused RRF score
    dense: float  # cosine similarity from the vector search (0 if only BM25 found it)


class ChunkIndex:
    """Build once at ingestion; load for queries."""

    def __init__(self, index_dir: Path):
        self.index_dir = index_dir
        self.client = chroma_client(index_dir)
        self.collection = self.client.get_or_create_collection(CHUNK_COLLECTION, metadata={"hnsw:space": "cosine"})
        self.chunks: dict[str, Chunk] = {}
        self._embed_texts: dict[str, str] = {}
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []
        self._load_jsonl()

    @property
    def _jsonl(self) -> Path:
        return self.index_dir / "chunks.jsonl"

    def _load_jsonl(self) -> None:
        if not self._jsonl.exists():
            return
        for line in self._jsonl.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            chunk = Chunk.model_validate(row["chunk"])
            self.chunks[chunk.id] = chunk
            self._embed_texts[chunk.id] = row["embed_text"]
        self._build_bm25()

    def _build_bm25(self) -> None:
        self._bm25_ids = list(self.chunks)
        corpus = [tokenize(self._embed_texts[i]) for i in self._bm25_ids]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def reset(self) -> None:
        """Drop everything (used before a full re-ingest)."""
        self.client.delete_collection(CHUNK_COLLECTION)
        self.collection = self.client.get_or_create_collection(CHUNK_COLLECTION, metadata={"hnsw:space": "cosine"})
        self.chunks.clear()
        self._embed_texts.clear()
        self._jsonl.unlink(missing_ok=True)
        self._build_bm25()

    def add(self, chunks: list[Chunk], embed_texts: list[str]) -> None:
        """Embed and store chunks (replacing any with the same ID)."""
        if not chunks:
            return
        vectors = embed_passages(embed_texts)
        self.collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=[v.tolist() for v in vectors],
            documents=[c.text for c in chunks],
            metadatas=[
                {"paper_id": c.paper_id, "page": c.page, "type": c.type, "section": c.section or "", "suspicious": c.suspicious}
                for c in chunks
            ],
        )
        for c, t in zip(chunks, embed_texts):
            self.chunks[c.id] = c
            self._embed_texts[c.id] = t
        with self._jsonl.open("w", encoding="utf-8") as fh:
            for cid, c in self.chunks.items():
                fh.write(json.dumps({"chunk": c.model_dump(), "embed_text": self._embed_texts[cid]}) + "\n")
        self._build_bm25()

    def _where(self, paper_ids: list[str] | None, types: list[str] | None) -> dict | None:
        clauses = []
        if paper_ids:
            clauses.append({"paper_id": {"$in": list(paper_ids)}})
        if types:
            clauses.append({"type": {"$in": list(types)}})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    def search(
        self,
        query: str,
        k: int = 8,
        candidates: int = 20,
        paper_ids: list[str] | None = None,
        types: list[str] | None = None,
    ) -> list[SearchHit]:
        """Hybrid search: top `candidates` from each retriever, fused with RRF, top `k` returned."""
        if not self.chunks:
            return []
        dense_rank: dict[str, int] = {}
        dense_sim: dict[str, float] = {}
        n = min(candidates, self.collection.count())
        if n:
            res = self.collection.query(
                query_embeddings=[embed_query(query).tolist()], n_results=n, where=self._where(paper_ids, types)
            )
            for rank, (cid, dist) in enumerate(zip(res["ids"][0], res["distances"][0])):
                dense_rank[cid] = rank
                dense_sim[cid] = 1.0 - float(dist)

        bm25_rank: dict[str, int] = {}
        if self._bm25 is not None:
            scores = self._bm25.get_scores(tokenize(query))
            allowed = [
                (cid, s)
                for cid, s in zip(self._bm25_ids, scores)
                if s > 0
                and (not paper_ids or self.chunks[cid].paper_id in paper_ids)
                and (not types or self.chunks[cid].type in types)
            ]
            allowed.sort(key=lambda x: x[1], reverse=True)
            bm25_rank = {cid: r for r, (cid, _) in enumerate(allowed[:candidates])}

        fused: dict[str, float] = {}
        for ranks in (dense_rank, bm25_rank):
            for cid, r in ranks.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r + 1)
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [SearchHit(self.chunks[c], fused[c], dense_sim.get(c, 0.0)) for c in best if c in self.chunks]

    def get(self, chunk_id: str) -> Chunk | None:
        return self.chunks.get(chunk_id)
