"""Hybrid chunk index + CLIP figure store on the synthetic paper (uses the local embedding models)."""

import pytest

from researchiq.ingest.chunk import chunk_document, embed_text
from researchiq.ingest.figures import extract_figures
from researchiq.ingest.parse import parse_pdf
from researchiq.stores.figure_store import FigureStore
from researchiq.stores.index import ChunkIndex
from tests.fixture_paper import make_paper


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("idx")
    doc = parse_pdf(make_paper(tmp / "p.pdf"), "P1")
    cards = extract_figures(doc, tmp / "figs")
    chunks = chunk_document(doc, cards)
    index, figs = ChunkIndex(tmp / "index"), FigureStore(tmp / "index")
    index.add(chunks, [embed_text(c, "PatchNet") for c in chunks])
    figs.add(cards)
    return tmp, index, figs


def test_hybrid_search_finds_table_by_number(stores):
    _, index, _ = stores
    hits = index.search("PatchNet top-1 accuracy 81.2 on ImageNet", k=3)
    assert hits and "P1-tab1" in [h.chunk.id for h in hits]


def test_filters_by_paper_and_type(stores):
    _, index, _ = stores
    assert index.search("accuracy", paper_ids=["P9"]) == []
    assert all(h.chunk.type == "figure" for h in index.search("architecture", types=["figure"]))


def test_figure_store_lookup_and_clip_search(stores):
    _, _, figs = stores
    assert figs.find("P1", "figure 1").id == "P1-fig1"
    hits = figs.search_images("a block diagram with boxes", k=2)
    assert {h.card.id for h in hits} == {"P1-fig1", "P1-tab1"}


def test_index_reloads_from_disk(stores):
    tmp, index, figs = stores
    again, figs2 = ChunkIndex(tmp / "index"), FigureStore(tmp / "index")
    assert set(again.chunks) == set(index.chunks) and set(figs2.cards) == set(figs.cards)
    assert again.search("convolutional stem", k=1)


def test_langchain_retriever_returns_documents_with_metadata(stores):
    from langchain_core.documents import Document

    from researchiq.stores.retriever import HybridRetriever, document_to_evidence

    _, index, _ = stores
    docs = HybridRetriever(index=index, k=2, types=["table"]).invoke("top-1 accuracy")
    assert docs and all(isinstance(d, Document) for d in docs)
    assert docs[0].metadata["id"] == "P1-tab1" and docs[0].metadata["type"] == "table"
    ev = document_to_evidence(docs[0])
    assert ev.id == "P1-tab1" and ev.page == 1 and 0 < ev.score <= 1
