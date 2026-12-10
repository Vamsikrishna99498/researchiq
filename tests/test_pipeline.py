"""Pipeline: one bad file never stops ingestion; catalogue matching works."""

import json

from researchiq.catalogue import load_catalogue, match_papers
from researchiq.ingest.pipeline import ingest_upload, run
from researchiq.library import Library
from researchiq.schemas import Paper
from tests.fixture_paper import make_paper


def test_bad_file_does_not_stop_batch(tmp_path):
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()
    make_paper(pdfs / "good.pdf")
    (pdfs / "bad.pdf").write_bytes(b"not a pdf at all")
    cat = tmp_path / "catalogue.csv"
    cat.write_text("paper_id,title,short_name,filename\nP1,PatchNet,PatchNet,good.pdf\nP2,Broken,Broken,bad.pdf\n")
    statuses = run(pdfs, cat, tmp_path / "index", tmp_path / "figs", include_test_docs=False)
    good, bad = statuses
    assert good.ok and good.figures == 2 and good.chunks >= 3
    assert not bad.ok and bad.message == "File bad.pdf could not be processed: file is not a valid PDF"
    report = json.loads((tmp_path / "index" / "ingest_report.json").read_text())
    assert len(report) == 2
    assert [p.paper_id for p in load_catalogue(cat)] == ["P1", "P2"]


def test_match_papers_by_id_short_name_and_fuzzy_title():
    papers = [
        Paper(paper_id="P1", title="Swin Transformer: Hierarchical Vision Transformer", short_name="Swin", filename="a.pdf"),
        Paper(paper_id="P2", title="Masked Autoencoders Are Scalable Vision Learners", short_name="MAE", filename="b.pdf"),
        Paper(paper_id="P3", title="DINOv2", short_name="DINOv2", filename="c.pdf"),
    ]
    assert match_papers("Compare MAE and Swin", papers) == ["P2", "P1"]
    assert match_papers("What does paper P3 say?", papers) == ["P3"]
    assert match_papers("In masked autoencoder are scalable vision learners, ...", papers) == ["P2"]
    assert match_papers("What is attention?", papers) == []
    assert match_papers("the maestro model", papers) == []


def test_upload_is_validated_and_ingested_incrementally(tmp_path):
    lib = Library.load(tmp_path / "index")
    kw = dict(pdf_dir=tmp_path / "pdfs", catalogue_path=tmp_path / "cat.csv", figure_dir=tmp_path / "figs")
    bad = ingest_upload(b"MZ not a pdf", "../../evil.pdf", "x", lib, **kw)
    assert not bad.ok and "not a valid PDF" in bad.message and not (tmp_path / "pdfs" / "evil.pdf").exists()
    data = make_paper(tmp_path / "src.pdf").read_bytes()
    ok = ingest_upload(data, "my paper (v2).pdf", "PatchNet", lib, **kw)
    assert ok.ok and ok.paper_id == "P1" and (tmp_path / "pdfs" / "my_paper_v2_.pdf").exists()
    assert lib.paper("P1").title == "PatchNet" and lib.index.search("convolutional stem", k=1)
    assert [p.paper_id for p in load_catalogue(tmp_path / "cat.csv")] == ["P1"]
    assert not ingest_upload(data, "my paper (v2).pdf", "dup", lib, **kw).ok
