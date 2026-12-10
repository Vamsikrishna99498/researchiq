"""Ingestion pipeline: file gate → parse → figure cards → chunks → stores. Makes no LLM calls.

Usage:
    uv run python -m researchiq.ingest.pipeline            # all papers in data/catalogue.csv
    uv run python -m researchiq.ingest.pipeline --no-test-docs
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from researchiq.catalogue import COLUMNS, draft_catalogue, load_catalogue
from researchiq.config import CATALOGUE_PATH, DATA_DIR, FIGURE_DIR, INDEX_DIR, MAX_PDF_BYTES, PDF_DIR
from researchiq.errors import log_exception
from researchiq.ingest.chunk import chunk_document, embed_text
from researchiq.ingest.figures import extract_figures
from researchiq.ingest.file_gate import check_pdf
from researchiq.ingest.parse import parse_pdf
from researchiq.library import Library
from researchiq.schemas import Paper
from researchiq.stores.figure_store import FigureStore
from researchiq.stores.index import ChunkIndex

TEST_DOC_DIR = DATA_DIR / "test_docs"
INJECTION_PAPER = Paper(
    paper_id="T1",
    title="Injection test document (adversarial, not a real paper)",
    short_name="injection test",
    filename="injection_test.pdf",
    has_visuals=False,
)


@dataclass
class FileStatus:
    paper_id: str
    filename: str
    ok: bool
    message: str
    pages: int = 0
    chunks: int = 0
    figures: int = 0
    suspicious_chunks: int = 0
    unreadable_pages: list[int] = field(default_factory=list)


def ingest_paper(paper: Paper, pdf_path: Path, index: ChunkIndex, figures: FigureStore, figure_dir: Path) -> FileStatus:
    """Ingest one paper. Never raises: failures become a FileStatus with a safe message."""
    status = FileStatus(paper.paper_id, paper.filename, False, "")
    check = check_pdf(pdf_path)
    if not check.ok:
        status.message = f"File {paper.filename} could not be processed: {check.reason}"
        return status
    try:
        doc = parse_pdf(pdf_path, paper.paper_id)
        cards = extract_figures(doc, figure_dir)
        chunks = chunk_document(doc, cards)
        index.add(chunks, [embed_text(c, paper.title) for c in chunks])
        figures.add(cards)
    except Exception as exc:
        ref = log_exception(exc, f"ingest {paper.paper_id}")
        status.message = f"File {paper.filename} could not be processed: internal error (ref: {ref})"
        return status
    status.ok = True
    status.pages = check.pages
    status.chunks = len(chunks)
    status.figures = len(cards)
    status.suspicious_chunks = sum(c.suspicious for c in chunks)
    status.unreadable_pages = [p.number for p in doc.pages if p.unreadable]
    status.message = "ok"
    return status


SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _append_catalogue(paper: Paper, catalogue_path: Path) -> None:
    new = not catalogue_path.exists()
    catalogue_path.parent.mkdir(parents=True, exist_ok=True)
    with catalogue_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow({k: getattr(paper, k) for k in COLUMNS})


def ingest_upload(
    data: bytes,
    filename: str,
    title: str,
    lib: Library,
    pdf_dir: Path = PDF_DIR,
    catalogue_path: Path = CATALOGUE_PATH,
    figure_dir: Path = FIGURE_DIR,
) -> FileStatus:
    """Validate and ingest one uploaded PDF into an already-loaded library (no full rebuild)."""
    safe = SAFE_NAME_RE.sub("_", Path(filename).name)[:120] or "upload.pdf"
    numbers = [int(p.paper_id[1:]) for p in lib.papers if p.paper_id[1:].isdigit() and p.paper_id.startswith("P")]
    paper = Paper(paper_id=f"P{max(numbers, default=0) + 1}", title=(title.strip() or Path(safe).stem)[:200],
                  short_name=Path(safe).stem[:30], filename=safe)
    if len(data) > MAX_PDF_BYTES:
        return FileStatus(paper.paper_id, safe, False, f"File {safe} could not be processed: file is too large")
    pdf_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:  # validate before anything lands in data/pdfs
        tmp_path = Path(tmp) / (safe if safe.lower().endswith(".pdf") else safe + ".bin")
        tmp_path.write_bytes(data)
        check = check_pdf(tmp_path)
        if not check.ok:
            return FileStatus(paper.paper_id, safe, False, f"File {safe} could not be processed: {check.reason}")
        target = pdf_dir / safe
        if target.exists():
            return FileStatus(paper.paper_id, safe, False, f"File {safe} is already in the library")
        shutil.move(str(tmp_path), target)
    status = ingest_paper(paper, target, lib.index, lib.figures, figure_dir)
    if status.ok:
        lib.papers.append(paper)
        _append_catalogue(paper, catalogue_path)
        (lib.index.index_dir / "papers.json").write_text(
            json.dumps([p.model_dump() for p in lib.papers], indent=1), encoding="utf-8")
        report_path = lib.index.index_dir / "ingest_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else []
        report.append(asdict(status))
        report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    else:
        target.unlink(missing_ok=True)
    return status


def run(
    pdf_dir: Path = PDF_DIR,
    catalogue_path: Path = CATALOGUE_PATH,
    index_dir: Path = INDEX_DIR,
    figure_dir: Path = FIGURE_DIR,
    include_test_docs: bool = True,
) -> list[FileStatus]:
    """Rebuild all stores from the catalogue. Returns one status per file."""
    papers = load_catalogue(catalogue_path)
    if not papers and pdf_dir.exists():
        papers = draft_catalogue(pdf_dir, catalogue_path)
        print(f"No catalogue found: drafted {catalogue_path} from {len(papers)} PDFs; please complete it.")
    jobs = [(p, pdf_dir / p.filename) for p in papers]
    if include_test_docs and (TEST_DOC_DIR / INJECTION_PAPER.filename).exists():
        jobs.append((INJECTION_PAPER, TEST_DOC_DIR / INJECTION_PAPER.filename))

    index, figures = ChunkIndex(index_dir), FigureStore(index_dir)
    index.reset()
    figures.reset()
    statuses = []
    for paper, path in jobs:
        status = ingest_paper(paper, path, index, figures, figure_dir)
        statuses.append(status)
        print(
            f"{paper.paper_id:>4} {'OK ' if status.ok else 'ERR'} pages={status.pages:>3} chunks={status.chunks:>4} "
            f"figures={status.figures:>3} suspicious={status.suspicious_chunks} {'' if status.ok else status.message}"
        )
    (index_dir / "papers.json").write_text(json.dumps([p.model_dump() for p, _ in jobs], indent=1), encoding="utf-8")
    (index_dir / "ingest_report.json").write_text(json.dumps([asdict(s) for s in statuses], indent=1), encoding="utf-8")
    return statuses


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ResearchIQ stores from data/pdfs (no LLM calls).")
    parser.add_argument("--pdf-dir", type=Path, default=PDF_DIR)
    parser.add_argument("--catalogue", type=Path, default=CATALOGUE_PATH)
    parser.add_argument("--no-test-docs", action="store_true", help="skip the prompt-injection test PDF")
    args = parser.parse_args()
    statuses = run(args.pdf_dir, args.catalogue, include_test_docs=not args.no_test_docs)
    ok = sum(s.ok for s in statuses)
    print(f"\nIngested {ok}/{len(statuses)} files.")


if __name__ == "__main__":
    main()
