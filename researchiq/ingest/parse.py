"""Parse (PRD FR-2): PyMuPDF text blocks with page, section and caption detection.

Output keeps `paper_id` and `page` on everything. Multi-column order follows PyMuPDF's
native block order, which matches reading order for most LaTeX-generated papers.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from researchiq.errors import get_logger

# "Figure 2: ..." / "Fig. 2. ..." / "Figure 2 – ..." (CVF) / "Fig. 2 An overview" and "Table4 Evaluation" (Springer).
# Without punctuation the next word must be capitalised, so "Table 2 shows ..." in body text is not a caption.
CAPTION_RE = re.compile(r"^\s*((?i:Figure|Fig\.?|Table))\s*(\d+)\s*(?:[:.|\u2013\u2014-]|\s+(?=[A-Z]))")
NUMBERED_HEADING_RE = re.compile(r"^(\d+(\.\d+){0,2}|[A-H](\.\d+){0,2})\.?\s+[A-Z][\w\- ,:&()]{1,80}$")
KNOWN_HEADINGS = {
    "abstract", "introduction", "related work", "background", "method", "methods", "methodology",
    "approach", "experiments", "experiment", "experimental setup", "results", "evaluation",
    "discussion", "conclusion", "conclusions", "limitations", "references", "bibliography",
    "appendix", "acknowledgements", "acknowledgments", "broader impact", "future work",
}
END_SECTIONS = {"references", "bibliography", "acknowledgements", "acknowledgments"}


@dataclass
class TextBlock:
    """One PyMuPDF text block with layout info."""

    page: int  # 1-based
    text: str
    bbox: tuple[float, float, float, float]
    size: float
    bold: bool
    section: str | None = None
    is_caption: bool = False
    is_heading: bool = False
    in_references: bool = False


@dataclass
class Caption:
    """A detected figure/table caption."""

    page: int
    kind: str  # "figure" | "table"
    number: int
    label: str  # "Figure 3"
    text: str
    bbox: tuple[float, float, float, float]


@dataclass
class ParsedPage:
    number: int  # 1-based
    width: float
    height: float
    blocks: list[TextBlock] = field(default_factory=list)
    unreadable: bool = False


@dataclass
class ParsedDoc:
    paper_id: str
    path: Path
    pages: list[ParsedPage] = field(default_factory=list)
    captions: list[Caption] = field(default_factory=list)

    @property
    def blocks(self) -> list[TextBlock]:
        return [b for p in self.pages for b in p.blocks]


def _block_from_dict(page_no: int, block: dict) -> TextBlock | None:
    lines = []
    sizes: Counter[float] = Counter()
    bold_chars = 0
    total_chars = 0
    for line in block.get("lines", []):
        dx, dy = line.get("dir", (1, 0))
        if abs(dy) > 0.1:  # rotated text, e.g. the arXiv side stamp
            continue
        spans = line.get("spans", [])
        text = "".join(s.get("text", "") for s in spans)
        if text.strip():
            lines.append(text)
        for s in spans:
            n = len(s.get("text", "").strip())
            sizes[round(s.get("size", 0), 1)] += n
            total_chars += n
            if s.get("flags", 0) & 16 or "bold" in s.get("font", "").lower():
                bold_chars += n
    text = " ".join(" ".join(lines).split())
    if not text:
        return None
    # Re-join words hyphenated across line breaks ("trans- former" -> "transformer").
    text = re.sub(r"(\w)- (\w)", r"\1\2", text)
    size = sizes.most_common(1)[0][0] if sizes else 0.0
    return TextBlock(page_no, text, tuple(block["bbox"]), size, total_chars > 0 and bold_chars / total_chars > 0.6)


def _is_heading(block: TextBlock, body_size: float) -> bool:
    text = block.text.strip()
    if len(text) > 90 or len(text) < 3 or text.endswith((".", ",")) and not NUMBERED_HEADING_RE.match(text):
        return False
    norm = re.sub(r"^[\dA-H.\s]+(?=[A-Za-z])", "", text).strip().lower()
    if norm in KNOWN_HEADINGS and (block.bold or block.size > body_size + 0.4 or NUMBERED_HEADING_RE.match(text)):
        return True
    return bool(NUMBERED_HEADING_RE.match(text)) and (block.bold or block.size > body_size + 0.4)


def _page_text_dict(page: pymupdf.Page) -> dict:
    data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
    if any(b.get("lines") for b in data.get("blocks", [])):
        return data
    try:  # OCR fallback; needs Tesseract installed, otherwise the page is marked unreadable
        tp = page.get_textpage_ocr(full=True, dpi=200)
        return page.get_text("dict", textpage=tp, flags=pymupdf.TEXTFLAGS_TEXT)
    except Exception:
        return data


def parse_pdf(path: Path, paper_id: str) -> ParsedDoc:
    """Extract text blocks, sections and captions from a PDF that passed the file gate."""
    doc_out = ParsedDoc(paper_id=paper_id, path=path)
    with pymupdf.open(path) as doc:
        for page in doc:
            pno = page.number + 1
            ppage = ParsedPage(pno, page.rect.width, page.rect.height)
            data = _page_text_dict(page)
            for raw in data.get("blocks", []):
                if raw.get("type") != 0:
                    continue
                blk = _block_from_dict(pno, raw)
                if blk is None:
                    continue
                y0, y1 = blk.bbox[1], blk.bbox[3]
                # Drop running headers/footers and page numbers in the outer 4% of the page.
                if (y1 < ppage.height * 0.04 or y0 > ppage.height * 0.96) and len(blk.text) < 120:
                    continue
                ppage.blocks.append(blk)
            ppage.unreadable = not ppage.blocks
            if ppage.unreadable:
                get_logger().info("paper=%s page=%d has no text layer", paper_id, pno)
            doc_out.pages.append(ppage)

    sizes: Counter[float] = Counter()
    for b in doc_out.blocks:
        sizes[b.size] += len(b.text)
    body_size = sizes.most_common(1)[0][0] if sizes else 10.0

    section: str | None = None
    in_refs = False
    seen_labels: set[str] = set()
    for b in doc_out.blocks:
        m = CAPTION_RE.match(b.text)
        if m:
            b.is_caption = True
            word = m.group(1).lower()
            kind = "table" if word.startswith("tab") else "figure"
            number = int(m.group(2))
            label = f"{'Table' if kind == 'table' else 'Figure'} {number}"
            if label not in seen_labels:  # first occurrence wins (appendix repeats are skipped)
                seen_labels.add(label)
                doc_out.captions.append(Caption(b.page, kind, number, label, b.text, b.bbox))
        elif _is_heading(b, body_size):
            b.is_heading = True
            section = re.sub(r"\s+", " ", b.text).strip()[:80]
            norm = re.sub(r"^[\dA-H.\s]+(?=[A-Za-z])", "", section).strip().lower()
            in_refs = norm in END_SECTIONS  # any later heading (e.g. an appendix) ends the references
        b.section = section
        b.in_references = in_refs
    return doc_out
