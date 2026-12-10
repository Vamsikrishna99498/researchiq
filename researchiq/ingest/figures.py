"""Figure/table cards (PRD FR-3, no LLM): locate each captioned region, crop it to PNG,
link referring paragraphs, and guess the kind from the caption.

Region heuristic: figures usually sit ABOVE their caption, tables BELOW. Candidate regions
are embedded images, clustered vector drawings and detected tables in the caption's column,
between the caption and the neighbouring caption (or page edge). If nothing is found we fall
back to a fixed-size band next to the caption and mark the card as possibly unreadable.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from researchiq.errors import get_logger
from researchiq.ingest.file_gate import looks_like_injection
from researchiq.ingest.parse import Caption, ParsedDoc
from researchiq.schemas import FigureCard

CROP_DPI = 150
MIN_REGION_AREA = 1500.0  # pt^2; smaller drawings are rules/underlines, not figures
FALLBACK_BAND = 260.0  # pt

DIAGRAM_WORDS = r"architecture|overview|framework|pipeline|illustration|schematic|diagram|structure|module|block|workflow|design|overall|model\b|network|encoder|decoder|attention mechanism"
CHART_WORDS = r"accuracy|performance|\bvs\.?|versus|curve|plot|scaling|trade-?off|throughput|latency|distribution|histogram|ablation|map\b|top-1|flops|epoch|loss|speed|comparison|results? (on|of)|as a function"


def guess_kind(caption: Caption) -> str:
    """Classify a caption as chart / diagram / table / other with keyword counts."""
    if caption.kind == "table":
        return "table"
    text = caption.text.lower()
    diagram = len(re.findall(DIAGRAM_WORDS, text))
    chart = len(re.findall(CHART_WORDS, text))
    if diagram == chart == 0:
        return "other"
    return "diagram" if diagram > chart else "chart"


def figure_id(paper_id: str, caption: Caption) -> str:
    return f"{paper_id}-{'tab' if caption.kind == 'table' else 'fig'}{caption.number}"


def is_two_column(doc: ParsedDoc, page_no: int, page_width: float) -> bool:
    """A page is two-column if most of its long body blocks are narrower than half the page."""
    long_blocks = [b for b in doc.blocks if b.page == page_no and len(b.text) > 150 and not b.is_caption]
    if not long_blocks:
        return False
    narrow = sum(1 for b in long_blocks if b.bbox[2] - b.bbox[0] < page_width * 0.55)
    return narrow > len(long_blocks) / 2


def _column(caption: Caption, page_width: float, two_col: bool) -> tuple[float, float]:
    x0, _, x1, _ = caption.bbox
    if two_col and x1 - x0 < page_width * 0.55:  # caption sits in one column
        return (0.0, page_width / 2 + 10) if (x0 + x1) / 2 < page_width / 2 else (page_width / 2 - 10, page_width)
    return 0.0, page_width


def _candidates(page: pymupdf.Page, want_tables: bool) -> list[pymupdf.Rect]:
    rects: list[pymupdf.Rect] = []
    try:
        rects += [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()]
    except Exception:
        pass
    try:
        rects += [pymupdf.Rect(r) for r in page.cluster_drawings()]
    except Exception:
        pass
    if want_tables:
        try:
            rects += [pymupdf.Rect(t.bbox) for t in page.find_tables().tables]
        except Exception:
            pass
    big = [r for r in rects if r.get_area() >= MIN_REGION_AREA]
    if want_tables:  # booktabs tables are mostly thin horizontal rules that cluster_drawings skips
        try:
            for d in page.get_drawings():
                r = pymupdf.Rect(d["rect"])
                if r.width > 60 and r.height < 3:
                    big.append(r + (0, -2, 0, 2))
        except Exception:
            pass
        try:  # table rows: short or number-heavy text blocks bridge the gaps between rules
            for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
                if _looks_like_table_text(text):
                    big.append(pymupdf.Rect(x0, y0, x1, y1))
        except Exception:
            pass
    page_rect = page.rect
    return [r & page_rect for r in big if not (r & page_rect).is_empty]


def _looks_like_table_text(text: str) -> bool:
    """Table cells/rows: short, or with many digits; never a caption or a long prose paragraph."""
    t = " ".join(text.split())
    if not t or CAPTION_START_RE.match(t) or len(t) > 400:
        return False
    digits = sum(ch.isdigit() for ch in t)
    return len(t) < 80 or digits / len(t) > 0.12


CAPTION_START_RE = re.compile(r"^(Figure|Fig\.?|Table)\s*\d+", re.IGNORECASE)

MAX_GAP = 40.0  # pt; regions further apart than this belong to something else
TIE_MARGIN = 6.0  # pt; the conventional side wins unless the other side is clearly closer


def _grow(cands: list[pymupdf.Rect], start_y: float, downward: bool) -> pymupdf.Rect | None:
    """Union candidates outward from the caption edge, stopping at the first large vertical gap."""
    ordered = sorted(cands, key=lambda r: r.y0 if downward else -r.y1)
    region: pymupdf.Rect | None = None
    edge = start_y
    for r in ordered:
        gap = (r.y0 - edge) if downward else (edge - r.y1)
        if gap > MAX_GAP:
            break
        region = pymupdf.Rect(r) if region is None else region | r
        edge = max(edge, r.y1) if downward else min(edge, r.y0)
    return region


def _region(
    page: pymupdf.Page, cap: Caption, page_caps: list[Caption], two_col: bool
) -> tuple[pymupdf.Rect, bool]:
    """Return (crop rect including the caption, found_by_layout)."""
    cap_rect = pymupdf.Rect(cap.bbox)
    col0, col1 = _column(cap, page.rect.width, two_col)
    above_limit = max([c.bbox[3] for c in page_caps if c.bbox[3] <= cap_rect.y0 + 1 and c is not cap], default=0.0)
    below_limit = min([c.bbox[1] for c in page_caps if c.bbox[1] >= cap_rect.y1 - 1 and c is not cap], default=page.rect.height)

    def in_column(r: pymupdf.Rect) -> bool:
        overlap = min(r.x1, col1) - max(r.x0, col0)
        return overlap > 0.5 * min(r.width, col1 - col0)

    cands = [r for r in _candidates(page, cap.kind == "table") if in_column(r)]
    above = [r for r in cands if r.y1 <= cap_rect.y0 + 8 and r.y0 >= above_limit - 2]
    below = [r for r in cands if r.y0 >= cap_rect.y1 - 8 and r.y1 <= below_limit + 2]
    # Conventions differ (CVF puts table captions below the table, Springer above), so grow in both
    # directions and keep the side whose nearest region touches the caption; ties go to the usual side.
    order = [(below, True), (above, False)] if cap.kind == "table" else [(above, False), (below, True)]
    options = []
    for rank, (group, downward) in enumerate(order):
        region = _grow(group, cap_rect.y1 if downward else cap_rect.y0, downward) if group else None
        if region is not None:
            gap = (region.y0 - cap_rect.y1) if downward else (cap_rect.y0 - region.y1)
            options.append((max(gap, 0.0) + (0.0 if rank == 0 else TIE_MARGIN), region))
    if options:
        _, region = min(options, key=lambda o: o[0])
        return (region | cap_rect) & page.rect, True
    if cap.kind == "table":
        band = pymupdf.Rect(col0, cap_rect.y0, col1, min(cap_rect.y1 + FALLBACK_BAND, below_limit))
    else:
        band = pymupdf.Rect(col0, max(cap_rect.y0 - FALLBACK_BAND, above_limit), col1, cap_rect.y1)
    return band & page.rect, False


def _referring_paragraphs(doc: ParsedDoc, cap: Caption, limit: int = 3) -> list[str]:
    word = r"(Table|Tab\.)" if cap.kind == "table" else r"(Figure|Fig\.?|Figs\.?)"
    pattern = re.compile(rf"\b{word}\s*{cap.number}(?!\d)", re.IGNORECASE)
    found: list[str] = []
    for b in doc.blocks:
        if b.is_caption or b.in_references or not pattern.search(b.text):
            continue
        found.append(b.text[:700])
        if len(found) >= limit:
            break
    return found


def extract_figures(doc: ParsedDoc, figure_dir: Path) -> list[FigureCard]:
    """Build one FigureCard per detected caption, saving crops to `figure_dir`."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    cards: list[FigureCard] = []
    with pymupdf.open(doc.path) as pdf:
        for cap in doc.captions:
            try:
                page = pdf.load_page(cap.page - 1)
                page_caps = [c for c in doc.captions if c.page == cap.page]
                two_col = is_two_column(doc, cap.page, page.rect.width)
                rect, found = _region(page, cap, page_caps, two_col)
                rect = (rect + (-4, -4, 4, 4)) & page.rect  # small margin so edge rules survive
                fid = figure_id(doc.paper_id, cap)
                out = figure_dir / f"{fid}.png"
                page.get_pixmap(clip=rect, dpi=CROP_DPI).save(out)
                region_text = " ".join(page.get_text("text", clip=rect).split())[:3000]
                refs = _referring_paragraphs(doc, cap)
                cards.append(
                    FigureCard(
                        id=fid,
                        paper_id=doc.paper_id,
                        page=cap.page,
                        kind=guess_kind(cap),
                        label=cap.label,
                        number=cap.number,
                        caption=cap.text[:1500],
                        bbox=(rect.x0, rect.y0, rect.x1, rect.y1),
                        image_path=str(out),
                        region_text=region_text,
                        referring_paragraphs=refs,
                        readable=found and rect.get_area() > MIN_REGION_AREA,
                        suspicious=any(looks_like_injection(t) for t in [cap.text, region_text, *refs]),
                    )
                )
            except Exception as exc:  # one bad figure never stops the paper
                get_logger().warning("figure extraction failed paper=%s label=%s: %s", doc.paper_id, cap.label, exc)
    return cards
