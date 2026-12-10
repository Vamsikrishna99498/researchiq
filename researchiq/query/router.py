"""Router (PRD FR-6, rule-based): picks workflow + mode from the question text only.

The router never sees paper text and returns only a validated `Route`, so it cannot answer a
question or be steered by content inside a paper. Anything uncertain falls back to ask/answer.
"""

from __future__ import annotations

import re

from researchiq.catalogue import match_papers
from researchiq.config import ROUTER_MIN_CONFIDENCE
from researchiq.schemas import FigureCard, Paper, Route

FIGURE_REF_RE = re.compile(r"\b(Figure|Fig\.?|Table|Tab\.)\s*(\d+)\b", re.IGNORECASE)
COMPARE_RE = re.compile(
    r"\b(compare|comparison|comparing|versus|vs\.?|differ|differs|difference|differences|contrast|similarit(y|ies)|"
    r"better than|worse than|both papers|trade-?offs? between)\b",
    re.IGNORECASE,
)
EVIDENCE_RE = re.compile(
    r"(enough|sufficient|any)\s+evidence|what\s+(information\s+)?is\s+missing|missing\s+information|"
    r"does\s+the\s+collection|can\s+the\s+papers\s+answer|is\s+there\s+evidence",
    re.IGNORECASE,
)
DIRECTIONS_RE = re.compile(
    r"research\s+(directions?|gaps?|agenda)|future\s+(work|research|directions?)|open\s+(problems?|questions?)|"
    r"follow-?up\s+(questions?|work|studies)|what\s+should\s+(be\s+studied|researchers\s+do)\s+next",
    re.IGNORECASE,
)
LIMITATIONS_RE = re.compile(r"\blimitations?\b|\bweakness(es)?\b|\bshortcomings?\b|\bdrawbacks?\b", re.IGNORECASE)
OVERVIEW_RE = re.compile(
    r"main\s+research\s+problems?|across\s+(the\s+|all\s+)?(papers|collection)|all\s+(the\s+)?papers|"
    r"(selected|these|the)\s+papers\b.*\b(address|approach|differ)|synthes(is|ize|ise)|literature\s+review|"
    r"overview\s+of\s+the\s+(collection|papers|field)|common\s+themes?|recurring",
    re.IGNORECASE,
)
# Concept questions that name no paper: "what is deep learning", "explain self-attention", "define mAP".
GENERAL_RE = re.compile(
    r"^\s*(what\s+(is|are)|what's|whats|define|definition\s+of|explain|describe|how\s+(does|do)|why\s+(is|are|do|does)"
    r"|tell\s+me\s+about|meaning\s+of)\b",
    re.IGNORECASE,
)
COLLECTION_WORDS_RE = re.compile(r"\b(these|this|the)\s+(papers?|methods?|collection|authors?|models?\s+in)\b|\bpapers?\b",
                                 re.IGNORECASE)
DIAGRAM_RE = re.compile(r"\b(architecture|diagram|pipeline|framework|overview figure|block diagram|components|module|flow)\b", re.IGNORECASE)
CHART_RE = re.compile(r"\b(chart|plot|graph|curve|axes|axis|legend|trend|bar|line plot|scatter)\b", re.IGNORECASE)
TABLE_RE = re.compile(r"\b(table|ablation)\b", re.IGNORECASE)

CONFIDENCE = {"figure_ref": 0.95, "compare_keywords": 0.85, "synthesis_keywords": 0.8, "evidence_keywords": 0.8,
              "visual_keywords": 0.7, "general_keywords": 0.75, "default": 0.7}


def figure_ref(question: str) -> str | None:
    """Normalise the first figure/table reference in the question ("fig. 3" → "Figure 3")."""
    m = FIGURE_REF_RE.search(question)
    if not m:
        return None
    word = "Table" if m.group(1).lower().startswith("tab") else "Figure"
    return f"{word} {int(m.group(2))}"


def _visual_mode(question: str, ref: str | None, card: FigureCard | None) -> str:
    if ref and ref.startswith("Table"):
        return "table"
    if DIAGRAM_RE.search(question):
        return "diagram"
    if CHART_RE.search(question):
        return "chart"
    if card is not None and card.kind in ("chart", "diagram", "table"):
        return card.kind
    if TABLE_RE.search(question) and not ref:
        return "table"
    return "chart"


def route(question: str, papers: list[Paper], figure_lookup=None) -> Route:
    """Route a question that already passed the trust gate.

    Args:
        papers: the catalogue, for code-only paper matching.
        figure_lookup: optional callable (paper_id, label) -> FigureCard | None to refine the mode.
    """
    named = match_papers(question, papers)
    ref = figure_ref(question)

    if ref:
        card = figure_lookup(named[0], ref) if (figure_lookup and named) else None
        r = Route(workflow="visual", mode=_visual_mode(question, ref, card), papers=named[:1], figure_ref=ref,
                  confidence=CONFIDENCE["figure_ref"], reason="figure_ref")
    elif COMPARE_RE.search(question) and len(named) >= 2:
        r = Route(workflow="compare", mode="named_papers", papers=named, confidence=CONFIDENCE["compare_keywords"],
                  reason="compare_keywords")
    elif len(named) <= 1 and DIRECTIONS_RE.search(question):
        r = Route(workflow="synthesize", mode="directions", papers=named, confidence=CONFIDENCE["synthesis_keywords"],
                  reason="synthesis_keywords")
    elif not named and LIMITATIONS_RE.search(question):
        r = Route(workflow="synthesize", mode="limitations", confidence=CONFIDENCE["synthesis_keywords"],
                  reason="synthesis_keywords")
    elif not named and OVERVIEW_RE.search(question) and not EVIDENCE_RE.search(question):
        r = Route(workflow="synthesize", mode="overview", confidence=CONFIDENCE["synthesis_keywords"],
                  reason="synthesis_keywords")
    elif EVIDENCE_RE.search(question):
        r = Route(workflow="ask", mode="evidence_check", papers=named, confidence=CONFIDENCE["evidence_keywords"],
                  reason="evidence_keywords")
    elif len(named) == 1 and (DIAGRAM_RE.search(question) or CHART_RE.search(question)):
        r = Route(workflow="visual", mode=_visual_mode(question, None, None), papers=named,
                  confidence=CONFIDENCE["visual_keywords"], reason="visual_keywords")
    elif not named and GENERAL_RE.search(question) and not COLLECTION_WORDS_RE.search(question):
        r = Route(workflow="ask", mode="general", confidence=CONFIDENCE["general_keywords"], reason="general_keywords")
    else:
        r = Route(workflow="ask", mode="answer", papers=named, confidence=CONFIDENCE["default"], reason="default")

    if r.confidence < ROUTER_MIN_CONFIDENCE:
        return Route(workflow="ask", mode="answer", papers=named, confidence=r.confidence, reason="fallback")
    return Route.model_validate(r.model_dump())  # re-validate: extra fields forbidden
