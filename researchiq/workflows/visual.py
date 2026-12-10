"""W3 Visual (modes `chart`, `diagram`, `table`): interpret one figure or table with the vision model.

Steps (PRD FR-7):
1. Locate the figure: metadata lookup if named; otherwise rank the paper's figure cards by CLIP
   image similarity + text search over captions/referring paragraphs (RRF).
2. Gather image + caption + text inside the region + referring paragraphs + nearby page text.
3. `table` questions about conclusions also pull the paper's results/discussion/conclusion text.
4. One vision call with a mode-specific prompt.
5. Unreadable → say so, never guess values.
6. Figure not found → return None; the graph then routes to W1 once, with a note.
One LLM call.
"""

from __future__ import annotations

import re

from researchiq.library import Library, card_to_evidence
from researchiq.query.prompt_builder import build_prompt
from researchiq.schemas import EvidenceItem, FigureCard, LLMAnswer, Route
from researchiq.workflows.common import Draft, claims_format, generate

RRF_K = 60
CONCLUSION_RE = re.compile(r"conclu|claim|support|indicat|suggest|author|finding|relate", re.IGNORECASE)

MODE_TASKS = {
    "chart": """Interpret the attached chart/plot together with its caption and the referring paragraphs.
Describe: what the x and y axes show (with units if visible), what the legend entries/series are,
the main trend(s), and the key data points or comparisons relevant to the question.""",
    "diagram": """Interpret the attached architecture/system diagram together with its caption and referring paragraphs.
Describe: the main components (as labelled), how data or control flows between them (inputs → steps → outputs),
and the role of each major component relevant to the question.""",
    "table": """Interpret the attached table (also given as extracted text) together with its caption and referring paragraphs.
Describe: what the rows and columns represent, which method/setting is best on which metric (quote exact values),
notable differences or ablation deltas, and whether the table supports the authors' stated conclusions
(cite the conclusion text if provided).""",
}

COMMON_RULES = """
Rules for visual content:
- Read values only if they are clearly legible in the image or present in the extracted text; never guess numbers.
- If the image is unreadable, too small, or does not match the caption, set "readable" to false and say what you could not read.
- Statements visible in the figure/table or caption are "paper_finding" and cite the figure id; your own inferences are "model_interpretation".
- Cite the figure/table id (e.g. P3-fig2) and any text source ids you used."""

READABLE_KEY = ',\n  "readable": true'


def _rank_cards(question: str, route: Route, lib: Library, cards: list[FigureCard]) -> list[FigureCard]:
    """Rank candidate cards by CLIP image similarity and text similarity of their caption chunks (RRF)."""
    ids = {c.id for c in cards}
    scores: dict[str, float] = {}
    image_hits = [h for h in lib.figures.search_images(question, k=max(len(ids), 5), paper_ids=route.papers or None)
                  if h.card.id in ids]
    text_hits = [e for e in lib.retrieve(question, k=20, paper_ids=route.papers or None, types=["figure", "table"])
                 if e.id in ids]
    for ranked in ([h.card.id for h in image_hits], [e.id for e in text_hits]):
        for r, cid in enumerate(ranked):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + r + 1)
    return sorted(cards, key=lambda c: scores.get(c.id, 0.0), reverse=True)


def locate(question: str, route: Route, lib: Library) -> FigureCard | None:
    """Find the figure/table the question is about."""
    if route.figure_ref:
        if route.papers:
            return lib.find_figure(route.papers[0], route.figure_ref)
        same_label = [c for c in lib.figures.cards.values() if c.label.lower() == route.figure_ref.lower()]
        if len(same_label) <= 1:
            return same_label[0] if same_label else None
        return _rank_cards(question, route, lib, same_label)[0]
    pool = [c for p in route.papers for c in lib.figures.by_paper(p)] if route.papers else list(lib.figures.cards.values())
    preferred = [c for c in pool if c.kind == route.mode] or pool
    ranked = _rank_cards(question, route, lib, preferred)
    return ranked[0] if ranked else None


def gather(question: str, route: Route, card: FigureCard, lib: Library) -> list[EvidenceItem]:
    """Evidence for one figure: the card itself, text on the same page, and conclusions for tables."""
    evidence = [card_to_evidence(card)]
    seen = {card.id}
    page_hits = [e for e in lib.retrieve(f"{card.label} {card.caption[:200]}", k=8, paper_ids=[card.paper_id],
                                         types=["text"]) if e.page == card.page][:2]
    extra = []
    if route.mode == "table" and CONCLUSION_RE.search(question):
        extra = lib.retrieve(f"results discussion conclusion {question}", k=3, paper_ids=[card.paper_id], types=["text"])
    for e in page_hits + extra:
        if e.id not in seen:
            seen.add(e.id)
            evidence.append(e)
    return evidence


def not_found_note(route: Route, lib: Library) -> str:
    where = f" in {lib.title(route.papers[0])}" if route.papers else ""
    return f"{route.figure_ref or 'A matching figure'} was not found{where}; answered from the text instead."


def ambiguous_papers(route: Route, lib: Library) -> list[str]:
    """Papers that all have the referenced figure/table when the question names no paper."""
    if not route.figure_ref or route.papers:
        return []
    ids = sorted({c.paper_id for c in lib.figures.cards.values() if c.label.lower() == route.figure_ref.lower()})
    return ids if len(ids) > 1 else []


def clarification(route: Route, lib: Library, paper_ids: list[str]) -> Draft:
    """Ask which paper is meant instead of guessing (no LLM call)."""
    names = ", ".join(f"{pid} {lib.paper(pid).short_name or lib.title(pid)}" for pid in paper_ids)
    example = lib.paper(paper_ids[0]).short_name or paper_ids[0]
    text = (f"{route.figure_ref} appears in {len(paper_ids)} papers ({names}). Which paper do you mean? "
            f"For example: \"Explain {route.figure_ref} of {example}\".")
    raw = LLMAnswer(answer=text, evidence_status="insufficient",
                    missing_info=f"The question does not say which paper's {route.figure_ref} it is about.")
    return Draft(raw=raw, evidence=[], route=route, notes=["Not answered: the figure reference is ambiguous."])


def run(question: str, route: Route, lib: Library) -> Draft | None:
    """Interpret a figure/table. Returns None if it cannot be found (the graph falls back to W1)."""
    candidates = ambiguous_papers(route, lib)
    if candidates:
        return clarification(route, lib, candidates)
    card = locate(question, route, lib)
    if card is None:
        return None

    mode = route.mode if route.mode in MODE_TASKS else ("table" if card.kind == "table" else "chart")
    route = route.model_copy(update={"mode": mode, "papers": [card.paper_id], "figure_ref": card.label})
    evidence = gather(question, route, card, lib)
    notes = [f"Interpreting {card.label} of {lib.title(card.paper_id)} (page {card.page})."]
    if not card.readable:
        notes.append("The figure region was located approximately; the crop may be incomplete.")
    prompt = build_prompt(MODE_TASKS[mode] + COMMON_RULES, question, evidence, claims_format(READABLE_KEY),
                          images=[card.image_path])
    return generate(prompt, evidence, route, vision=True, notes=notes, max_tokens=1400)
