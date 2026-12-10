"""W2 Compare, light (`named_papers` only): per-paper evidence by dimension + each paper's
architecture figure, one model call that returns a comparison table, differences and caveats.

Paper profiles and `by_benchmark` are out of scope (see CLAUDE.md "Agreed scope").
"""

from __future__ import annotations

import re

from researchiq.library import Library, card_to_evidence, hit_to_evidence
from researchiq.query.prompt_builder import build_prompt
from researchiq.schemas import Answer, EvidenceItem, FigureCard, Route
from researchiq.workflows.common import claims_format, run_and_gate

MAX_PAPERS = 3
PER_DIMENSION = 2
MAX_TEXT_PER_PAPER = 8
DEFAULT_DIMENSIONS = ["objective", "method", "architecture", "datasets", "metrics", "results", "limitations"]
DIMENSION_WORDS = {
    "objective": r"objective|goal|problem|motivation",
    "method": r"method|approach|technique|training",
    "architecture": r"architecture|design|component|diagram|model structure",
    "datasets": r"dataset|data|benchmark",
    "metrics": r"metric|evaluat|measure",
    "results": r"result|performance|accuracy|score|better",
    "limitations": r"limitation|weakness|drawback|trade-?off",
}
DIMENSION_QUERIES = {
    "objective": "problem addressed main contribution objective",
    "method": "proposed method approach training procedure",
    "architecture": "model architecture components overview",
    "datasets": "datasets benchmarks used for experiments",
    "metrics": "evaluation metrics",
    "results": "main results performance compared to baselines",
    "limitations": "limitations future work weaknesses",
}

COMPARE_TASK = """Compare the named papers on the requested dimensions using only the sources (and the attached
architecture figures, one per paper, in the order listed in the sources).
- Build a comparison table: one row per dimension, one column per paper (use the paper ids as column names),
  plus a "dimension" column. Each cell is a short phrase with source ids in square brackets, or "not reported".
- In "answer", summarise the key similarities and differences, including one methodological difference.
- Comparability caveats: for results, check same dataset/split, same metric, similar model size, same baselines.
  State each mismatch as a "model_interpretation" claim.
- Conflicts: if the papers report different numbers for the same benchmark and metric, or make claims that
  contradict each other, add an entry to "conflicts" citing a source from EACH side and explaining the likely
  reason (different setting, model size, split, metric definition, ...). Leave "conflicts" empty if there are none.
- Never fill a cell from outside knowledge."""

TABLE_KEY = (
    ',\n  "table": [{"dimension": "method", "P1": "... [P1-p3-c0]", "P2": "..."}]'
    ',\n  "conflicts": [{"topic": "what differs", "sources": ["id from paper A", "id from paper B"], "note": "likely reason"}]'
)


def dimensions_for(question: str) -> list[str]:
    dims = [d for d, pat in DIMENSION_WORDS.items() if re.search(pat, question, re.IGNORECASE)]
    return dims or DEFAULT_DIMENSIONS


def architecture_card(paper_id: str, lib: Library) -> FigureCard | None:
    cards = lib.figures.by_paper(paper_id)
    diagrams = [c for c in cards if c.kind == "diagram"]
    if len(diagrams) == 1:
        return diagrams[0]
    pool = diagrams or [c for c in cards if c.kind != "table"]
    if not pool:
        return None
    ids = {c.id for c in pool}
    for hit in lib.figures.search_images("architecture overview diagram of the model", k=len(cards), paper_ids=[paper_id]):
        if hit.card.id in ids:
            return hit.card
    return min(pool, key=lambda c: c.number)


def run(question: str, route: Route, lib: Library) -> Answer:
    papers = route.papers[:MAX_PAPERS]
    dims = dimensions_for(question)
    evidence: list[EvidenceItem] = []
    images: list[str] = []
    seen: set[str] = set()
    best = 0.0
    for pid in papers:
        per_paper = 0
        for dim in dims:
            for h in lib.index.search(f"{DIMENSION_QUERIES[dim]} {question}", k=PER_DIMENSION, paper_ids=[pid]):
                if h.chunk.id not in seen and per_paper < MAX_TEXT_PER_PAPER:
                    seen.add(h.chunk.id)
                    evidence.append(hit_to_evidence(h))
                    best = max(best, h.dense)
                    per_paper += 1
        if "architecture" in dims:
            card = architecture_card(pid, lib)
            if card:
                # The figure's chunk may already be in the evidence; replace it with the full card.
                evidence = [e for e in evidence if e.id != card.id]
                seen.add(card.id)
                evidence.append(card_to_evidence(card))
                images.append(card.image_path)

    names = ", ".join(f"{pid} = {lib.title(pid)}" for pid in papers)
    task = f"{COMPARE_TASK}\nPapers: {names}\nDimensions: {', '.join(dims)}"
    prompt = build_prompt(task, question, evidence, claims_format(TABLE_KEY), images=images)
    notes = [f"Compared {len(papers)} papers on: {', '.join(dims)}."]
    return run_and_gate(prompt, evidence, route, vision=bool(images), best_similarity=best, notes=notes,
                        max_tokens=1800)
