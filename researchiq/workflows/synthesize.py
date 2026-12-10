"""W4 Synthesize, light (modes `overview`, `limitations`, `directions`): one model call over a few
short, mode-specific passages from EVERY paper in the collection (no paper profiles).

Covering each paper explicitly (instead of a global top-k) keeps collection-wide answers from
being dominated by one paper. Passages are trimmed to keep the single prompt small.
"""

from __future__ import annotations

from researchiq.library import Library, hit_to_evidence
from researchiq.query.prompt_builder import build_prompt
from researchiq.schemas import Answer, EvidenceItem, Route
from researchiq.workflows.common import claims_format, run_and_gate

PASSAGE_CHARS = 900
MODE_QUERIES = {
    "overview": ["research problem addressed and main contribution", "proposed approach method"],
    "limitations": ["limitations of our approach weaknesses we acknowledge", "future work remains open"],
    "directions": ["limitations future work open problems", "conclusion main findings"],
}

MODE_TASKS = {
    "overview": """Write a concise literature synthesis of the whole collection.
- For each paper, identify the research problem and the proposed approach (cite it).
- Then group the papers into themes, and explain how the approaches differ and where they agree.
- Mention every paper at least once; if a paper's sources say nothing relevant, say so.""",
    "limitations": """Report the limitations the authors EXPLICITLY acknowledge.
- Only include limitations stated in the sources (cite each); do not infer unstated weaknesses as findings.
- Cluster similar limitations and say how many papers share each cluster (e.g. "3 papers: P1, P4, P7").
- Say which papers' sources mention no limitations.""",
    "directions": """Suggest research directions based on the collection.
- First give the evidence: limitations, gaps or open problems stated in the sources ("paper_finding", cited).
- Then give each direction as an "ai_suggestion" claim, citing the evidence it builds on.
- Make it explicit in the answer which parts are evidence from the papers and which are your own synthesis.""",
}


def collect(route: Route, lib: Library, question: str) -> tuple[list[EvidenceItem], float]:
    """A few trimmed passages per paper for the mode (test documents are excluded unless named)."""
    paper_ids = route.papers or [p.paper_id for p in lib.papers if not p.paper_id.startswith("T")]
    evidence: list[EvidenceItem] = []
    seen: set[str] = set()
    best = 0.0
    for pid in paper_ids:
        for q in MODE_QUERIES[route.mode]:
            for h in lib.index.search(f"{q} {question}", k=1, paper_ids=[pid], types=["text"]):
                if h.chunk.id in seen:
                    continue
                seen.add(h.chunk.id)
                item = hit_to_evidence(h)
                item.text = item.text[:PASSAGE_CHARS]
                evidence.append(item)
                best = max(best, h.dense)
    return evidence, best


def run(question: str, route: Route, lib: Library) -> Answer:
    evidence, best = collect(route, lib, question)
    papers = sorted({e.paper_id for e in evidence})
    names = "; ".join(f"{pid} = {lib.title(pid)}" for pid in papers)
    task = f"{MODE_TASKS[route.mode]}\nPapers in the collection: {names}"
    prompt = build_prompt(task, question, evidence, claims_format())
    notes = [f"Synthesised over {len(papers)} papers ({len(evidence)} passages)."]
    if route.mode == "directions":
        notes.append("Research directions are AI-generated suggestions, not findings from the papers.")
    return run_and_gate(prompt, evidence, route, best_similarity=best, notes=notes, max_tokens=1800)
