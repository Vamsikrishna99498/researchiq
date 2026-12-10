"""W1 Ask (modes `answer`, `evidence_check`): hybrid search, sub-question coverage, cited answer.
One LLM call."""

from __future__ import annotations

from researchiq.library import Library, hit_to_evidence
from researchiq.query.prompt_builder import build_prompt
from researchiq.schemas import Answer, Route
from researchiq.workflows.common import claims_format, run_and_gate

TOP_CANDIDATES = 20
TOP_K = 8

ASK_TASK = """Answer the user's research question from the sources.
1. Split the question into its sub-questions (1-4).
2. For each sub-question decide: covered, partly or not_covered by the sources, and list the source ids used.
3. Answer only the covered parts. For anything not covered, say exactly what information is missing.
Do not use outside knowledge to fill gaps."""

EVIDENCE_CHECK_TASK = """The user asks whether the collection has enough evidence to answer a question.
1. Split the question into its sub-questions (1-4).
2. For each sub-question decide: covered, partly or not_covered by the sources, with the source ids that support it.
3. In "answer", state clearly whether the evidence is enough, summarise what IS supported (with citations),
   and list specifically what is missing. Do not answer from outside knowledge."""

SUBQ_KEYS = ',\n  "sub_questions": [{"question": "...", "coverage": "covered | partly | not_covered", "sources": ["source id"]}]'


def run(question: str, route: Route, lib: Library, notes: list[str] | None = None) -> Answer:
    """Answer a targeted question from passages anywhere in the collection (filtered by named papers)."""
    hits = lib.index.search(question, k=TOP_K, candidates=TOP_CANDIDATES, paper_ids=route.papers or None)
    evidence = [hit_to_evidence(h) for h in hits]
    task = EVIDENCE_CHECK_TASK if route.mode == "evidence_check" else ASK_TASK
    prompt = build_prompt(task, question, evidence, claims_format(SUBQ_KEYS))
    best = max((h.dense for h in hits), default=0.0)
    return run_and_gate(prompt, evidence, route, best_similarity=best, notes=notes)
