"""W1 Ask (modes `answer`, `evidence_check`, `general`): hybrid search, sub-question coverage, cited answer.

`general` handles concept questions that name no paper ("what is deep learning?"): it answers from the
papers with citations where they cover the concept, otherwise gives a short background explanation that
is labelled as NOT coming from the papers (claims are model interpretations), and stays within ML/AI/CV.
One LLM call."""

from __future__ import annotations

from researchiq.library import Library
from researchiq.query.prompt_builder import build_prompt
from researchiq.schemas import Route
from researchiq.workflows.common import Draft, claims_format, generate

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

GENERAL_TASK = """The user asks a general concept question (it names no paper).
1. If the sources explain or define the concept, answer from them and cite them ("paper_finding").
2. Otherwise give a short, accurate background explanation (3-5 sentences) from general knowledge. Every
   such statement is a "model_interpretation" with NO citations, and the answer must start with
   "General background (not from the papers):".
3. Then name which papers in the sources relate to the concept, citing them.
4. Set "in_scope" to false if the question is not about machine learning, AI, deep learning or computer
   vision; in that case answer only "This assistant covers machine learning and computer-vision research."
Never invent citations, paper results or numbers."""

GENERAL_KEYS = ',\n  "in_scope": true'

SUBQ_KEYS = ',\n  "sub_questions": [{"question": "...", "coverage": "covered | partly | not_covered", "sources": ["source id"]}]'


def run(question: str, route: Route, lib: Library, notes: list[str] | None = None) -> Draft:
    """Answer a targeted question from passages anywhere in the collection (filtered by named papers)."""
    evidence = lib.retrieve(question, k=TOP_K, candidates=TOP_CANDIDATES, paper_ids=route.papers or None)
    best = max((e.score for e in evidence), default=0.0)
    if route.mode == "general":
        prompt = build_prompt(GENERAL_TASK, question, evidence, claims_format(GENERAL_KEYS))
        return generate(prompt, evidence, route, best_similarity=best, notes=notes)
    task = EVIDENCE_CHECK_TASK if route.mode == "evidence_check" else ASK_TASK
    prompt = build_prompt(task, question, evidence, claims_format(SUBQ_KEYS))
    return generate(prompt, evidence, route, best_similarity=best, notes=notes)
