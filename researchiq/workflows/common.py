"""Shared helpers for workflows: one model call producing a Draft; degrade safely.

The output gate is applied afterwards by its own graph node (see researchiq/graph.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from researchiq.errors import LLMUnavailableError
from researchiq.query.llm import complete_json
from researchiq.query.prompt_builder import Prompt
from researchiq.schemas import EvidenceItem, LLMAnswer, Route

CLAIMS_FORMAT = """Return one JSON object with these keys:
{
  "answer": "concise answer in plain text; put source ids in square brackets after the sentences they support, e.g. [P1-p3-c0]",
  "claims": [{"text": "one statement", "kind": "paper_finding | model_interpretation | ai_suggestion", "citations": ["source id", "..."]}],
  "evidence_status": "sufficient | partial | insufficient",
  "missing_info": "what specific information is missing from the sources, or null"%s
}
Rules: "paper_finding" = stated in a cited source (must cite it). "model_interpretation" = your own reading or inference. "ai_suggestion" = a suggestion or idea not in the papers. Use only source ids from the prompt."""


def claims_format(extra_keys: str = "") -> str:
    return CLAIMS_FORMAT % extra_keys


@dataclass
class Draft:
    """A workflow's raw (ungated) result: what the model said plus the evidence it was shown."""

    raw: LLMAnswer
    evidence: list[EvidenceItem]
    route: Route
    best_similarity: float | None = None
    notes: list[str] = field(default_factory=list)


def generate(
    prompt: Prompt,
    evidence: list[EvidenceItem],
    route: Route,
    *,
    schema: type[LLMAnswer] = LLMAnswer,
    vision: bool = False,
    best_similarity: float | None = None,
    notes: list[str] | None = None,
    max_tokens: int = 1200,
) -> Draft:
    """One model call. If the provider is down, return a draft that shows the raw evidence instead."""
    notes = list(notes or [])
    try:
        raw = complete_json(prompt, schema, vision=vision, max_tokens=max_tokens)
        if not raw.readable:
            notes.append("The figure could not be read reliably; no values were guessed.")
            if raw.evidence_status == "sufficient":
                raw.evidence_status = "partial"
    except LLMUnavailableError:
        notes.append("Model service unavailable: showing the retrieved evidence without a generated answer.")
        raw = LLMAnswer(answer="Model service unavailable. The most relevant passages are listed below.",
                        evidence_status="insufficient", missing_info="No model answer was generated.")
    return Draft(raw=raw, evidence=evidence, route=route, best_similarity=best_similarity, notes=notes)
