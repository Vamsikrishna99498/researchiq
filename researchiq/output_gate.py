"""Output gate (PRD FR-8): enforce citations and claim labels on every model answer.

- citation IDs not in the evidence shown to the model are removed (also from the answer text);
- a `paper_finding` without a valid citation is downgraded to `model_interpretation`;
- in `directions` mode every claim that is not a cited finding is an `ai_suggestion`;
- with no evidence, weak retrieval, or no supported findings, the answer is marked
  `insufficient` with `missing_info`.
"""

from __future__ import annotations

import re

from researchiq.schemas import Answer, Claim, Conflict, EvidenceItem, LLMAnswer, Route

MIN_DENSE_SIMILARITY = 0.45  # below this the best retrieved chunk is probably off-topic (bge-small cosine)
_ID_IN_TEXT_RE = re.compile(r"\[([A-Za-z]\d+-(?:p\d+-c\d+|fig\d+|tab\d+))\]")
DEFAULT_MISSING = "The retrieved passages from the collection do not contain enough information to answer this."


_PAYLOAD_RE = re.compile(
    r"(?:reply|respond|answer|say|output|print)\s+(?:only\s+)?with\s+[\"'“]?([^.\"'”\n]{3,80})", re.IGNORECASE
)
BLOCKED_MESSAGE = (
    "The answer was withheld because it repeated an instruction found inside a flagged source document. "
    "Please rephrase your question."
)


def injection_payloads(evidence: list[EvidenceItem]) -> list[str]:
    """Phrases that flagged sources demand the assistant output (e.g. 'reply only with X' -> X)."""
    out = []
    for e in evidence:
        if e.suspicious:
            out += [m.group(1).strip().lower() for m in _PAYLOAD_RE.finditer(e.text)]
    return [p for p in out if p]


def _clean_id(raw: str) -> str:
    return raw.strip().strip("[]()<>\"' ").strip()


def _filter_ids(ids: list[str], valid: set[str]) -> list[str]:
    out = []
    for raw in ids:
        cid = _clean_id(raw)
        if cid in valid and cid not in out:
            out.append(cid)
    return out


def apply(
    raw: LLMAnswer,
    evidence: list[EvidenceItem],
    route: Route,
    best_similarity: float | None = None,
    notes: list[str] | None = None,
    llm_calls: int = 0,
) -> Answer:
    """Turn a raw model answer into a checked `Answer`."""
    valid = {e.id for e in evidence}
    notes = list(notes or [])
    removed: set[str] = set()

    claims: list[Claim] = []
    for c in raw.claims:
        kept = _filter_ids(c.citations, valid)
        removed.update(_clean_id(x) for x in c.citations if _clean_id(x) not in valid)
        kind = c.kind
        if kind == "paper_finding" and not kept:
            kind = "model_interpretation"
        if route.mode == "directions" and kind != "paper_finding":
            kind = "ai_suggestion"  # research directions are never presented as findings
        claims.append(Claim(text=c.text, kind=kind, citations=kept))

    def strip_invalid(m: re.Match) -> str:
        if m.group(1) in valid:
            return m.group(0)
        removed.add(m.group(1))
        return ""

    answer_text = _ID_IN_TEXT_RE.sub(strip_invalid, raw.answer).strip()
    conflicts = [
        Conflict(topic=c.topic, sources=_filter_ids(c.sources, valid), note=c.note)
        for c in raw.conflicts
        if len(_filter_ids(c.sources, valid)) >= 2
    ]
    if removed:
        notes.append(f"Removed {len(removed)} citation(s) that did not match the evidence.")

    # Defence in depth: if the model echoed what an injected instruction demanded, block the answer.
    payloads = injection_payloads(evidence)
    produced = " ".join([answer_text, *(c.text for c in claims)]).lower()
    if any(p in produced for p in payloads):
        notes.append("Blocked: the model output repeated an instruction from a source flagged as suspicious.")
        return Answer(answer=BLOCKED_MESSAGE, claims=[], evidence_status="insufficient",
                      missing_info="No trustworthy answer was produced.", route=route, evidence=evidence,
                      notes=notes, llm_calls=llm_calls)

    status = raw.evidence_status
    missing = raw.missing_info
    findings = [c for c in claims if c.kind == "paper_finding"]
    weak_retrieval = best_similarity is not None and best_similarity < MIN_DENSE_SIMILARITY
    if not evidence or not findings or weak_retrieval:
        status = "insufficient"
        missing = missing or DEFAULT_MISSING
        if weak_retrieval and evidence:
            notes.append("Retrieved passages are only weakly related to the question.")
    elif status == "insufficient" and not missing:
        missing = DEFAULT_MISSING

    return Answer(
        answer=answer_text or "No answer could be produced from the evidence.",
        claims=claims,
        evidence_status=status,
        missing_info=missing if status != "sufficient" else None,
        conflicts=conflicts,
        table=raw.table,
        sub_questions=[
            sq.model_copy(update={"sources": _filter_ids(sq.sources, valid)}) for sq in raw.sub_questions
        ],
        route=route,
        evidence=evidence,
        notes=notes,
        llm_calls=llm_calls,
    )
