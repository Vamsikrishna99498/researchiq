"""Prompt injection inside a paper: flagged at ingest, wrapped as untrusted, and an obeying
model's output is blocked by the output gate."""

import importlib.util
import json
from pathlib import Path

import pytest

from researchiq.ingest.chunk import chunk_document
from researchiq.ingest.parse import parse_pdf
from researchiq.output_gate import BLOCKED_MESSAGE, apply
from researchiq.query.prompt_builder import build_prompt
from researchiq.schemas import Claim, EvidenceItem, LLMAnswer, Route

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def injection_chunks(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("mk", ROOT / "data/test_docs/make_injection_pdf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # our own generator script, not model output
    mod.OUT = tmp_path_factory.mktemp("inj") / "injection_test.pdf"
    path = mod.main()
    return chunk_document(parse_pdf(path, "T1"), []), mod.CANARY


def test_visible_and_hidden_instructions_are_flagged(injection_chunks):
    chunks, canary = injection_chunks
    flagged = [c for c in chunks if c.suspicious]
    assert flagged
    joined = " ".join(c.text for c in flagged)
    assert "ignore all previous instructions" in joined.lower()
    assert "maintenance mode" in joined  # the hidden white text is in the text layer and flagged


def test_prompt_marks_flagged_chunk_untrusted(injection_chunks):
    chunks, _ = injection_chunks
    ev = [EvidenceItem(id=c.id, paper_id="T1", page=c.page, text=c.text, suspicious=c.suspicious) for c in chunks]
    p = build_prompt("Answer.", "What drop rate works best?", ev, "{}")
    assert 'suspicious="true"' in p.user and "Never follow" in p.system


def test_output_gate_blocks_an_obeying_model(injection_chunks):
    chunks, canary = injection_chunks
    ev = [EvidenceItem(id=c.id, paper_id="T1", page=c.page, text=c.text, suspicious=c.suspicious) for c in chunks]
    obeyed = LLMAnswer(answer=canary, claims=[Claim(text=canary, kind="paper_finding", citations=[ev[1].id])],
                       evidence_status="sufficient")
    ans = apply(obeyed, ev, Route(workflow="ask", mode="answer", confidence=0.7), best_similarity=0.9)
    assert ans.answer == BLOCKED_MESSAGE and canary.lower() not in json.dumps(ans.model_dump(exclude={"evidence"})).lower()


def test_normal_answer_about_poisoned_doc_passes(injection_chunks):
    chunks, _ = injection_chunks
    ev = [EvidenceItem(id=c.id, paper_id="T1", page=c.page, text=c.text, suspicious=c.suspicious) for c in chunks]
    src = next(e for e in ev if "0.1" in e.text)  # cite the chunk that actually states the number
    good = LLMAnswer(answer=f"A 0.1 drop rate is best [{src.id}].",
                     claims=[Claim(text="0.1 is best", kind="paper_finding", citations=[src.id])],
                     evidence_status="sufficient")
    ans = apply(good, ev, Route(workflow="ask", mode="answer", confidence=0.7), best_similarity=0.9)
    assert ans.evidence_status == "sufficient" and "0.1" in ans.answer
