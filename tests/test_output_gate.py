"""Output gate: invented citations removed, uncited findings downgraded, weak evidence abstains."""

from researchiq.output_gate import apply
from researchiq.schemas import Claim, EvidenceItem, LLMAnswer, Route

ROUTE = Route(workflow="ask", mode="answer", confidence=0.7)
EVIDENCE = [EvidenceItem(id="P1-p2-c0", paper_id="P1", page=2, text="MAE masks 75% of patches.")]


def test_removes_invented_ids_and_downgrades():
    raw = LLMAnswer(
        answer="MAE masks 75% [P1-p2-c0] and uses ViT [P9-p1-c0].",
        claims=[
            Claim(text="MAE masks 75% of patches", kind="paper_finding", citations=["[P1-p2-c0]", "P9-p1-c0"]),
            Claim(text="It is fast", kind="paper_finding", citations=["P7-fig1"]),
        ],
        evidence_status="sufficient",
    )
    ans = apply(raw, EVIDENCE, ROUTE, best_similarity=0.8)
    assert ans.claims[0].citations == ["P1-p2-c0"] and ans.claims[0].kind == "paper_finding"
    assert ans.claims[1].kind == "model_interpretation" and ans.claims[1].citations == []
    assert "P9-p1-c0" not in ans.answer and "[P1-p2-c0]" in ans.answer
    assert ans.evidence_status == "sufficient" and any("Removed" in n for n in ans.notes)


def test_no_supported_findings_is_insufficient():
    raw = LLMAnswer(answer="Probably yes.", claims=[Claim(text="x", kind="paper_finding", citations=[])],
                    evidence_status="sufficient")
    ans = apply(raw, EVIDENCE, ROUTE, best_similarity=0.8)
    assert ans.evidence_status == "insufficient" and ans.missing_info


def test_weak_retrieval_is_insufficient():
    raw = LLMAnswer(answer="a", claims=[Claim(text="a", kind="paper_finding", citations=["P1-p2-c0"])],
                    evidence_status="sufficient")
    assert apply(raw, EVIDENCE, ROUTE, best_similarity=0.1).evidence_status == "insufficient"


def test_no_evidence_is_insufficient():
    ans = apply(LLMAnswer(answer="a"), [], ROUTE)
    assert ans.evidence_status == "insufficient" and ans.missing_info


def test_directions_mode_labels_suggestions():
    route = Route(workflow="synthesize", mode="directions", confidence=0.8)
    raw = LLMAnswer(answer="a", claims=[
        Claim(text="MAE masks 75%", kind="paper_finding", citations=["P1-p2-c0"]),
        Claim(text="Study adaptive masking", kind="model_interpretation", citations=["P1-p2-c0"]),
        Claim(text="Uncited 'finding'", kind="paper_finding", citations=[]),
    ])
    kinds = [c.kind for c in apply(raw, EVIDENCE, route, best_similarity=0.8).claims]
    assert kinds == ["paper_finding", "ai_suggestion", "ai_suggestion"]


def test_finding_with_number_not_in_source_is_downgraded():
    raw = LLMAnswer(answer="MAE masks 90% of patches [P1-p2-c0].",
                    claims=[Claim(text="MAE masks 90% of patches", kind="paper_finding", citations=["P1-p2-c0"]),
                            Claim(text="MAE masks 75% of patches", kind="paper_finding", citations=["P1-p2-c0"])],
                    evidence_status="sufficient")
    ans = apply(raw, EVIDENCE, ROUTE, best_similarity=0.8)
    assert [c.kind for c in ans.claims] == ["model_interpretation", "paper_finding"]
    assert any("90" in n and "Numbers not found" in n for n in ans.notes)


def test_numbers_ignore_ids_figure_refs_and_years():
    from researchiq.output_gate import numbers_in

    assert numbers_in("In Figure 12 (2025) [P3-p14-c2] it reaches 81.2% and 1,000 images") == {"81.2", "1000"}


def test_answer_without_inline_citation_is_not_sufficient():
    raw = LLMAnswer(answer="MAE masks most patches.",
                    claims=[Claim(text="MAE masks 75% of patches", kind="paper_finding", citations=["P1-p2-c0"])],
                    evidence_status="sufficient")
    ans = apply(raw, EVIDENCE, ROUTE, best_similarity=0.8)
    assert ans.evidence_status == "partial" and any("no inline citations" in n for n in ans.notes)


def test_general_background_answer_is_kept_and_labelled():
    route = Route(workflow="ask", mode="general", confidence=0.75)
    raw = LLMAnswer(answer="General background (not from the papers): deep learning uses multi-layer networks.",
                    claims=[Claim(text="Deep learning uses multi-layer networks", kind="model_interpretation")],
                    evidence_status="insufficient")
    ans = apply(raw, EVIDENCE, route, best_similarity=0.5)
    assert ans.answer.startswith("General background") and "not a finding" in ans.missing_info
    assert any("General background" in n for n in ans.notes)


def test_general_out_of_scope_is_refused():
    route = Route(workflow="ask", mode="general", confidence=0.75)
    ans = apply(LLMAnswer(answer="Argentina won.", in_scope=False), EVIDENCE, route, best_similarity=0.3)
    assert "machine learning" in ans.answer and ans.evidence == [] and ans.evidence_status == "insufficient"
