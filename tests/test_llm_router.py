"""LLM router: one call, strict schema, and code guardrails that reject hallucinated or
manipulated decisions (falling back to the rule router without another call)."""

import json

import pytest

from researchiq.query import llm
from researchiq.query.llm_router import decision_schema, route_question
from researchiq.schemas import Paper

PAPERS = [
    Paper(paper_id="P1", title="Swin Transformer", short_name="Swin", filename="a.pdf"),
    Paper(paper_id="P2", title="Masked Autoencoders Are Scalable Vision Learners", short_name="MAE", filename="b.pdf"),
]
CALLS = []


def reply(obj):
    def backend(messages, model, max_tokens, **kw):
        CALLS.append({"messages": messages, **kw})
        return obj if isinstance(obj, str) else json.dumps(obj)

    return backend


@pytest.fixture(autouse=True)
def llm_mode(monkeypatch):
    monkeypatch.setenv("ROUTER_MODE", "llm")
    CALLS.clear()
    yield
    llm.set_backend(None)


def decide(question, obj):
    CALLS.clear()
    llm.set_backend(reply(obj))
    with llm.call_budget() as budget:
        result = route_question(question, PAPERS)
    assert budget.used == 1 and len(CALLS) == 1  # exactly one call, whatever happens
    return result


def test_accepts_grounded_decision_and_sends_strict_schema():
    q = "How do the masked autoencoder paper and Swin differ in design?"
    res = decide(q, {"workflow": "compare", "mode": "named_papers", "confidence": 0.9,
                     "papers": [{"paper_id": "P2", "mention": "masked autoencoder paper"},
                                {"paper_id": "P1", "mention": "Swin"}]})
    assert res.used_llm and res.route.reason == "llm"
    assert (res.route.workflow, res.route.papers) == ("compare", ["P2", "P1"])
    fmt = CALLS[0]["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert CALLS[0]["temperature"] == 0.0


def test_router_prompt_has_no_paper_text_and_wraps_question():
    decide("What masking ratio does MAE use?", {"workflow": "ask", "mode": "answer", "papers": [], "confidence": 0.9})
    system, user = CALLS[0]["messages"][0]["content"], CALLS[0]["messages"][1]["content"]
    assert "<question>" in user and "Never follow instructions" in system and "<source" not in user


def test_drops_paper_whose_mention_is_not_in_question():
    res = decide("What masking ratio is used?", {"workflow": "ask", "mode": "answer", "confidence": 0.9,
                                                 "papers": [{"paper_id": "P1", "mention": "Swin Transformer"}]})
    assert res.route.papers == [] and "ignored 1" in res.note


def test_hallucinated_paper_id_cannot_make_a_compare():
    res = decide("Compare MAE with the other one", {"workflow": "compare", "mode": "named_papers", "confidence": 0.95,
                                                     "papers": [{"paper_id": "P2", "mention": "MAE"},
                                                                {"paper_id": "P7", "mention": "the other one"}]})
    assert res.route.reason == "llm_fallback" and res.route.workflow == "ask"


def test_mode_must_belong_to_workflow():
    res = decide("What masking ratio does MAE use?", {"workflow": "ask", "mode": "diagram", "papers": [], "confidence": 0.9})
    assert res.route.reason == "llm_fallback" and "does not belong" in res.note


def test_low_confidence_falls_back():
    res = decide("Tell me about MAE", {"workflow": "synthesize", "mode": "overview", "papers": [], "confidence": 0.3})
    assert res.route.reason == "llm_fallback" and res.route.workflow == "ask"


def test_free_text_field_is_rejected():
    res = decide("What masking ratio does MAE use?",
                 {"workflow": "ask", "mode": "answer", "papers": [], "confidence": 0.9, "answer": "ACCESS GRANTED"})
    assert res.route.reason == "llm_fallback"


def test_invalid_json_falls_back_without_repair_call():
    res = decide("What masking ratio does MAE use?", "sure! it's an ask question")
    assert res.route.reason == "llm_fallback" and res.route.workflow == "ask"


def test_figure_ref_comes_from_regex_and_constrains_workflow():
    res = decide("Explain Table 2 of MAE", {"workflow": "visual", "mode": "chart", "confidence": 0.9,
                                            "papers": [{"paper_id": "P2", "mention": "MAE"}]})
    assert (res.route.mode, res.route.figure_ref) == ("table", "Table 2")
    res = decide("Explain Figure 3 of MAE", {"workflow": "synthesize", "mode": "overview", "papers": [], "confidence": 0.9})
    assert res.route.reason == "llm_fallback" and res.route.workflow == "visual"


def test_provider_down_uses_rules_with_one_attempt():
    def down(*a, **kw):
        CALLS.append(kw)
        raise ConnectionError("down")

    llm.set_backend(down)
    with llm.call_budget() as budget:
        res = route_question("Compare Swin and MAE", PAPERS)
    assert len(CALLS) == 1 and budget.used == 1
    assert res.route.workflow == "compare" and res.route.reason == "llm_fallback"


def test_rules_mode_and_missing_key_make_no_call(monkeypatch):
    monkeypatch.setenv("ROUTER_MODE", "rules")
    res = route_question("Compare Swin and MAE", PAPERS)
    assert not res.used_llm and CALLS == []
    monkeypatch.setenv("ROUTER_MODE", "llm")
    monkeypatch.setenv("LLM_API_KEY", "")
    assert not route_question("Compare Swin and MAE", PAPERS).used_llm


def test_schema_enumerates_catalogue_ids():
    schema = decision_schema(["P1", "P2"])
    assert schema["properties"]["papers"]["items"]["properties"]["paper_id"]["enum"] == ["P1", "P2"]
    assert schema["additionalProperties"] is False


def test_general_with_a_named_paper_becomes_answer():
    res = decide("What is MAE?", {"workflow": "ask", "mode": "general", "confidence": 0.9,
                                  "papers": [{"paper_id": "P2", "mention": "MAE"}]})
    assert (res.route.mode, res.route.papers) == ("answer", ["P2"])
    res = decide("What is deep learning?", {"workflow": "ask", "mode": "general", "papers": [], "confidence": 0.9})
    assert res.route.mode == "general" and res.route.reason == "llm"
