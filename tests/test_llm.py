"""LLM wrapper: JSON parsing, repair retry, transport retries and the call budget (fake backend)."""

import pytest

from researchiq.errors import BudgetExceededError, LLMUnavailableError
from researchiq.query import llm
from researchiq.query.prompt_builder import build_prompt
from researchiq.schemas import LLMAnswer

PROMPT = build_prompt("t", "q", [], "json")


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm, "BACKOFF_S", 0)
    yield
    llm.set_backend(None)


def test_parses_fenced_json():
    llm.set_backend(lambda m, model, n: '```json\n{"answer": "ok", "evidence_status": "sufficient"}\n```')
    assert llm.complete_json(PROMPT, LLMAnswer).answer == "ok"


def test_repair_retry_on_invalid_json():
    replies = iter(["not json", '{"answer": "fixed"}'])
    llm.set_backend(lambda m, model, n: next(replies))
    with llm.call_budget() as budget:
        assert llm.complete_json(PROMPT, LLMAnswer).answer == "fixed"
    assert budget.used == 2


def test_transport_errors_retry_then_fail_safely():
    calls = []

    def broken(m, model, n):
        calls.append(1)
        raise ConnectionError("boom")

    llm.set_backend(broken)
    with pytest.raises(LLMUnavailableError):
        llm.complete_json(PROMPT, LLMAnswer)
    assert len(calls) == llm.RETRIES + 1


def test_budget_stops_extra_calls():
    llm.set_backend(lambda m, model, n: '{"answer": "x"}')
    with llm.call_budget(limit=2):
        llm.complete_json(PROMPT, LLMAnswer)
        llm.complete_json(PROMPT, LLMAnswer)
        with pytest.raises(BudgetExceededError):
            llm.complete_json(PROMPT, LLMAnswer)
