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
    llm.set_backend(lambda m, model, n, **kw: '```json\n{"answer": "ok", "evidence_status": "sufficient"}\n```')
    assert llm.complete_json(PROMPT, LLMAnswer).answer == "ok"


def test_repair_retry_on_invalid_json():
    replies = iter(["not json", '{"answer": "fixed"}'])
    llm.set_backend(lambda m, model, n, **kw: next(replies))
    with llm.call_budget() as budget:
        assert llm.complete_json(PROMPT, LLMAnswer).answer == "fixed"
    assert budget.used == 2


def test_transport_errors_retry_then_fail_safely():
    calls = []

    def broken(m, model, n, **kw):
        calls.append(1)
        raise ConnectionError("boom")

    llm.set_backend(broken)
    with pytest.raises(LLMUnavailableError):
        llm.complete_json(PROMPT, LLMAnswer)
    assert len(calls) == llm.RETRIES + 1


def test_budget_stops_extra_calls():
    llm.set_backend(lambda m, model, n, **kw: '{"answer": "x"}')
    with llm.call_budget(limit=2):
        llm.complete_json(PROMPT, LLMAnswer)
        llm.complete_json(PROMPT, LLMAnswer)
        with pytest.raises(BudgetExceededError):
            llm.complete_json(PROMPT, LLMAnswer)


def test_no_repair_and_no_retries_make_exactly_one_call():
    calls = []

    def bad(m, model, n, **kw):
        calls.append(kw)
        return "not json"

    llm.set_backend(bad)
    with llm.call_budget() as budget, pytest.raises(ValueError):
        llm.complete_json(PROMPT, LLMAnswer, repair=False, retries=0, temperature=0.0,
                          response_format=llm.json_schema_format("x", {"type": "object"}))
    assert budget.used == 1 and len(calls) == 1
    assert calls[0]["response_format"]["json_schema"]["strict"] is True and calls[0]["temperature"] == 0.0


def test_groq_backend_goes_through_langchain_chatgroq(monkeypatch):
    import langchain_groq
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    seen = {}

    class FakeChat:
        def __init__(self, **kwargs):
            seen["init"] = kwargs

        def bind(self, **kwargs):
            seen["bind"] = kwargs
            return self

        def invoke(self, messages):
            seen["messages"] = messages
            return AIMessage(content='{"answer": "via langchain"}')

    monkeypatch.setattr(langchain_groq, "ChatGroq", FakeChat)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    llm.set_backend(None)
    prompt = build_prompt("t", "q", [], "json")
    assert llm.complete_json(prompt, LLMAnswer, temperature=0.0).answer == "via langchain"
    assert isinstance(seen["messages"][0], SystemMessage) and isinstance(seen["messages"][1], HumanMessage)
    assert seen["init"]["max_retries"] == 0 and seen["init"]["temperature"] == 0.0
    assert seen["bind"]["response_format"] == {"type": "json_object"}


def test_permanent_client_errors_are_not_retried():
    calls = []

    class NotFound(Exception):
        status_code = 404

    def missing_model(m, model, n, **kw):
        calls.append(1)
        raise NotFound("model_not_found")

    llm.set_backend(missing_model)
    with pytest.raises(LLMUnavailableError):
        llm.complete_json(PROMPT, LLMAnswer)
    assert len(calls) == 1


def test_rate_limit_waits_for_provider_hint(monkeypatch):
    waits, calls = [], []

    class RateLimited(Exception):
        status_code = 429

    def limited_once(m, model, n, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise RateLimited("Rate limit reached ... Please try again in 7.5s. Need more tokens?")
        return '{"answer": "ok"}'

    monkeypatch.setattr(llm.time, "sleep", waits.append)
    llm.set_backend(limited_once)
    assert llm.complete_json(PROMPT, LLMAnswer).answer == "ok"
    assert waits == [8.0] and len(calls) == 2
