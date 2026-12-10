"""The single gateway to the hosted LLM (Groq via LangChain ChatGroq).

Every call: timeout, 2 retries with backoff on transport errors, JSON-object output parsed
into a Pydantic model, one repair retry on invalid JSON, and a per-question call budget.
Model output is only ever parsed as JSON; it is never executed.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import json
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from researchiq.config import MAX_LLM_CALLS_PER_QUESTION, llm_settings
from researchiq.errors import BudgetExceededError, LLMUnavailableError, UserFacingError, get_logger
from researchiq.query.prompt_builder import Prompt

T = TypeVar("T", bound=BaseModel)

# A backend takes OpenAI-style messages, model, max_tokens and options
# (response_format, temperature, timeout) and returns the raw text of the reply.
Backend = Callable[..., str]

RETRIES = 2
BACKOFF_S = 1.5
MAX_IMAGE_BYTES = 3_500_000  # Groq rejects base64 images above ~4 MB


class CallBudget:
    """Counts LLM calls for one user question and stops at the limit."""

    def __init__(self, limit: int = MAX_LLM_CALLS_PER_QUESTION):
        self.limit = limit
        self.used = 0

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def spend(self) -> None:
        if self.used >= self.limit:
            raise BudgetExceededError()
        self.used += 1


_budget: contextvars.ContextVar[CallBudget | None] = contextvars.ContextVar("llm_budget", default=None)
_backend: Backend | None = None


@contextlib.contextmanager
def call_budget(limit: int = MAX_LLM_CALLS_PER_QUESTION) -> Iterator[CallBudget]:
    """Scope a per-question call budget: `with call_budget() as b: ...`."""
    budget = CallBudget(limit)
    token = _budget.set(budget)
    try:
        yield budget
    finally:
        _budget.reset(token)


def current_budget() -> CallBudget | None:
    return _budget.get()


def set_backend(backend: Backend | None) -> None:
    """Swap the provider backend (tests use a fake; None restores Groq)."""
    global _backend
    _backend = backend


def json_schema_format(name: str, schema: dict) -> dict:
    """OpenAI/Groq `response_format` for strict JSON-schema (constrained) output."""
    return {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}}


def _to_langchain(messages: list[dict]) -> list:
    """OpenAI-style dicts -> LangChain messages (multimodal content parts are passed through)."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    kinds = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}
    return [kinds[m["role"]](content=m["content"]) for m in messages]


def _groq_backend(
    messages: list[dict],
    model: str,
    max_tokens: int,
    response_format: dict | None = None,
    temperature: float = 0.1,
    timeout: float | None = None,
) -> str:
    """Groq through LangChain's ChatGroq. Retries, budget and parsing stay in this module."""
    import groq
    from langchain_groq import ChatGroq  # imported lazily so tests never need a key

    settings = llm_settings()
    if not settings.api_key:
        raise LLMUnavailableError()
    chat = ChatGroq(
        model=model,
        api_key=settings.api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout or settings.timeout_s,
        max_retries=0,
    )
    lc_messages = _to_langchain(messages)
    fmt = response_format or {"type": "json_object"}
    try:
        reply = chat.bind(response_format=fmt).invoke(lc_messages)
    except groq.BadRequestError as exc:
        if fmt.get("type") != "json_schema":
            raise
        # Model without strict json_schema support: same request in JSON-object mode
        # (Pydantic validation in code still enforces the schema).
        get_logger().warning("json_schema not supported by %s, using json_object: %s", model, exc)
        reply = chat.bind(response_format={"type": "json_object"}).invoke(lc_messages)
    content = reply.content
    return content if isinstance(content, str) else "".join(
        part.get("text", "") if isinstance(part, dict) else str(part) for part in content
    )


def _image_part(path: str) -> dict:
    data = Path(path).read_bytes()
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("image too large for the vision model")
    b64 = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


def _messages(prompt: Prompt) -> list[dict]:
    if prompt.images:
        content: list[dict] | str = [{"type": "text", "text": prompt.user}] + [_image_part(p) for p in prompt.images]
    else:
        content = prompt.user
    return [{"role": "system", "content": prompt.system}, {"role": "user", "content": content}]


def _parse_json(raw: str, schema: type[T]) -> T:
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in model reply")
    return schema.model_validate(json.loads(text[start : end + 1]))


MAX_RATE_LIMIT_WAIT_S = 30.0
_TRY_AGAIN_RE = re.compile(r"try again in ([0-9.]+)\s*(ms|s)", re.IGNORECASE)


def _rate_limit_wait(exc: Exception) -> float:
    """Seconds to wait after a 429: the provider's retry-after / 'try again in Xs', capped."""
    wait = None
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        wait = float(headers.get("retry-after")) if headers.get("retry-after") else None
    except (TypeError, ValueError):
        wait = None
    if wait is None:
        m = _TRY_AGAIN_RE.search(str(exc))
        if m:
            wait = float(m.group(1)) / (1000 if m.group(2).lower() == "ms" else 1)
    return min((wait if wait is not None else 5.0) + 0.5, MAX_RATE_LIMIT_WAIT_S)


def _send(messages: list[dict], model: str, max_tokens: int, retries: int = RETRIES, **opts) -> str:
    """One logical call: spends budget once, retries transport errors with backoff."""
    budget = current_budget()
    if budget is not None:
        budget.spend()
    backend = _backend or _groq_backend
    log = get_logger()
    for attempt in range(retries + 1):
        try:
            started = time.monotonic()
            raw = backend(messages, model, max_tokens, **opts)
            log.info("llm call model=%s attempt=%d secs=%.1f", model, attempt, time.monotonic() - started)
            return raw
        except UserFacingError:
            raise
        except Exception as exc:  # provider/network errors: log details, retry, then fail safely
            log.warning("llm call failed attempt=%d: %s", attempt, exc)
            status = getattr(exc, "status_code", None)
            if attempt == retries or (status is not None and 400 <= status < 500 and status not in (408, 429)):
                raise LLMUnavailableError() from exc
            time.sleep(_rate_limit_wait(exc) if status == 429 else BACKOFF_S * (2**attempt))
    raise LLMUnavailableError()


def complete_json(
    prompt: Prompt,
    schema: type[T],
    *,
    vision: bool = False,
    max_tokens: int = 1200,
    model: str | None = None,
    response_format: dict | None = None,
    temperature: float = 0.1,
    timeout: float | None = None,
    retries: int = RETRIES,
    repair: bool = True,
) -> T:
    """Run a prompt and return the reply validated as `schema`.

    Invalid JSON gets one repair retry (which also counts against the budget) unless
    `repair=False`, in which case the validation error is raised as a ValueError.
    """
    settings = llm_settings()
    model = model or (settings.vision_model if vision else settings.model)
    messages = _messages(prompt)
    opts = {"temperature": temperature}
    if response_format is not None:
        opts["response_format"] = response_format
    if timeout is not None:
        opts["timeout"] = timeout
    raw = _send(messages, model, max_tokens, retries=retries, **opts)
    try:
        return _parse_json(raw, schema)
    except (ValueError, ValidationError) as first_error:
        if not repair:
            raise ValueError(f"invalid structured output: {str(first_error)[:300]}") from first_error
        get_logger().warning("invalid JSON from model, repairing: %s", first_error)
        repair_msgs = messages + [
            {"role": "assistant", "content": raw[:4000]},
            {
                "role": "user",
                "content": "Your reply was not valid JSON for the required format. "
                f"Problem: {str(first_error)[:300]}. Reply again with ONLY the corrected JSON object.",
            },
        ]
        raw2 = _send(repair_msgs, model, max_tokens, retries=retries, **opts)
        try:
            return _parse_json(raw2, schema)
        except (ValueError, ValidationError) as exc:
            raise UserFacingError("The model returned an unusable answer. Please rephrase and try again.") from exc
