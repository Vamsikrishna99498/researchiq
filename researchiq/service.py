"""The one entry point for answering a question; used by both the UI and the eval harness.

trust gate → router → workflow (under a per-question LLM call budget) → output gate.
"""

from __future__ import annotations

import time

from researchiq.errors import UserFacingError, get_logger, safe_error
from researchiq.library import Library
from researchiq.query.llm import call_budget
from researchiq.query.router import route as route_question
from researchiq.query.trust_gate import check_question
from researchiq.schemas import Answer, Route
from researchiq.workflows import ask, compare, synthesize, visual

WORKFLOWS = {"ask": ask.run, "compare": compare.run, "visual": visual.run, "synthesize": synthesize.run}


def plan(question: str, lib: Library) -> tuple[str, Route]:
    """Trust gate + router only (no LLM). Raises RejectedQuestion for refused input."""
    clean = check_question(question)
    return clean, route_question(clean, lib.papers, lib.find_figure)


def answer_question(question: str, lib: Library) -> Answer:
    """Answer a question end to end. Raises UserFacingError (safe to display) on any failure."""
    clean, route = plan(question, lib)
    if lib.is_empty:
        raise UserFacingError("No papers have been ingested yet. Run the ingestion pipeline first.")
    started = time.monotonic()
    try:
        with call_budget() as budget:
            answer = WORKFLOWS[route.workflow](clean, route, lib)
        answer.llm_calls = budget.used
    except UserFacingError as exc:
        raise safe_error(exc, f"workflow {route.workflow}") from exc
    except Exception as exc:
        raise safe_error(exc, f"workflow {route.workflow}") from exc
    get_logger().info("answered workflow=%s mode=%s calls=%d secs=%.1f", route.workflow, route.mode,
                      answer.llm_calls, time.monotonic() - started)
    return answer
