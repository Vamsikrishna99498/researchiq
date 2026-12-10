"""The one entry point for answering a question; used by both the UI and the eval harness.

trust gate → router (one guarded LLM call, or rules) → workflow → output gate,
all under one per-question LLM call budget.
"""

from __future__ import annotations

import time

from researchiq.errors import UserFacingError, get_logger, safe_error
from researchiq.library import Library
from researchiq.query.llm import call_budget
from researchiq.query.llm_router import RouterResult, route_question
from researchiq.query.trust_gate import check_question
from researchiq.schemas import Answer
from researchiq.workflows import ask, compare, synthesize, visual

WORKFLOWS = {"ask": ask.run, "compare": compare.run, "visual": visual.run, "synthesize": synthesize.run}


def plan(question: str, lib: Library) -> tuple[str, RouterResult]:
    """Trust gate + router. Raises RejectedQuestion for refused input.

    Call inside `call_budget()` when the LLM router is on, so its call is counted.
    """
    clean = check_question(question)
    return clean, route_question(clean, lib.papers, lib.find_figure)


def answer_question(question: str, lib: Library) -> Answer:
    """Answer a question end to end. Raises UserFacingError (safe to display) on any failure."""
    clean = check_question(question)  # reject before spending anything
    if lib.is_empty:
        raise UserFacingError("No papers have been ingested yet. Run the ingestion pipeline first.")
    started = time.monotonic()
    workflow = "router"
    try:
        with call_budget() as budget:
            routed = route_question(clean, lib.papers, lib.find_figure)
            workflow = routed.route.workflow
            answer = WORKFLOWS[workflow](clean, routed.route, lib)
        answer.llm_calls = budget.used
        if routed.note:
            answer.notes.insert(0, routed.note)
    except UserFacingError as exc:
        raise safe_error(exc, f"workflow {workflow}") from exc
    except Exception as exc:
        raise safe_error(exc, f"workflow {workflow}") from exc
    get_logger().info("answered workflow=%s mode=%s router_llm=%s calls=%d secs=%.1f", workflow, answer.route.mode,
                      routed.used_llm, answer.llm_calls, time.monotonic() - started)
    return answer
