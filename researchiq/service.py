"""The one entry point for answering a question; used by both the UI and the eval harness.

Runs the LangGraph query graph (researchiq/graph.py):
trust gate → router → workflow → output gate, under one per-question LLM call budget.
"""

from __future__ import annotations

import time

from researchiq.errors import UserFacingError, get_logger, safe_error
from researchiq.graph import graph_for
from researchiq.library import Library
from researchiq.query.llm import call_budget
from researchiq.query.llm_router import RouterResult, route_question
from researchiq.query.trust_gate import check_question
from researchiq.schemas import Answer


def plan(question: str, lib: Library) -> tuple[str, RouterResult]:
    """Trust gate + router only (used by the eval for router accuracy). Raises RejectedQuestion.

    Call inside `call_budget()` when the LLM router is on, so its call is counted.
    """
    clean = check_question(question)
    return clean, route_question(clean, lib.papers, lib.find_figure)


def answer_question(question: str, lib: Library) -> Answer:
    """Answer a question end to end. Raises UserFacingError (safe to display) on any failure."""
    if lib.is_empty:
        check_question(question)  # still report refused input first
        raise UserFacingError("No papers have been ingested yet. Run the ingestion pipeline first.")
    started = time.monotonic()
    try:
        with call_budget() as budget:
            state = graph_for(lib).invoke({"question": question})
    except UserFacingError as exc:
        raise safe_error(exc, "query graph") from exc
    except Exception as exc:
        raise safe_error(exc, "query graph") from exc
    if state.get("rejected"):
        raise state["rejected"]
    answer: Answer = state["answer"]
    answer.llm_calls = budget.used
    get_logger().info("answered workflow=%s mode=%s router_llm=%s calls=%d secs=%.1f", answer.route.workflow,
                      answer.route.mode, state.get("router_used_llm"), answer.llm_calls, time.monotonic() - started)
    return answer
