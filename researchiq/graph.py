"""LangGraph orchestration of one question.

    START → trust_gate ─(rejected)→ END
                └→ router ─(route.workflow)→ ask | compare | visual | synthesize
                                    visual ─(figure not found)→ ask
                   ask | compare | visual | synthesize → output_gate → END

Nodes are thin: the security-critical logic stays in plain modules (trust_gate, llm_router,
prompt_builder, llm, output_gate) so it is testable on its own. The per-question LLM call budget
is opened by the caller (`service.answer_question`) around `graph.invoke`.

Print the diagram:  uv run python -m researchiq.graph
"""

from __future__ import annotations

from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from researchiq import output_gate
from researchiq.library import Library
from researchiq.query.llm import current_budget
from researchiq.query import smalltalk
from researchiq.query.llm_router import route_question
from researchiq.query.trust_gate import RejectedQuestion, check_question
from researchiq.schemas import Answer, Route
from researchiq.workflows import ask, compare, synthesize, visual
from researchiq.workflows.common import Draft


class QueryState(TypedDict, total=False):
    question: str
    clean_question: str
    rejected: RejectedQuestion
    route: Route
    router_used_llm: bool
    notes: list[str]  # notes added by graph nodes (router fallback, figure not found)
    draft: Draft | None
    answer: Answer


def build_graph(lib: Library):
    """Compile the query graph for a loaded library."""

    def trust_gate_node(state: QueryState) -> QueryState:
        try:
            return {"clean_question": check_question(state["question"]), "notes": []}
        except RejectedQuestion as exc:
            return {"rejected": exc}

    def smalltalk_node(state: QueryState) -> QueryState:
        """Greetings / thanks / help: a fixed reply, no retrieval and no LLM call."""
        route = Route(workflow="ask", mode="answer", confidence=1.0, reason="smalltalk")
        text = smalltalk.reply(state["clean_question"], lib.papers)
        return {"route": route, "answer": Answer(answer=text, evidence_status="sufficient", route=route,
                                                 initial_route=route)}

    def router_node(state: QueryState) -> QueryState:
        result = route_question(state["clean_question"], lib.papers, lib.find_figure)
        notes = list(state.get("notes", [])) + ([result.note] if result.note else [])
        return {"route": result.route, "router_used_llm": result.used_llm, "notes": notes}

    def ask_node(state: QueryState) -> QueryState:
        route = state["route"]
        if route.workflow != "ask":  # arrived here from the visual fallback edge
            route = Route(workflow="ask", mode="answer", papers=route.papers, confidence=route.confidence,
                          reason="fallback")
        return {"draft": ask.run(state["clean_question"], route, lib)}

    def compare_node(state: QueryState) -> QueryState:
        return {"draft": compare.run(state["clean_question"], state["route"], lib)}

    def synthesize_node(state: QueryState) -> QueryState:
        return {"draft": synthesize.run(state["clean_question"], state["route"], lib)}

    def visual_node(state: QueryState) -> QueryState:
        draft = visual.run(state["clean_question"], state["route"], lib)
        if draft is None:
            return {"draft": None, "notes": state.get("notes", []) + [visual.not_found_note(state["route"], lib)]}
        return {"draft": draft}

    def output_gate_node(state: QueryState) -> QueryState:
        d: Draft = state["draft"]
        budget = current_budget()
        answer = output_gate.apply(d.raw, d.evidence, d.route, best_similarity=d.best_similarity,
                                   notes=state.get("notes", []) + d.notes, llm_calls=budget.used if budget else 0)
        answer.initial_route = state.get("route")
        return {"answer": answer}

    graph = StateGraph(QueryState)
    graph.add_node("trust_gate", trust_gate_node)
    graph.add_node("smalltalk", smalltalk_node)
    graph.add_node("router", router_node)
    graph.add_node("ask", ask_node)
    graph.add_node("compare", compare_node)
    graph.add_node("visual", visual_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("output_gate", output_gate_node)

    graph.add_edge(START, "trust_gate")
    def after_trust_gate(s: QueryState) -> str:
        if s.get("rejected"):
            return "rejected"
        return "smalltalk" if smalltalk.is_smalltalk(s["clean_question"]) else "ok"

    graph.add_conditional_edges("trust_gate", after_trust_gate,
                                {"rejected": END, "smalltalk": "smalltalk", "ok": "router"})
    graph.add_edge("smalltalk", END)
    graph.add_conditional_edges("router", lambda s: s["route"].workflow,
                                {"ask": "ask", "compare": "compare", "visual": "visual", "synthesize": "synthesize"})
    graph.add_conditional_edges("visual", lambda s: "found" if s.get("draft") is not None else "not_found",
                                {"found": "output_gate", "not_found": "ask"})
    for node in ("ask", "compare", "synthesize"):
        graph.add_edge(node, "output_gate")
    graph.add_edge("output_gate", END)
    return graph.compile()


@lru_cache(maxsize=4)
def graph_for(lib: Library):
    """Compiled graph per loaded library (compiled once, reused for every question)."""
    return build_graph(lib)


if __name__ == "__main__":
    print(build_graph(Library.load()).get_graph().draw_mermaid())
