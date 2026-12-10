"""ResearchIQ Streamlit UI: a single chat page.

Each question is answered independently by `service.answer_question` (the LangGraph pipeline);
earlier turns are shown for reference only and are never sent to the model.
All model and paper text is rendered as plain text (markdown characters escaped,
unsafe_allow_html=False). Errors show a generic message plus a reference ID only.
"""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

from researchiq.config import INDEX_DIR
from researchiq.errors import UserFacingError, safe_error
from researchiq.library import Library
from researchiq.schemas import Answer
from researchiq.service import answer_question

st.set_page_config(page_title="ResearchIQ", page_icon="📚", layout="centered")

BADGES = {"paper_finding": "📄 Paper finding", "model_interpretation": "🧠 Interpretation", "ai_suggestion": "💡 AI suggestion"}
STATUS = {"sufficient": "✅ Evidence sufficient", "partial": "⚠️ Evidence partial", "insufficient": "❌ Evidence insufficient"}
EXAMPLES = [
    "Explain the MambaVision architecture shown in Figure 2.",
    "What does EoMT Table 1 show about speed and accuracy?",
    "Compare the architectures of MambaVision and EoMT.",
    "How many GPU-hours did it take to train MambaVision?",
]
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$])")


def plain(text: str) -> str:
    """Escape markdown so untrusted text renders literally."""
    return _MD_SPECIAL.sub(r"\\\1", text or "")


def show(text: str) -> None:
    st.markdown(plain(text), unsafe_allow_html=False)


@st.cache_resource(show_spinner="Loading paper index and embedding models…")
def get_library() -> Library:
    return Library.load(INDEX_DIR)


def render_answer(ans: Answer, lib: Library) -> None:
    r = ans.route
    route_label = f"{r.workflow.title()} · {r.mode.replace('_', ' ')}" + (f" · {r.figure_ref}" if r.figure_ref else "")
    st.caption(f"{STATUS[ans.evidence_status]} · {route_label} · LLM calls: {ans.llm_calls}")
    show(ans.answer)
    if ans.missing_info:
        st.warning("Missing: " + plain(ans.missing_info))
    for note in ans.notes:
        st.caption("ℹ️ " + plain(note))
    if ans.table:
        st.dataframe(ans.table, use_container_width=True, hide_index=True)
    if ans.conflicts:
        st.markdown("**Conflicting evidence**")
        for c in ans.conflicts:
            show(f"⚖️ {c.topic}: {c.note}  [{', '.join(c.sources)}]")
    if ans.claims:
        with st.expander("Claims"):
            for c in ans.claims:
                show(f"{BADGES[c.kind]}: {c.text}  [{', '.join(c.citations) or 'no citation'}]")
    if ans.evidence:
        cited = {cid for c in ans.claims for cid in c.citations}
        figure_ids = {e.id for e in ans.evidence if e.image_path}
        st.markdown("**Sources**")
        for e in sorted(ans.evidence, key=lambda e: (e.id not in cited and e.id not in figure_ids, e.id)):
            flag = " ⚠️ flagged as possible injection" if e.suspicious else ""
            mark = "✔ " if e.id in cited else ""
            with st.expander(f"{mark}{e.id} · {lib.title(e.paper_id)} · p.{e.page}{flag}"):
                if e.image_path and Path(e.image_path).exists():
                    st.image(e.image_path)
                st.text(e.text)


def respond(question: str, lib: Library) -> Answer | str:
    """Answer a question; return the Answer or a safe error message."""
    try:
        return answer_question(question, lib)
    except UserFacingError as exc:
        return exc.display()
    except Exception as exc:  # never show internals
        return safe_error(exc, "ui").display()


def render_turn(turn: dict, lib: Library) -> None:
    with st.chat_message("user"):
        show(turn["question"])
    with st.chat_message("assistant"):
        result = turn["result"]
        if isinstance(result, Answer):
            render_answer(result, lib)
        else:
            st.error(plain(result))


def main() -> None:
    st.title("📚 ResearchIQ")
    st.caption("Ask about the paper collection: cited answers, figure/table explanations and paper comparisons.")
    lib = get_library()
    if lib.is_empty:
        st.info("No papers are ingested yet. Run `uv run python -m researchiq.ingest.pipeline` first.")
        return

    turns: list[dict] = st.session_state.setdefault("turns", [])
    if not turns:
        st.markdown("**Try asking:**")
        for ex in EXAMPLES:
            if st.button(ex, use_container_width=True):
                st.session_state["pending"] = ex
                st.rerun()
    for turn in turns:
        render_turn(turn, lib)

    question = st.chat_input("Ask a question about the papers…", max_chars=1000) or st.session_state.pop("pending", None)
    if question:
        with st.chat_message("user"):
            show(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence and asking the model…"):
                result = respond(question, lib)
            if isinstance(result, Answer):
                render_answer(result, lib)
            else:
                st.error(plain(result))
        turns.append({"question": question, "result": result})
        st.rerun()


main()
