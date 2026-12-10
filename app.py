"""ResearchIQ Streamlit UI: Library · Ask · Evaluation.

All model and paper text is rendered as plain text (markdown characters escaped,
unsafe_allow_html=False). Errors show a generic message plus a reference ID only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import streamlit as st

from researchiq.config import EVAL_DIR, INDEX_DIR
from researchiq.errors import UserFacingError, safe_error
from researchiq.ingest.pipeline import ingest_upload
from researchiq.library import Library
from researchiq.schemas import Answer
from researchiq.service import answer_question

st.set_page_config(page_title="ResearchIQ", layout="wide")

BADGES = {"paper_finding": "📄 Paper finding", "model_interpretation": "🧠 Interpretation", "ai_suggestion": "💡 AI suggestion"}
STATUS = {"sufficient": "✅ Evidence sufficient", "partial": "⚠️ Evidence partial", "insufficient": "❌ Evidence insufficient"}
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
    route_label = f"Routed to: {r.workflow.title()} · {r.mode.replace('_', ' ')}"
    if r.figure_ref:
        route_label += f" · {r.figure_ref}"
    st.caption(f"{route_label}  (confidence {r.confidence:.2f}, rule: {r.reason}) · LLM calls: {ans.llm_calls}")
    st.markdown(f"**{STATUS[ans.evidence_status]}**")
    show(ans.answer)
    for note in ans.notes:
        st.info(plain(note))
    if ans.missing_info:
        st.warning("Missing: " + plain(ans.missing_info))

    if ans.table:
        st.subheader("Comparison")
        st.dataframe(ans.table, use_container_width=True)
    if ans.conflicts:
        st.subheader("Conflicting evidence")
        for c in ans.conflicts:
            show(f"⚖️ {c.topic}: {c.note}  [{', '.join(c.sources)}]")
    if ans.sub_questions:
        st.subheader("Sub-questions")
        for sq in ans.sub_questions:
            show(f"[{sq.coverage}] {sq.question}  sources: {', '.join(sq.sources) or 'none'}")
    if ans.claims:
        st.subheader("Claims")
        for c in ans.claims:
            show(f"{BADGES[c.kind]}: {c.text}  [{', '.join(c.citations) or 'no citation'}]")

    st.subheader("Sources")
    cited = {cid for c in ans.claims for cid in c.citations}
    figure_ids = {e.id for e in ans.evidence if e.image_path}
    for e in sorted(ans.evidence, key=lambda e: (e.id not in cited and e.id not in figure_ids, e.id)):
        flag = " ⚠️ flagged as possible injection" if e.suspicious else ""
        mark = "✔ cited · " if e.id in cited else ""
        with st.expander(f"{mark}{e.id} · {lib.title(e.paper_id)} · page {e.page}{flag}", expanded=bool(e.image_path)):
            if e.image_path and Path(e.image_path).exists():
                st.image(e.image_path)
            st.text(e.text)


def upload_section(lib: Library) -> None:
    with st.expander("Add papers (PDF)"):
        with st.form("upload", clear_on_submit=True):
            files = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True)
            title = st.text_input("Title (optional, used when uploading a single file)")
            go = st.form_submit_button("Validate and ingest")
        if not go or not files:
            return
        for f in files:
            try:
                with st.spinner(f"Processing {f.name}…"):
                    status = ingest_upload(f.getvalue(), f.name, title if len(files) == 1 else "", lib)
            except Exception as exc:
                st.error(safe_error(exc, "upload").display())
                continue
            if status.ok:
                st.success(plain(f"{status.paper_id}: {status.filename} ingested "
                                 f"({status.chunks} chunks, {status.figures} figures/tables)"))
            else:
                st.error(plain(status.message))


def tab_library(lib: Library) -> None:
    upload_section(lib)
    st.subheader("Paper catalogue")
    if not lib.papers:
        st.info("No papers ingested yet. Upload PDFs above, or put them in data/pdfs/, fill "
                "data/catalogue.csv and run `uv run python -m researchiq.ingest.pipeline`.")
        return
    report_path = INDEX_DIR / "ingest_report.json"
    report = {r["paper_id"]: r for r in json.loads(report_path.read_text())} if report_path.exists() else {}
    rows = []
    for p in lib.papers:
        r = report.get(p.paper_id, {})
        rows.append({
            "id": p.paper_id, "title": p.title, "year": p.year, "source": p.source_site,
            "status": "ok" if r.get("ok") else (r.get("message") or "not ingested"),
            "pages": r.get("pages"), "chunks": r.get("chunks"), "figures": r.get("figures"),
            "suspicious chunks": r.get("suspicious_chunks"),
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.caption(f"{len(lib.index.chunks)} chunks · {len(lib.figures.cards)} figures/tables (CLIP-embedded)")


def tab_ask(lib: Library) -> None:
    examples = [
        "What problem does each paper address, and how do the approaches differ?",
        "Explain Figure 1 of <paper>: what are the main components?",
        "What does Table 2 of <paper> indicate? Relate it to the authors' conclusions.",
        "Compare the architectures of <paper A> and <paper B>.",
        "Does the collection have enough evidence about <topic>? What is missing?",
    ]
    with st.expander("Example questions"):
        for e in examples:
            st.text(e)
    with st.form("ask"):
        question = st.text_area("Your question", max_chars=1000, height=90)
        submitted = st.form_submit_button("Ask")
    if not submitted:
        return
    try:
        with st.spinner("Retrieving evidence and asking the model…"):
            ans = answer_question(question, lib)
    except UserFacingError as exc:
        st.error(exc.display())
        return
    except Exception as exc:  # never show internals
        st.error(safe_error(exc, "ui").display())
        return
    render_answer(ans, lib)


def tab_eval() -> None:
    results = EVAL_DIR / "results"
    summary = results / "summary.json"
    if not summary.exists():
        st.info("No evaluation results yet. Run `uv run python eval/run_eval.py`.")
        return
    data = json.loads(summary.read_text())
    st.subheader("Metrics")
    st.json(data.get("metrics", {}))
    per_q = results / "per_question.json"
    if per_q.exists():
        st.subheader("Per-question results")
        st.dataframe(json.loads(per_q.read_text()), use_container_width=True, hide_index=True)
    failures = results / "failure_cases.md"
    if failures.exists():
        st.subheader("Failure cases")
        st.text(failures.read_text())


def main() -> None:
    st.title("ResearchIQ")
    st.caption("Multimodal research assistant: cited answers, figure/table interpretation, paper comparison.")
    lib = get_library()
    ask, library, evaluation = st.tabs(["Ask", "Library", "Evaluation"])
    with ask:
        tab_ask(lib)
    with library:
        tab_library(lib)
    with evaluation:
        tab_eval()


main()
