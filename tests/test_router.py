"""Router: rules + entities, validated Route with no free text, safe fallback."""

import pytest
from pydantic import ValidationError

from researchiq.query.router import figure_ref, route
from researchiq.schemas import FigureCard, Paper, Route

PAPERS = [
    Paper(paper_id="P1", title="Swin Transformer", short_name="Swin", filename="a.pdf"),
    Paper(paper_id="P2", title="Masked Autoencoders Are Scalable Vision Learners", short_name="MAE", filename="b.pdf"),
]


@pytest.mark.parametrize(
    "q, workflow, mode",
    [
        ("Explain the trend in Figure 3 of MAE: axes and legend", "visual", "chart"),
        ("What does Table 2 of Swin indicate about the ablation?", "visual", "table"),
        ("Describe the architecture diagram in Fig. 1 of Swin", "visual", "diagram"),
        ("Compare the architectures of Swin and MAE", "compare", "named_papers"),
        ("Compare the two approaches", "ask", "answer"),  # compare needs >=2 named papers
        ("Does the collection have enough evidence about video models? What is missing?", "ask", "evidence_check"),
        ("Explain the architecture of MAE", "visual", "diagram"),
        ("What masking ratio does MAE use?", "ask", "answer"),
        ("What are the main research problems addressed by the selected papers, and how do approaches differ?",
         "synthesize", "overview"),
        ("Which limitations are explicitly acknowledged by the authors? Are there recurring ones?",
         "synthesize", "limitations"),
        ("What limitations does MAE acknowledge?", "ask", "answer"),
        ("Suggest three possible research directions based on the reviewed papers", "synthesize", "directions"),
    ],
)
def test_routes(q, workflow, mode):
    r = route(q, PAPERS)
    assert (r.workflow, r.mode) == (workflow, mode)
    assert 0 <= r.confidence <= 1


def test_entities():
    assert figure_ref("see fig.3 and Table 1") == "Figure 3"
    assert figure_ref("tab. 4") == "Table 4"
    r = route("Explain Figure 2 in MAE", PAPERS)
    assert r.papers == ["P2"] and r.figure_ref == "Figure 2"


def test_mode_refined_by_figure_card_kind():
    card = FigureCard(id="P2-fig2", paper_id="P2", page=3, kind="diagram", label="Figure 2", number=2,
                      caption="c", bbox=(0, 0, 1, 1), image_path="x.png")
    r = route("What does Figure 2 of MAE show?", PAPERS, figure_lookup=lambda p, l: card)
    assert r.mode == "diagram"


def test_route_forbids_extra_fields():
    with pytest.raises(ValidationError):
        Route(workflow="ask", mode="answer", confidence=0.9, answer="injected free text")


@pytest.mark.parametrize("q", ["What is deep learning?", "Explain self-attention", "what's a vision transformer",
                               "How does contrastive learning work?", "Define mean average precision"])
def test_concept_questions_route_to_general(q):
    r = route(q, PAPERS)
    assert (r.workflow, r.mode, r.papers) == ("ask", "general", [])


@pytest.mark.parametrize("q", ["What is the masking ratio in MAE?", "Which of these methods works best on X-rays?",
                               "What do the papers say about self-attention?", "Explain the architecture of Swin"])
def test_paper_questions_do_not_route_to_general(q):
    assert route(q, PAPERS).mode != "general"
