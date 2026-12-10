"""All Pydantic models shared across ingestion, stores, workflows and the UI.

Ask the team before changing these: every module depends on them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

FigureKind = Literal["chart", "diagram", "table", "other"]
ClaimKind = Literal["paper_finding", "model_interpretation", "ai_suggestion"]
EvidenceStatus = Literal["sufficient", "partial", "insufficient"]
Workflow = Literal["ask", "compare", "visual", "synthesize"]


class Paper(BaseModel):
    """One row of data/catalogue.csv (plus a few derived fields)."""

    paper_id: str  # "P1"
    title: str
    short_name: str = ""
    authors: str = ""
    year: str = ""
    source_site: str = ""
    identifier: str = ""
    url: str = ""
    filename: str
    licence: str = ""
    is_foundational: bool = False
    has_visuals: bool = True


class Chunk(BaseModel):
    """A retrievable unit of paper text (body text, or a figure/table caption + referring text)."""

    id: str  # "P3-p5-c2", or the figure id "P3-fig2" for figure/table chunks
    paper_id: str
    page: int
    section: str | None = None
    type: Literal["text", "figure", "table"] = "text"
    text: str
    suspicious: bool = False


class FigureCard(BaseModel):
    """A figure or table: cropped image + caption + the paragraphs that refer to it.

    `description` stays empty at ingest (ingestion makes no LLM calls); W3 interprets the
    image at question time.
    """

    id: str  # "P3-fig2" / "P3-tab1"
    paper_id: str
    page: int
    kind: FigureKind = "other"
    label: str  # "Figure 2"
    number: int
    caption: str
    bbox: tuple[float, float, float, float]
    image_path: str
    description: str = ""
    region_text: str = ""  # text PyMuPDF finds inside the crop (table cells, axis labels)
    referring_paragraphs: list[str] = Field(default_factory=list)
    readable: bool = True
    suspicious: bool = False


class Route(BaseModel):
    """Router output. No free text, so the router cannot answer or be hijacked."""

    model_config = ConfigDict(extra="forbid")

    workflow: Workflow
    mode: Literal[
        "answer", "evidence_check", "general", "named_papers", "chart", "diagram", "table", "overview", "limitations",
        "directions",
    ]
    papers: list[str] = Field(default_factory=list)
    figure_ref: str | None = None  # normalised, e.g. "Figure 3" / "Table 2"
    confidence: float = Field(ge=0.0, le=1.0)
    reason: Literal[
        "figure_ref", "compare_keywords", "evidence_keywords", "visual_keywords", "synthesis_keywords", "default",
        "fallback", "llm", "llm_fallback", "smalltalk", "general_keywords",
    ] = "default"


class Claim(BaseModel):
    """One statement in an answer, labelled by where it comes from."""

    text: str
    kind: ClaimKind
    citations: list[str] = Field(default_factory=list)


class Conflict(BaseModel):
    topic: str
    sources: list[str]
    note: str


class EvidenceItem(BaseModel):
    """A piece of evidence that was shown to the model, kept so the UI can display citations."""

    id: str
    paper_id: str
    page: int
    type: Literal["text", "figure", "table"] = "text"
    text: str
    image_path: str | None = None
    suspicious: bool = False
    score: float = 0.0


class SubQuestion(BaseModel):
    """W1: one part of the question and how well the evidence covers it."""

    question: str
    coverage: Literal["covered", "partly", "not_covered"]
    sources: list[str] = Field(default_factory=list)


class LLMAnswer(BaseModel):
    """What the model is asked to return (JSON). Code adds the route and evidence afterwards."""

    model_config = ConfigDict(extra="ignore")

    answer: str
    claims: list[Claim] = Field(default_factory=list)
    evidence_status: EvidenceStatus = "partial"
    missing_info: str | None = None
    conflicts: list[Conflict] = Field(default_factory=list)
    table: list[dict[str, str]] | None = None
    sub_questions: list[SubQuestion] = Field(default_factory=list)
    readable: bool = True  # W3: False if the figure could not be read
    in_scope: bool = True  # ask/general: False if the concept is outside ML / AI / computer vision


class Answer(BaseModel):
    """The single response shape every workflow returns to the UI and the eval harness."""

    answer: str
    claims: list[Claim] = Field(default_factory=list)
    evidence_status: EvidenceStatus
    missing_info: str | None = None
    conflicts: list[Conflict] = Field(default_factory=list)
    table: list[dict[str, str]] | None = None  # W2 comparison table
    sub_questions: list[SubQuestion] = Field(default_factory=list)
    route: Route
    initial_route: Route | None = None  # the router's decision before any fallback (for router accuracy)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)  # e.g. "Figure 9 not found; answered from text"
    llm_calls: int = 0
