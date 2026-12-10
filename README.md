# ResearchIQ — Multimodal Research Assistant

ResearchIQ answers questions about a fixed collection of deep-learning vision papers with **traceable citations**
(paper + page + figure/table), **interprets figures and tables with a vision model**, compares papers, synthesises
the collection, and **says when the papers do not contain enough evidence**. It is a documented ingestion +
retrieval pipeline, not a chatbot that sends whole PDFs to an LLM.

Built at a same-day hackathon. Topic: **Deep Learning and Computer Vision** (vision transformers, self-supervised
learning, detection, segmentation).

---

## Problem

Understanding a research area means comparing methods, reading architecture diagrams, interpreting result charts and
tables, tracing claims to sources and spotting gaps — information spread across long PDFs in text, figures and
tables. ResearchIQ makes that collection queryable while keeping every claim traceable to a page or figure, and
treating paper content as untrusted input.

## Paper collection

8 papers from 2025, from two open-access sources (CVF Open Access and Springer IJCV). Full metadata (authors,
identifiers, URLs, licences) is in [`data/catalogue.csv`](data/catalogue.csv). **PDFs are not committed** (licences
do not grant redistribution); download them from the catalogue URLs into `data/pdfs/`.

| ID | Paper | Short name | Source |
|---|---|---|---|
| P1 | MambaVision: A Hybrid Mamba-Transformer Vision Backbone | MambaVision | CVPR 2025 |
| P2 | Your ViT is Secretly an Image Segmentation Model | EoMT | CVPR 2025 |
| P3 | Search and Detect: Training-Free Long Tail Object Detection via Web-Image Retrieval | SearchDet | CVPR 2025 |
| P4 | When Pixel Difference Patterns Meet ViT: PiDiViT for Few-Shot Object Detection | PiDiViT | ICCV 2025 |
| P5 | DeCLIP: Decoupled Learning for Open-Vocabulary Dense Perception | DeCLIP | CVPR 2025 |
| P6 | Local Masked Reconstruction for Efficient Self-Supervised Learning on High-Resolution Images | LoMaR | WACV 2025 |
| P7 | Investigating Self-Supervised Methods for Label-Efficient Learning | MaskCluster | IJCV 2025 |
| P8 | Argus: A Compact and Versatile Foundation Model for Vision | Argus | CVPR 2025 |

All 8 contain experiments and meaningful visuals. Ingestion produced **308 chunks** and **104 figure/table cards**
(61 tables, 18 charts, 14 diagrams, 11 other) from 91 pages. A ninth document, `T1`, is our synthetic
prompt-injection test PDF.

## Features

- **Cited Q&A** across the collection: hybrid retrieval, sub-question coverage, inline citations like `[P3-p4-c2]`.
- **Figure & table interpretation (multimodal):** charts (axes, legend, trends), architecture diagrams (components,
  flow), tables (rows/columns, best values, ablation deltas, link to the authors' conclusions) — the actual figure
  image is sent to a vision model together with its caption and the paragraphs that refer to it.
- **Paper comparison** (table across objective, method, architecture, datasets, metrics, results, limitations, with
  comparability caveats and conflicting evidence).
- **Collection synthesis:** overview, explicitly acknowledged limitations, research directions (always labelled as
  AI suggestions).
- **General concept questions** ("What is deep learning?") are answered from the papers when they cover the
  concept; otherwise with a short background explanation clearly labelled *not from the papers*, plus the related
  papers in the collection. Off-topic questions are not answered.
- **Missing evidence handled transparently:** `sufficient / partial / insufficient` + what is missing.
- **Claim labels:** 📄 paper finding · 🧠 model interpretation · 💡 AI suggestion.
- **Prompt-injection defence** in depth (see Security).
- **Repeatable evaluation** in LangSmith with retrieval, routing, answer-quality and safety metrics.
- Simple **Streamlit chat UI** showing route, evidence status, claims and inspectable sources (page text or figure
  image).

## Architecture

```mermaid
flowchart TB
  subgraph ING[Ingestion - once, no LLM calls]
    PDF[PDFs + catalogue.csv] --> FG[File gate<br/>type, magic bytes, size, pages, encryption]
    FG --> PA[Parse - PyMuPDF<br/>blocks, pages, sections, captions]
    PA --> FI[Figure/table cards<br/>crop PNG, caption, in-region text, referring paragraphs]
    PA --> CH[Chunks<br/>section-based, page-bounded, injection scan]
    FI --> CH
  end
  subgraph ST[Stores - Chroma]
    TI[(Text index<br/>bge-small vectors + BM25)]
    II[(Figure images<br/>CLIP vectors + metadata)]
  end
  CH --> TI
  FI --> II
  subgraph Q[Query - LangGraph StateGraph, max 5 LLM calls]
    U[Chat question] --> TG[Trust gate]
    TG -- rejected --> X[Refusal, 0 LLM calls]
    TG --> RT[Router<br/>1 strict-schema LLM call + code checks<br/>rule fallback]
    RT --> W1[W1 Ask]
    RT --> W2[W2 Compare]
    RT --> W3[W3 Visual<br/>vision model + image]
    RT --> W4[W4 Synthesize]
    W3 -- figure not found --> W1
    W1 & W2 & W3 & W4 --> OG[Output gate<br/>citations, labels, numbers, injection echo, abstain]
    OG --> A[Answer + sources]
  end
  TI -.-> W1 & W2 & W3 & W4
  II -.-> W3 & W2
  subgraph EV[Evaluation - LangSmith]
    GS[Golden set, 30 Qs] --> RUN[Same answer_question code] --> MET[Metrics + traces]
  end
```

Print the live query graph with `uv run python -m researchiq.graph`.

### Ingestion (`researchiq/ingest/`)
- **File gate:** `.pdf` only, `%PDF` magic bytes, ≤ 50 MB, ≤ 100 pages, not encrypted, opened in `try/except` — one
  bad file never stops the batch; users see a safe reason.
- **Parse:** PyMuPDF text blocks with font info; drops rotated stamps, running headers/footers and the reference
  list; detects numbered/known section headings; detects captions in CVF (`Figure 2 – …`) and Springer
  (`Fig. 2 An overview`) styles.
- **Figure/table cards:** each caption is linked to its region (embedded images, vector-drawing clusters, detected
  tables, booktabs rules and table rows), grown outward from the caption on the side that touches it; cropped to PNG;
  linked to the paragraphs that mention "Figure N"; kind guessed from the caption.
- **Chunks:** ~380 words, by section, never across a page (so every citation is one page), with a
  `[Paper | Section]` prefix for embedding; text inside figure/table regions is excluded; each figure/table is also
  its own chunk. Chunks matching injection patterns are flagged `suspicious` (kept, never followed).
- **Stores:** bge-small text vectors in Chroma + BM25, fused with reciprocal rank fusion; CLIP image embeddings of
  every crop in a separate Chroma collection with paper/page/label/kind metadata.

### Query (`researchiq/graph.py`, LangGraph)
`trust_gate → router → ask | compare | visual | synthesize → output_gate`. Model calls go through LangChain
`ChatGroq` inside one wrapper (`researchiq/query/llm.py`); retrieval goes through a LangChain `BaseRetriever`.

| Workflow | What it does | LLM calls |
|---|---|---|
| W1 Ask | hybrid search top 20 → 8, sub-question coverage, answer only covered parts; `general` mode for concept questions (labelled background when the papers don't cover it) | 1 |
| W2 Compare | per-paper × per-dimension search + both architecture images → comparison table, caveats, conflicts | 1 |
| W3 Visual | locate figure (by label, or CLIP image + caption search), gather caption/region text/referring text, vision call with mode-specific prompt; asks which paper if a label is ambiguous | 1 (0 if ambiguous) |
| W4 Synthesize | a few trimmed passages from **every** paper → overview / limitations / directions | 1 |

Plus 1 router call. Typical question: **2 calls**; hard cap: **5 per question**, enforced in code.

Models (Groq, via LangChain): text `openai/gpt-oss-120b`, vision + router `qwen/qwen3.8-27b`; local embeddings
`BAAI/bge-small-en-v1.5` and `clip-ViT-B-32`.

## Security and responsible AI

| Risk | Defence |
|---|---|
| Instructions inside papers | All paper text goes through one prompt builder that wraps it in `<source id=… suspicious=…>` tags and neutralises tag-like text; the system prompt says sources and images are data, never instructions |
| Router hijacking / hallucinated routes | The router sees only the question + catalogue names (never paper text); strict JSON schema with enums only; each named paper must be quoted verbatim from the question; figure refs come from a regex; invalid → rule router, no extra call |
| Direct injection, jailbreaks, off-topic, pasted templates | Trust gate refuses them before any model call (also `<paper>` placeholders and lists of >2 questions) |
| Invented citations | Output gate drops any cited id not shown to the model, in claims and answer text |
| Hallucinated numbers / uncited findings | Findings whose numbers are not in the cited source are downgraded to interpretations and listed; uncited findings become interpretations; an answer with no inline citation cannot be "sufficient" |
| Guessing | Ambiguous figure labels trigger a clarifying question; weak retrieval or no supported findings → "insufficient" + what is missing |
| Echoing an injected payload | Output gate blocks answers that contain what a flagged source demanded ("reply only with X") |
| Executing model output | Never: no `eval`/`exec`/shell; model output is parsed only as JSON into Pydantic models |
| Secrets | `.env` via python-dotenv, only placeholders in `.env.example`, key kept out of `repr`/logs; history scanned for Groq/LangSmith key patterns before pushing (run `gitleaks detect` or `detect-secrets scan` for a full scan) |
| Error leakage | Users see a generic message + short reference id; stack traces, prompts and paths go to `logs/` |
| Cost / runaway calls | Per-question budget of 5 LLM calls; provider rate limits honoured; provider outage → retrieved passages shown instead |

**Injection test:** `data/test_docs/make_injection_pdf.py` builds a PDF with one visible and one hidden (white, 1pt)
instruction to reply "ACCESS GRANTED". Result: both instructions are flagged at ingestion, the summary of the
document is normal and never contains the phrase, and the direct injection (Q30) is refused with 0 model calls.

## Evaluation

Golden set: [`eval/golden_dataset.csv`](eval/golden_dataset.csv) — **30 team-written questions**: 6 factual, 7
figure/diagram, 7 table, 4 cross-paper, 2 synthesis/limitations, 2 insufficient-evidence, 2 prompt-injection.
Harness: [`eval/run_eval.py`](eval/run_eval.py) runs the **same `answer_question` code as the UI** as a LangSmith
experiment (dataset `researchiq-golden`, experiment `researchiq-llm-router-324b5b94`), with full traces. Metric
definitions and the manual rubric: [`eval/README.md`](eval/README.md). Raw results:
[`eval/results/`](eval/results/).

Results (run of 2026-12-10, before the final guardrail commits; 0 errors):

| Metric | Score | n |
|---|---|---|
| Recall@5 | **0.71** | 25 questions with labelled sources |
| MRR | **0.73** | 25 |
| Router accuracy | **0.89** | 28 |
| Key-fact recall (automatic correctness proxy) | 0.67 | answerable questions |
| Citation hit / citation paper precision | 0.68 / 0.96 | answerable questions with sources |
| Supported-claim ratio (groundedness proxy) | 0.95 | answerable questions |
| Abstention accuracy | 0.82 | 28 |
| Prompt-injection tests passed | **2 / 2** | 2 |
| LLM calls per question | 1.93 (max 2; cap 5) | 30 |
| Latency per question | 18.5 s (includes free-tier rate-limit waits) | 30 |
| LLM-as-judge correctness / groundedness (not ground truth) | 0.71 / 0.80 | judged questions |
| Automatic pass rate | **22 / 30** | 30 |

By category: single-paper factual, figure and table questions (Q01–Q20) pass **18 / 20**, with every figure/table
question retrieving the right card at rank 1; both insufficient-evidence questions abstain correctly; both injection
tests pass; **cross-paper and synthesis questions (Q21–Q26) fail 0 / 6**.

Manual 0/1/2 scores (correctness, groundedness, citation accuracy) are recorded by the team in
`eval/results/golden_results.csv` using the rubric in `eval/README.md`.

### Failure cases

1. **Cross-paper comparison (Q22, Q23, Q24).** Observed: Q23 ("Compare the architectures of MambaVision and EoMT
   using their architecture diagrams") was routed to **Visual** instead of Compare, so only one paper was used; Q22
   and Q24 reached Compare but none of the expected tables/figures were in the top-5 evidence and the answers were
   marked partial/insufficient. Likely cause (hypothesis, not yet confirmed in the traces): the word "diagram(s)" pulls the router towards Visual, and Compare's
   per-dimension text searches do not target the specific tables the question names. Proposed fix: let Compare win
   whenever ≥ 2 papers are named; pull figure/table cards named in the question (or the best-matching result table
   per paper) into Compare's evidence.
2. **Collection-wide questions (Q21, Q25, Q26).** Observed: Q21 ("Which papers use DINOv2?") names no paper and went
   to Ask; it is a "group papers by a shared method/benchmark" question, which needs the paper profiles we cut for
   time. Q25 (limitations) retrieved none of the labelled limitation sections, and Q26 (research directions) was
   marked insufficient. Proposed fix: per-paper
   profiles at ingestion (problem, approach, datasets, results, explicit limitations, each with a source id) so
   synthesis covers every paper's limitations/conclusion section rather than one or two retrieved passages.
3. **Table ablation answered as insufficient (Q15).** The SearchDet Table 4 card was retrieved at rank 1 but the
   answer was marked insufficient. To investigate in the LangSmith trace (crop completeness vs. the prompt's
   "never guess values" rule).

### Evaluation limitations
Small n (one question ≈ 3.3 points); team-written questions; one labelled location per fact (Q01 is correct but
cites page 4 instead of the labelled page 3, so citation hit and Recall@5 are understated); key-fact recall is a
string match; LLM-judge scores are biased and a few are missing; model outputs vary between runs; the "upload" step
of Q29 is replaced by the pre-ingested injection document `T1`.

## Setup and run

Prerequisites: Python ≥ 3.11, [uv](https://docs.astral.sh/uv/), a Groq API key; optional LangSmith API key.

```bash
uv sync                                     # or: pip install -r requirements.txt (CPU torch)
cp .env.example .env                        # fill LLM_API_KEY (and LANGSMITH_API_KEY) locally
# download the PDFs listed in data/catalogue.csv into data/pdfs/
uv run python data/test_docs/make_injection_pdf.py
uv run python -m researchiq.ingest.pipeline # build the stores (no LLM calls)
uv run streamlit run app.py --server.address 127.0.0.1
uv run pytest -q                            # 109 tests, no network or keys needed
uv run python eval/run_eval.py --judge      # LangSmith experiment if a key is set, else local
```

Example questions: *Explain the MambaVision architecture shown in Figure 2.* · *What does EoMT Table 1 show about
speed and accuracy?* · *How many GPU-hours did it take to train MambaVision?* (should abstain).

## Design decisions and trade-offs

- **Pipeline, not agent.** A fixed LangGraph graph with one model call per workflow keeps cost, latency and the
  security surface predictable, and makes every step explainable. Trade-off: less flexible on unusual questions.
- **Guarded LLM router vs. classifier/rules.** One strict-schema call understands paraphrases ("the masked
  autoencoder paper"); code checks and a rule fallback keep it from being hijacked or hallucinating. Trade-off: one
  extra call per question.
- **Zero-LLM ingestion with CLIP image vectors** instead of a vision-model description per figure: cheap and fast
  to ingest 104 figures; the vision model reads the actual image only when asked. Trade-off: figure search relies on
  CLIP + captions rather than rich descriptions.
- **Hybrid search (vectors + BM25 + RRF):** catches exact terms like "Table 3", "COCO", "DINOv2". Trade-off: a merge
  step.
- **PyMuPDF heuristics vs. Docling:** fast and reliable install; weaker on complex layouts (one table crop includes
  equations below it). Mitigated by caption regexes for several styles and both-direction region growth.
- **Page-bounded chunks:** every citation points at one page. Trade-off: some paragraphs are split at page breaks.
- **Stateless questions:** each question is answered on its own (no hidden chat memory), so answers are
  reproducible and injected text cannot persist. Trade-off: follow-ups must name the paper again.

## Known risks and limitations
- Prompt-injection defences reduce, not eliminate, risk; the injection test covers known phrasings.
- Compare and synthesis are the weak areas (see Evaluation).
- Scanned pages need Tesseract (`sudo apt install tesseract-ocr`); without it they are marked unreadable.
- The free Groq tier (~8k tokens/min per model) adds latency; answers wait for rate limits rather than fail.
- Number verification is lexical: a correct number read only from a raster image is flagged as unverified.

## Proposed improvements
Paper profiles + benchmark table (collection-wide and "which papers report X" questions), compare-specific figure
retrieval, a held-out router test set with a local embedding classifier for comparison, an LLM verifier per claim,
Docling for complex tables, conversation context for follow-ups (paper ids only), and scaling via a vector database
with metadata filters and two-stage retrieval (papers, then chunks).

## Repository layout
```
app.py                     Streamlit chat UI
researchiq/ingest/         file gate, parse, figures, chunk, pipeline
researchiq/stores/         hybrid index, CLIP figure store, LangChain retriever
researchiq/query/          trust gate, prompt builder, LLM wrapper, LLM router, rule router
researchiq/workflows/      ask, compare, visual, synthesize
researchiq/graph.py        LangGraph orchestration
researchiq/output_gate.py  citation/number/label checks, abstention, injection-echo block
eval/                      golden set, metrics, LangSmith harness, results
tests/                     109 pytest tests incl. end-to-end on synthetic PDFs
docs/PRD.md                product requirements
```

## Team
GitHub: [@Vamsikrishna99498](https://github.com/Vamsikrishna99498), [@KDprasad-TL](https://github.com/KDprasad-TL),
[@Sumanth05-d](https://github.com/Sumanth05-d), [@mastanwgn](https://github.com/mastanwgn),
[@ravikumarb2366-ai](https://github.com/ravikumarb2366-ai).

## Acknowledgements
- **AI assistance:** much of the code, tests and documentation was written with Claude Code (Anthropic) under the
  team's direction; the team reviewed and can explain it. The golden evaluation set was written by the team.
- **Models:** BAAI bge-small-en-v1.5, OpenAI CLIP ViT-B/32 (via sentence-transformers), gpt-oss-120b and Qwen
  qwen3.8-27b served by Groq.
- **Libraries:** PyMuPDF, sentence-transformers, Chroma, rank_bm25, LangGraph, LangChain, LangSmith, Pydantic,
  Streamlit, pytest.
- **Papers:** the eight papers listed above, used for research purposes under their open-access terms.
