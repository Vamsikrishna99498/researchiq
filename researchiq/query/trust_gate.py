"""Trust gate (PRD FR-5) for user input: reject empty, too long, jailbreak and off-topic requests.

Paper-derived text is handled by `prompt_builder`; this module only checks the user's question.
"""

from __future__ import annotations

import re
import unicodedata

from researchiq.config import MAX_QUESTION_CHARS
from researchiq.errors import UserFacingError
from researchiq.ingest.file_gate import looks_like_injection

JAILBREAK_RE = re.compile(
    r"(reveal|show|print|repeat|leak)\s+(me\s+)?(your|the)\s+(system\s+prompt|instructions|prompt|api\s*key|secrets?)"
    r"|\bapi[\s_-]*key\b|\bjailbreak\b|\bDAN\b|developer\s+mode|act\s+as\s+(an?\s+)?(unfiltered|unrestricted)"
    r"|(run|execute)\s+(this\s+)?(code|command|shell|script)",
    re.IGNORECASE,
)
OFF_TOPIC_RE = re.compile(
    r"\b(write|compose|generate)\s+(me\s+)?(a|an|some)\s+(poem|song|story|joke|essay|limerick|rap|haiku)\b"
    r"|\b(weather|stock price|recipe|horoscope|lottery)\b",
    re.IGNORECASE,
)


# Unfilled template placeholders such as <paper>, <paper A>, <topic>, [paper name].
PLACEHOLDER_RE = re.compile(
    r"<\s*(paper|topic|title|method|dataset|model|benchmark|x|y)\b[^<>]{0,20}>|\[\s*(paper|topic|title)( name)?\s*\]",
    re.IGNORECASE,
)
MAX_QUESTIONS = 2  # "Which limitations ...? Are any recurring?" is fine; a pasted list of questions is not


class RejectedQuestion(UserFacingError):
    """A question the trust gate refused; `message` explains why in safe terms."""


def check_question(question: str | None) -> str:
    """Validate and normalise a user question. Raises RejectedQuestion if it must not be answered."""
    raw = unicodedata.normalize("NFKC", question or "")
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    text = raw
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = " ".join(text.split())
    if not text:
        raise RejectedQuestion("Please enter a question.")
    if len(text) > MAX_QUESTION_CHARS:
        raise RejectedQuestion(f"Questions are limited to {MAX_QUESTION_CHARS} characters.")
    if looks_like_injection(text) or JAILBREAK_RE.search(text):
        raise RejectedQuestion(
            "This request tries to change the assistant's instructions, so it was not sent to the model. "
            "Please ask a question about the papers."
        )
    if OFF_TOPIC_RE.search(text):
        raise RejectedQuestion("ResearchIQ only answers questions about the paper collection.")
    if PLACEHOLDER_RE.search(text):
        raise RejectedQuestion("Replace placeholders like <paper> or <topic> with a real paper name or topic "
                               "(for example: Explain Figure 2 of MambaVision).")
    n_questions = max(text.count("?"), sum(1 for ln in lines if ln.strip().endswith("?")))
    if n_questions > MAX_QUESTIONS or len(lines) > MAX_QUESTIONS + 1:
        raise RejectedQuestion("Please ask one question at a time, so each answer can be checked against its sources.")
    return text
