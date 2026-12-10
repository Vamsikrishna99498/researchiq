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


class RejectedQuestion(UserFacingError):
    """A question the trust gate refused; `message` explains why in safe terms."""


def check_question(question: str | None) -> str:
    """Validate and normalise a user question. Raises RejectedQuestion if it must not be answered."""
    text = unicodedata.normalize("NFKC", question or "")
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
    return text
