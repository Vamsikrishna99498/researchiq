"""Deterministic replies for greetings, thanks and "what can you do" (no LLM call, no retrieval).

Matches only when the WHOLE message is small talk, so "hi, what does EoMT Table 1 show?" still
goes through the normal pipeline.
"""

from __future__ import annotations

import re

from researchiq.schemas import Paper

_GREETING = r"(hi|hello|hey|hiya|howdy|yo|good\s+(morning|afternoon|evening|day)|greetings)(\s+(there|all|everyone|researchiq|bot))?"
_THANKS = r"(thanks|thank\s+you|thx|ty|cheers|great|ok|okay|cool|nice|awesome|got\s+it)(\s+(a\s+lot|so\s+much|very\s+much))?"
_BYE = r"(bye|goodbye|see\s+you|see\s+ya|good\s+night)"
_HELP = r"(help|who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|how\s+do(es)?\s+(i|this|it)\s+work|how\s+are\s+you)"
SMALLTALK_RE = re.compile(
    rf"^\s*(({_GREETING}|{_THANKS}|{_BYE}|{_HELP})[\s,!.?]*)+$", re.IGNORECASE
)


def is_smalltalk(text: str) -> bool:
    return bool(SMALLTALK_RE.match(text))


def reply(text: str, papers: list[Paper]) -> str:
    names = ", ".join(p.short_name or p.title for p in papers if not p.paper_id.startswith("T"))
    lower = text.lower()
    if re.search(_THANKS, lower) and not re.search(_GREETING, lower):
        opener = "You're welcome!"
    elif re.search(_BYE, lower):
        return "Goodbye! Come back any time you have a question about the papers."
    else:
        opener = "Hi! I'm ResearchIQ."
    return (f"{opener} I answer questions about this paper collection ({names}) with citations to the page, "
            "figure or table. You can ask me to explain a figure or table (e.g. \"Explain Figure 2 of MambaVision\"), "
            "compare two papers, summarise the collection, or check whether the papers contain enough evidence on a topic.")
