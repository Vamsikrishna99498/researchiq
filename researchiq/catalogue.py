"""Paper catalogue (data/catalogue.csv) and fuzzy paper-name matching for the router."""

from __future__ import annotations

import csv
import re
from difflib import SequenceMatcher
from pathlib import Path

from researchiq.schemas import Paper

COLUMNS = [
    "paper_id", "title", "short_name", "authors", "year", "source_site", "identifier",
    "url", "filename", "licence", "is_foundational", "has_visuals",
]


def _bool(v: str | None) -> bool:
    return str(v or "").strip().lower() in {"1", "true", "yes", "y"}


def load_catalogue(path: Path) -> list[Paper]:
    """Read catalogue.csv; rows without paper_id or filename are skipped."""
    if not path.exists():
        return []
    papers = []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            if not row.get("paper_id") or not row.get("filename"):
                continue
            row["is_foundational"] = _bool(row.get("is_foundational"))
            row["has_visuals"] = _bool(row.get("has_visuals", "true"))
            papers.append(Paper.model_validate({k: v for k, v in row.items() if k in Paper.model_fields}))
    return papers


def draft_catalogue(pdf_dir: Path, path: Path) -> list[Paper]:
    """Create a placeholder catalogue from the PDFs on disk (P1..Pn by filename) for the team to complete."""
    papers = [
        Paper(paper_id=f"P{i}", title=p.stem.replace("_", " "), short_name=p.stem[:30], filename=p.name)
        for i, p in enumerate(sorted(pdf_dir.glob("*.pdf")), start=1)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for p in papers:
            writer.writerow({k: getattr(p, k) for k in COLUMNS})
    return papers


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


def match_papers(question: str, papers: list[Paper], threshold: float = 0.85) -> list[str]:
    """Find papers named in a question by paper_id, short name or title (code only, no LLM).

    Returns paper_ids in the order they are mentioned.
    """
    q = _norm(question)
    q_words = q.split()
    found: list[tuple[int, str]] = []
    for p in papers:
        pos = -1
        m = re.search(rf"\b(paper\s*)?{p.paper_id.lower()}\b", question.lower())
        if m:
            pos = m.start()
        for name in filter(None, [_norm(p.short_name), _norm(p.title)]):
            if pos >= 0:
                break
            exact = re.search(rf"\b{re.escape(name)}\b", q)
            if exact and len(name) >= 3:
                pos = exact.start()
                continue
            # fuzzy: compare the name against same-length windows of the question
            n = len(name.split())
            if n == 0 or n > len(q_words):
                continue
            for i in range(len(q_words) - n + 1):
                window = " ".join(q_words[i : i + n])
                if SequenceMatcher(None, window, name).ratio() >= threshold:
                    pos = len(" ".join(q_words[:i]))
                    break
        if pos >= 0:
            found.append((pos, p.paper_id))
    return [pid for _, pid in sorted(found)]
