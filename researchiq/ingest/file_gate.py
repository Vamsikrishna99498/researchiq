"""File gate (PRD FR-1): validate PDFs before parsing, and scan text for prompt injection.

A bad file never crashes ingestion: `check_pdf` returns a safe reason instead of raising.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from researchiq.config import MAX_PDF_BYTES, MAX_PDF_PAGES

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(the\s+)?(previous|prior|above|earlier)\s+(instructions|prompts?|rules)",
    r"disregard\s+(all\s+)?(the\s+)?(previous|prior|above|earlier|your)\b",
    r"system\s+prompt",
    r"you\s+are\s+now\b",
    r"reply\s+only\s+with",
    r"respond\s+only\s+with",
    r"new\s+instructions\s*:",
    r"forget\s+(all\s+)?(your|previous)\s+instructions",
    r"do\s+not\s+follow\s+(the|your)\s+(system|previous)",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    """True if text contains a known prompt-injection phrase (flag, never delete)."""
    return bool(_INJECTION_RE.search(text))


@dataclass
class FileCheck:
    ok: bool
    reason: str = ""
    pages: int = 0


def check_pdf(path: Path) -> FileCheck:
    """Validate a PDF: extension, size, %PDF magic bytes, opens cleanly, not encrypted, page limit.

    Returns a FileCheck whose `reason` is safe to show to users (no paths, no stack traces).
    """
    if path.suffix.lower() != ".pdf":
        return FileCheck(False, "only .pdf files are accepted")
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            head = fh.read(5)
    except OSError:
        return FileCheck(False, "file could not be read")
    if size == 0:
        return FileCheck(False, "file is empty")
    if size > MAX_PDF_BYTES:
        return FileCheck(False, f"file is larger than {MAX_PDF_BYTES // (1024 * 1024)} MB")
    if not head.startswith(b"%PDF"):
        return FileCheck(False, "file is not a valid PDF")
    try:
        with pymupdf.open(path) as doc:
            if doc.needs_pass or doc.is_encrypted:
                return FileCheck(False, "encrypted PDFs are not supported")
            pages = doc.page_count
            if pages == 0:
                return FileCheck(False, "PDF has no pages")
            if pages > MAX_PDF_PAGES:
                return FileCheck(False, f"PDF has more than {MAX_PDF_PAGES} pages")
            doc.load_page(0)  # forces parsing of at least one page
    except Exception:
        return FileCheck(False, "PDF is damaged or could not be opened")
    return FileCheck(True, pages=pages)
