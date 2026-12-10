"""Safe user-facing errors.

Users only ever see a generic message plus a short reference ID. Details (stack traces,
prompts, file paths, raw provider errors) go to logs/researchiq.log under that reference.
"""

from __future__ import annotations

import logging
import secrets

from researchiq.config import LOG_DIR

_logger: logging.Logger | None = None


def get_logger() -> logging.Logger:
    """Return the app logger, writing to logs/researchiq.log (created on first use)."""
    global _logger
    if _logger is None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger("researchiq")
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            handler = logging.FileHandler(LOG_DIR / "researchiq.log", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger.addHandler(handler)
        logger.propagate = False
        _logger = logger
    return _logger


class UserFacingError(Exception):
    """An error whose `message` is safe to show to users as is."""

    def __init__(self, message: str, ref: str | None = None):
        super().__init__(message)
        self.message = message
        self.ref = ref

    def display(self) -> str:
        return f"{self.message} (ref: {self.ref})" if self.ref else self.message


class LLMUnavailableError(UserFacingError):
    def __init__(self, ref: str | None = None):
        super().__init__("Model service unavailable. Please try again shortly.", ref)


class BudgetExceededError(UserFacingError):
    def __init__(self, ref: str | None = None):
        super().__init__("This question needed too many model calls and was stopped.", ref)


def new_ref() -> str:
    """Short random reference ID shown to the user and written to the log."""
    return secrets.token_hex(2)


def log_exception(exc: BaseException, context: str = "") -> str:
    """Log an exception with full details and return the reference ID for the user."""
    ref = new_ref()
    get_logger().error("ref=%s context=%s", ref, context, exc_info=exc)
    return ref


def safe_error(exc: BaseException, context: str = "") -> UserFacingError:
    """Convert any exception into a UserFacingError with a logged reference."""
    if isinstance(exc, UserFacingError):
        if exc.ref is None:
            exc.ref = log_exception(exc, context)
        return exc
    ref = log_exception(exc, context)
    return UserFacingError("Something went wrong while answering. Please try again.", ref)
