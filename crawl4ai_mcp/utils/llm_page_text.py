"""Input and output limits for the LLM extraction prompts."""

import logging
import os
from typing import Optional, Tuple

MAX_CHARS_ENV = "CRAWL4AI_LLM_EXTRACTION_MAX_CHARS"
MAX_TOKENS_ENV = "CRAWL4AI_LLM_EXTRACTION_MAX_TOKENS"
DEFAULT_MAX_TOKENS = 4000


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        logging.warning(f"Invalid {name} '{raw}'. Using {default}")
        return default
    return value


def llm_max_tokens() -> int:
    """Token limit for the LLM's extraction reply."""
    return _positive_int(MAX_TOKENS_ENV, DEFAULT_MAX_TOKENS)


def llm_page_text(
    content: Optional[str],
    markdown: Optional[str],
    default_max_chars: int,
) -> Tuple[str, Optional[str]]:
    """Return (text for the prompt, warning if it was cut).

    Prefers markdown: in HTML, markup uses up the limit before the page body.
    """
    if (markdown or "").strip():
        text, kind = markdown, "markdown"
    else:
        text, kind = content or "", "HTML"

    limit = _positive_int(MAX_CHARS_ENV, default_max_chars)
    if len(text) <= limit:
        return text, None
    return text[:limit], (
        f"Only the first {limit:,} of {len(text):,} characters of the page "
        f"{kind} were sent to the LLM, so results may be incomplete. "
        f"Raise {MAX_CHARS_ENV} on the server to send more."
    )
