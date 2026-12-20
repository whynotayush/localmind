# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Deterministic text cleaning and normalization for extracted documents."""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+\n")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z0-9])-\n([a-z])")


def clean_extracted_text(text: str) -> str:
    """Normalize Unicode, line endings, and noisy whitespace while preserving paragraphs."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin soft hyphenation across line breaks inside prose
    normalized = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", normalized)
    # Remove non-printable control chars except newline and tab
    normalized = "".join(ch for ch in normalized if ch in ("\n", "\t") or ord(ch) >= 32)
    normalized = _TRAILING_SPACE_RE.sub("\n", normalized)
    normalized = _MULTI_SPACE_RE.sub(" ", normalized)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()
