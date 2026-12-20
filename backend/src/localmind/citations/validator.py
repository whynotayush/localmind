# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Strict server-side citation verification against retrieved source metadata."""

from __future__ import annotations

import re

from localmind.citations.models import CitationValidationReport, VerifiedCitation
from localmind.retrieval.hybrid import RetrievedPassage

# Matches single [1] or grouped [1, 2] numeric citation markers
_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# Strip any trailing LLM-authored Sources/References block so only verified UI citations show
_TRAILING_SOURCES_RE = re.compile(
    r"\n{1,2}(?:#{1,3}\s*)?(?:Sources|References|Citations)\s*:?\s*\n(?:\s*(?:\[\d+\]|[-*]).*\n?)+$",
    re.IGNORECASE,
)


def format_display_label(passage: RetrievedPassage) -> str:
    """Format canonical citation display label from database chunk metadata."""
    chunk = passage.chunk
    if chunk.page_number is not None:
        return f"{chunk.filename} — Page {chunk.page_number}"
    if chunk.slide_number is not None:
        return f"{chunk.filename} — Slide {chunk.slide_number}"
    if chunk.sheet_name:
        return f"{chunk.filename} — Sheet '{chunk.sheet_name}'"
    if chunk.section_heading:
        return f"{chunk.filename} — {chunk.section_heading}"
    return f"{chunk.filename} — {chunk.source_location}"


def make_excerpt(text: str, *, max_chars: int = 280) -> str:
    """Return clean verbatim excerpt from chunk text."""
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    clipped = compact[: max_chars - 3].rsplit(" ", 1)[0]
    return f"{clipped or compact[: max_chars - 3]}..."


def validate_and_bind_citations(
    raw_answer: str,
    context_passages: dict[int, RetrievedPassage],
    *,
    insufficient_evidence: bool = False,
) -> CitationValidationReport:
    """Verify every citation marker in raw_answer against context_passages.

    - Never trusts filenames or page numbers written by the LLM.
    - Drops any out-of-range or fabricated numeric citations (e.g., [99]).
    - Deduplicates identical (document_id, source_location) references and
      renumbers inline citation markers sequentially [1], [2], ...
    """
    cleaned_answer = _TRAILING_SOURCES_RE.sub("", raw_answer).strip()
    if insufficient_evidence or not context_passages:
        cleaned_answer = _CITATION_GROUP_RE.sub("", cleaned_answer).strip()
        return CitationValidationReport(
            answer_text=cleaned_answer,
            citations=[],
            dropped_invalid_refs=[],
            duplicate_refs_merged=0,
        )

    dropped_invalid: list[str] = []
    source_key_to_final_id: dict[tuple[str, str], int] = {}
    final_citations: list[VerifiedCitation] = []
    duplicate_merged = 0

    def _replace_match(match: re.Match[str]) -> str:
        nonlocal duplicate_merged
        nums = [int(part.strip()) for part in match.group(1).split(",") if part.strip().isdigit()]
        valid_ids: list[int] = []
        for num in nums:
            passage = context_passages.get(num)
            if passage is None:
                dropped_invalid.append(f"[{num}]")
                continue

            dedup_key = (passage.chunk.document_id, passage.chunk.source_location)
            if dedup_key in source_key_to_final_id:
                final_id = source_key_to_final_id[dedup_key]
                if final_id not in valid_ids:
                    valid_ids.append(final_id)
                else:
                    duplicate_merged += 1
                continue

            final_id = len(final_citations) + 1
            source_key_to_final_id[dedup_key] = final_id
            final_citations.append(
                VerifiedCitation(
                    citation_id=final_id,
                    document_id=passage.chunk.document_id,
                    collection_id=passage.chunk.collection_id,
                    chunk_id=passage.chunk.id,
                    filename=passage.chunk.filename,
                    source_location=passage.chunk.source_location,
                    page_number=passage.chunk.page_number,
                    slide_number=passage.chunk.slide_number,
                    sheet_name=passage.chunk.sheet_name,
                    section_heading=passage.chunk.section_heading,
                    excerpt=make_excerpt(passage.chunk.text),
                    display_label=format_display_label(passage),
                    score=round(passage.score, 6),
                )
            )
            valid_ids.append(final_id)

        if not valid_ids:
            return ""
        return "".join(f"[{cid}]" for cid in valid_ids)

    rewritten = _CITATION_GROUP_RE.sub(_replace_match, cleaned_answer)
    # Clean stray double spaces left by stripped invalid citations
    rewritten = re.sub(r"[ \t]{2,}", " ", rewritten)
    rewritten = re.sub(r"\s+([.,;:!?])", r"\1", rewritten).strip()

    return CitationValidationReport(
        answer_text=rewritten,
        citations=final_citations,
        dropped_invalid_refs=dropped_invalid,
        duplicate_refs_merged=duplicate_merged,
    )
