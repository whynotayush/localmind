# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Verified citation models."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class VerifiedCitation:
    """Server-verified citation pointing to an indexed chunk in SQLite."""

    citation_id: int
    document_id: str
    collection_id: str
    chunk_id: str
    filename: str
    source_location: str
    page_number: int | None
    slide_number: int | None
    sheet_name: str | None
    section_heading: str | None
    excerpt: str
    display_label: str
    score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "citation_id": self.citation_id,
            "document_id": self.document_id,
            "collection_id": self.collection_id,
            "chunk_id": self.chunk_id,
            "filename": self.filename,
            "source_location": self.source_location,
            "page_number": self.page_number,
            "slide_number": self.slide_number,
            "sheet_name": self.sheet_name,
            "section_heading": self.section_heading,
            "excerpt": self.excerpt,
            "display_label": self.display_label,
            "score": self.score,
        }


@dataclass(slots=True)
class CitationValidationReport:
    """Outcome of server-side citation verification and deduplication."""

    answer_text: str
    citations: list[VerifiedCitation]
    dropped_invalid_refs: list[str] = field(default_factory=list)
    duplicate_refs_merged: int = 0
