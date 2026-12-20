# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Data models for document extraction and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ExtractedSection:
    """A structural unit extracted from a document (page, slide, sheet, or heading block)."""

    text: str
    source_location: str
    page_number: int | None = None
    slide_number: int | None = None
    sheet_name: str | None = None
    section_heading: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExtractionDiagnostics:
    """Diagnostics produced during text extraction."""

    extractor_name: str
    total_chars: int
    section_count: int
    empty_units: int = 0
    is_scanned_pdf: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ExtractedDocument:
    """Complete extracted representation of a source document."""

    file_type: str
    sections: list[ExtractedSection]
    diagnostics: ExtractionDiagnostics
    page_count: int | None = None
    slide_count: int | None = None
    sheet_count: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
