# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""DOCX extraction preserving headings and table content."""

from __future__ import annotations

from pathlib import Path

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from localmind.core.errors import ExtractionError
from localmind.extraction.cleaning import clean_extracted_text
from localmind.extraction.models import (
    ExtractedDocument,
    ExtractedSection,
    ExtractionDiagnostics,
)


def extract_docx(file_path: Path) -> ExtractedDocument:
    """Extract structured sections from a DOCX document in reading order."""
    try:
        doc = DocxDocument(str(file_path))
    except Exception as exc:
        raise ExtractionError(f"Failed to open DOCX '{file_path.name}': {exc}") from exc

    sections: list[ExtractedSection] = []
    current_heading: str | None = None
    buffer: list[str] = []

    def flush_buffer() -> None:
        if not buffer:
            return
        joined = clean_extracted_text("\n\n".join(buffer))
        buffer.clear()
        if not joined:
            return
        location = (
            f"Section: {current_heading}" if current_heading else f"Section {len(sections) + 1}"
        )
        sections.append(
            ExtractedSection(
                text=joined,
                source_location=location,
                section_heading=current_heading,
            )
        )

    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = clean_extracted_text(para.text)
            if not text:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading" in style_name or style_name == "title":
                flush_buffer()
                current_heading = text[:160]
                buffer.append(text)
            else:
                buffer.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            table_lines: list[str] = []
            for row in table.rows:
                cells = [clean_extracted_text(cell.text).replace("\n", " ") for cell in row.cells]
                if any(cells):
                    table_lines.append(" | ".join(cells))
            if table_lines:
                buffer.append("\n".join(table_lines))

    flush_buffer()

    if not sections:
        raise ExtractionError(f"DOCX '{file_path.name}' contains no extractable text.")

    props = doc.core_properties
    metadata: dict[str, object] = {}
    if props.title:
        metadata["title"] = props.title
    if props.author:
        metadata["author"] = props.author

    return ExtractedDocument(
        file_type="docx",
        sections=sections,
        metadata=metadata,
        diagnostics=ExtractionDiagnostics(
            extractor_name="python-docx",
            total_chars=sum(len(s.text) for s in sections),
            section_count=len(sections),
        ),
    )
