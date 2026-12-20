# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""XLSX and PPTX extraction preserving sheet names, row groups, and slide numbers."""

from __future__ import annotations

from pathlib import Path

import openpyxl
from pptx import Presentation

from localmind.core.errors import ExtractionError
from localmind.extraction.cleaning import clean_extracted_text
from localmind.extraction.models import (
    ExtractedDocument,
    ExtractedSection,
    ExtractionDiagnostics,
)


def extract_xlsx(file_path: Path, *, rows_per_section: int = 25) -> ExtractedDocument:
    """Extract sheets and row data from an XLSX workbook without loading whole sheets unnecessarily."""
    try:
        wb = openpyxl.load_workbook(str(file_path), read_only=True, data_only=True)
    except Exception as exc:
        raise ExtractionError(f"Failed to open XLSX '{file_path.name}': {exc}") from exc

    sections: list[ExtractedSection] = []
    sheet_names = list(wb.sheetnames)
    empty_sheets = 0

    try:
        for sheet_name in sheet_names:
            ws = wb[sheet_name]
            headers: list[str] | None = None
            row_lines: list[str] = []
            start_row_idx = 1

            for row_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
                values = [
                    "" if v is None else clean_extracted_text(str(v)).replace("\n", " ")
                    for v in row
                ]
                if not any(values):
                    continue
                if headers is None:
                    headers = [val or f"col_{i + 1}" for i, val in enumerate(values)]
                    row_lines.append("Headers: " + " | ".join(headers))
                    start_row_idx = row_idx
                    continue

                pairs = [
                    f"{headers[i] if i < len(headers) else f'col_{i + 1}'}={val}"
                    for i, val in enumerate(values)
                    if val
                ]
                if pairs:
                    row_lines.append(f"Row {row_idx}: " + "; ".join(pairs))

                if len(row_lines) >= rows_per_section:
                    sections.append(
                        ExtractedSection(
                            text="\n".join(row_lines),
                            source_location=f"Sheet '{sheet_name}' (rows {start_row_idx}-{row_idx})",
                            sheet_name=sheet_name,
                            section_heading=sheet_name,
                            metadata={"row_start": start_row_idx, "row_end": row_idx},
                        )
                    )
                    row_lines = []
                    start_row_idx = row_idx + 1

            if row_lines:
                sections.append(
                    ExtractedSection(
                        text="\n".join(row_lines),
                        source_location=f"Sheet '{sheet_name}' (rows {start_row_idx}+)",
                        sheet_name=sheet_name,
                        section_heading=sheet_name,
                        metadata={"row_start": start_row_idx},
                    )
                )
            elif headers is None:
                empty_sheets += 1
    finally:
        wb.close()

    if not sections:
        raise ExtractionError(f"XLSX workbook '{file_path.name}' contains no non-empty cells.")

    return ExtractedDocument(
        file_type="xlsx",
        sections=sections,
        sheet_count=len(sheet_names),
        metadata={"sheet_names": sheet_names},
        diagnostics=ExtractionDiagnostics(
            extractor_name="openpyxl",
            total_chars=sum(len(s.text) for s in sections),
            section_count=len(sections),
            empty_units=empty_sheets,
        ),
    )


def extract_pptx(file_path: Path) -> ExtractedDocument:
    """Extract text, tables, and speaker notes per slide from a PPTX presentation."""
    try:
        prs = Presentation(str(file_path))
    except Exception as exc:
        raise ExtractionError(f"Failed to open PPTX '{file_path.name}': {exc}") from exc

    slide_count = len(prs.slides)
    if slide_count == 0:
        raise ExtractionError(f"PPTX '{file_path.name}' contains zero slides.")

    sections: list[ExtractedSection] = []
    empty_slides = 0

    for slide_num, slide in enumerate(prs.slides, start=1):
        title_text: str | None = None
        parts: list[str] = []

        if slide.shapes.title and slide.shapes.title.text:
            title_text = clean_extracted_text(slide.shapes.title.text)
            if title_text:
                parts.append(title_text)

        for shape in slide.shapes:
            if slide.shapes.title is not None and shape == slide.shapes.title:
                continue
            if shape.has_text_frame:
                txt = clean_extracted_text(shape.text_frame.text)
                if txt:
                    parts.append(txt)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [clean_extracted_text(c.text).replace("\n", " ") for c in row.cells]
                    if any(cells):
                        parts.append(" | ".join(cells))

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = clean_extracted_text(slide.notes_slide.notes_text_frame.text)
            if notes:
                parts.append(f"Speaker Notes: {notes}")

        combined = clean_extracted_text("\n\n".join(parts))
        if not combined:
            empty_slides += 1
            continue

        sections.append(
            ExtractedSection(
                text=combined,
                source_location=f"Slide {slide_num}",
                slide_number=slide_num,
                section_heading=title_text or f"Slide {slide_num}",
            )
        )

    if not sections:
        raise ExtractionError(f"PPTX '{file_path.name}' contains no extractable slide text.")

    return ExtractedDocument(
        file_type="pptx",
        sections=sections,
        slide_count=slide_count,
        diagnostics=ExtractionDiagnostics(
            extractor_name="python-pptx",
            total_chars=sum(len(s.text) for s in sections),
            section_count=len(sections),
            empty_units=empty_slides,
        ),
    )
