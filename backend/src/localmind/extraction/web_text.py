# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Extractors for TXT, Markdown, HTML, CSV, and JSON files."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from localmind.core.errors import ExtractionError
from localmind.extraction.cleaning import clean_extracted_text
from localmind.extraction.models import (
    ExtractedDocument,
    ExtractedSection,
    ExtractionDiagnostics,
)

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


def _read_text_file(file_path: Path) -> str:
    raw = file_path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ExtractionError(f"Could not decode text file '{file_path.name}'.")


def extract_txt(file_path: Path) -> ExtractedDocument:
    """Extract clean text sections from a plain text file."""
    text = clean_extracted_text(_read_text_file(file_path))
    if not text:
        raise ExtractionError(f"Text file '{file_path.name}' contains no content.")
    sections = [
        ExtractedSection(
            text=text,
            source_location="Document Body",
            section_heading=file_path.stem,
        )
    ]
    return ExtractedDocument(
        file_type="txt",
        sections=sections,
        diagnostics=ExtractionDiagnostics(
            extractor_name="plain-text",
            total_chars=len(text),
            section_count=1,
        ),
    )


def extract_markdown(file_path: Path) -> ExtractedDocument:
    """Extract heading-aware sections from a Markdown document."""
    raw = _read_text_file(file_path)
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    sections: list[ExtractedSection] = []
    heading_stack: list[tuple[int, str]] = []
    current_heading: str | None = None
    buffer: list[str] = []
    in_code_fence = False

    def flush() -> None:
        if not buffer:
            return
        body = clean_extracted_text("\n".join(buffer))
        buffer.clear()
        if not body:
            return
        location = f"Heading: {current_heading}" if current_heading else "Document Intro"
        sections.append(
            ExtractedSection(
                text=body,
                source_location=location,
                section_heading=current_heading,
            )
        )

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code_fence = not in_code_fence
            buffer.append(line)
            continue

        if not in_code_fence:
            match = _MD_HEADING_RE.match(stripped)
            if match:
                flush()
                level = len(match.group(1))
                title = clean_extracted_text(match.group(2))
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                current_heading = " > ".join(item[1] for item in heading_stack)
                buffer.append(title)
                continue

        buffer.append(line)

    flush()

    if not sections:
        raise ExtractionError(f"Markdown file '{file_path.name}' contains no extractable content.")

    return ExtractedDocument(
        file_type="markdown",
        sections=sections,
        diagnostics=ExtractionDiagnostics(
            extractor_name="markdown-heading-parser",
            total_chars=sum(len(s.text) for s in sections),
            section_count=len(sections),
        ),
    )


def extract_html(file_path: Path) -> ExtractedDocument:
    """Extract clean readable text and heading structure from HTML."""
    raw = _read_text_file(file_path)
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    title = clean_extracted_text(soup.title.get_text(" ", strip=True)) if soup.title else None
    root = soup.body if soup.body is not None else soup

    sections: list[ExtractedSection] = []
    current_heading = title
    buffer: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        text = clean_extracted_text("\n\n".join(buffer))
        buffer.clear()
        if not text:
            return
        loc = f"Section: {current_heading}" if current_heading else "HTML Body"
        sections.append(
            ExtractedSection(
                text=text,
                source_location=loc,
                section_heading=current_heading,
            )
        )

    block_tags = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "pre", "tr"}
    elements = root.find_all(block_tags)
    if not elements:
        fallback_text = clean_extracted_text(root.get_text("\n", strip=True))
        if fallback_text:
            sections.append(
                ExtractedSection(
                    text=fallback_text,
                    source_location="HTML Body",
                    section_heading=title,
                )
            )
    else:
        for el in elements:
            name = (el.name or "").lower()
            txt = clean_extracted_text(el.get_text(" ", strip=True))
            if not txt:
                continue
            if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                flush()
                current_heading = txt[:160]
                buffer.append(txt)
            elif name == "tr":
                cells = [
                    clean_extracted_text(td.get_text(" ", strip=True))
                    for td in el.find_all(["th", "td"])
                ]
                if any(cells):
                    buffer.append(" | ".join(cells))
            else:
                buffer.append(txt)
        flush()

    if not sections:
        raise ExtractionError(f"HTML file '{file_path.name}' contains no readable text.")

    meta: dict[str, object] = {}
    if title:
        meta["title"] = title

    return ExtractedDocument(
        file_type="html",
        sections=sections,
        metadata=meta,
        diagnostics=ExtractionDiagnostics(
            extractor_name="beautifulsoup4",
            total_chars=sum(len(s.text) for s in sections),
            section_count=len(sections),
        ),
    )


def extract_csv(file_path: Path, *, rows_per_section: int = 30) -> ExtractedDocument:
    """Extract CSV rows with column header association."""
    raw = _read_text_file(file_path)
    sample = raw[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel

    reader = csv.reader(io.StringIO(raw), dialect)
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        raise ExtractionError(f"CSV file '{file_path.name}' contains no rows.")

    headers = [clean_extracted_text(col) or f"col_{i + 1}" for i, col in enumerate(rows[0])]
    data_rows = rows[1:]
    if not data_rows:
        # Header-only CSV
        text = "Headers: " + " | ".join(headers)
        return ExtractedDocument(
            file_type="csv",
            sections=[
                ExtractedSection(
                    text=text,
                    source_location="CSV Header",
                    section_heading=file_path.stem,
                )
            ],
            metadata={"headers": headers, "row_count": 0},
            diagnostics=ExtractionDiagnostics(
                extractor_name="csv-reader",
                total_chars=len(text),
                section_count=1,
            ),
        )

    sections: list[ExtractedSection] = []
    for start in range(0, len(data_rows), rows_per_section):
        batch = data_rows[start : start + rows_per_section]
        lines = ["Headers: " + " | ".join(headers)]
        for offset, row in enumerate(batch, start=start + 1):
            pairs = [
                f"{headers[i] if i < len(headers) else f'col_{i + 1}'}={clean_extracted_text(val)}"
                for i, val in enumerate(row)
                if val.strip()
            ]
            if pairs:
                lines.append(f"Row {offset}: " + "; ".join(pairs))
        end_row = start + len(batch)
        sections.append(
            ExtractedSection(
                text="\n".join(lines),
                source_location=f"CSV rows {start + 1}-{end_row}",
                section_heading=file_path.stem,
            )
        )

    return ExtractedDocument(
        file_type="csv",
        sections=sections,
        metadata={"headers": headers, "row_count": len(data_rows)},
        diagnostics=ExtractionDiagnostics(
            extractor_name="csv-reader",
            total_chars=sum(len(s.text) for s in sections),
            section_count=len(sections),
        ),
    )


def extract_json(file_path: Path) -> ExtractedDocument:
    """Extract structured searchable text from JSON while preserving key paths."""
    raw = _read_text_file(file_path)
    try:
        parsed: Any = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ExtractionError(f"Invalid JSON in '{file_path.name}': {exc}") from exc

    sections: list[ExtractedSection] = []
    if isinstance(parsed, dict):
        for key, value in parsed.items():
            lines = _flatten_json(value, prefix=str(key))
            body = clean_extracted_text("\n".join(lines))
            if body:
                sections.append(
                    ExtractedSection(
                        text=body,
                        source_location=f"JSON key '{key}'",
                        section_heading=str(key),
                    )
                )
    elif isinstance(parsed, list):
        for idx, item in enumerate(parsed):
            lines = _flatten_json(item, prefix=f"[{idx}]")
            body = clean_extracted_text("\n".join(lines))
            if body:
                sections.append(
                    ExtractedSection(
                        text=body,
                        source_location=f"JSON item [{idx}]",
                        section_heading=f"Item {idx}",
                    )
                )
    else:
        text = clean_extracted_text(str(parsed))
        if text:
            sections.append(
                ExtractedSection(
                    text=text,
                    source_location="JSON root",
                    section_heading="root",
                )
            )

    if not sections:
        raise ExtractionError(f"JSON file '{file_path.name}' contains no indexable values.")

    return ExtractedDocument(
        file_type="json",
        sections=sections,
        diagnostics=ExtractionDiagnostics(
            extractor_name="json-flattener",
            total_chars=sum(len(s.text) for s in sections),
            section_count=len(sections),
        ),
    )


def _flatten_json(obj: Any, *, prefix: str) -> list[str]:
    lines: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            lines.extend(_flatten_json(v, prefix=f"{prefix}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            lines.extend(_flatten_json(item, prefix=f"{prefix}[{idx}]"))
    elif obj is not None:
        val = str(obj).strip()
        if val:
            lines.append(f"{prefix}: {val}")
    return lines
