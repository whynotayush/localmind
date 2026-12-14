"""Shared pytest fixtures creating synthetic multi-format test documents."""

from __future__ import annotations

import io
from pathlib import Path

import openpyxl
import pytest
from docx import Document as DocxDocument
from pptx import Presentation
from reportlab.pdfgen import canvas

from localmind.core.config import Settings
from localmind.database.connection import DatabaseManager
from localmind.database.migrations import run_migrations
from localmind.database.repositories import Repository


@pytest.fixture()
def tmp_settings(tmp_path: Path) -> Settings:
    """Return isolated Settings pointing to a temporary directory outside the repo."""
    cfg = Settings(
        data_dir=tmp_path / "localmind_data",
        embedding_provider="hash",
        llm_provider="mock",
        chunk_size=450,
        chunk_overlap=80,
        min_chunk_chars=25,
    )
    cfg.ensure_directories()
    return cfg


@pytest.fixture()
def db_repo(tmp_settings: Settings) -> tuple[DatabaseManager, Repository]:
    db = DatabaseManager(tmp_settings.db_path)
    run_migrations(db)
    return db, Repository(db)


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Generate a synthetic multi-page searchable PDF in memory."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for page_text in pages:
        y = 760
        for line in page_text.splitlines():
            c.drawString(60, y, line)
            y -= 18
        c.showPage()
    c.save()
    return buf.getvalue()


def make_scanned_pdf_bytes() -> bytes:
    """Generate a PDF containing graphics/blank pages with zero selectable text."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.rect(50, 50, 400, 500, stroke=1, fill=0)
    c.showPage()
    c.save()
    return buf.getvalue()


def make_docx_bytes(
    sections: list[tuple[str, str]], table_rows: list[list[str]] | None = None
) -> bytes:
    """Generate a synthetic DOCX document with headings, paragraphs, and optional table."""
    doc = DocxDocument()
    for heading, body in sections:
        doc.add_heading(heading, level=1)
        doc.add_paragraph(body)
    if table_rows:
        tbl = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                tbl.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def make_xlsx_bytes(sheets: dict[str, list[list[object]]]) -> bytes:
    """Generate a synthetic XLSX workbook with multiple sheets."""
    wb = openpyxl.Workbook()
    first = True
    for name, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(title=name)
        assert ws is not None
        ws.title = name
        first = False
        for row in rows:
            ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def make_pptx_bytes(slides: list[tuple[str, str, str | None]]) -> bytes:
    """Generate a synthetic PPTX presentation with titles, body text, and speaker notes."""
    prs = Presentation()
    layout = prs.slide_layouts[1]
    for title, body, notes in slides:
        slide = prs.slides.add_slide(layout)
        if slide.shapes.title:
            slide.shapes.title.text = title
        slide.placeholders[1].text = body
        if notes:
            slide.notes_slide.notes_text_frame.text = notes
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()
