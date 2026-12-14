"""Tests for multi-format document extraction, metadata preservation, and scanned PDF detection."""

from __future__ import annotations

from pathlib import Path

import pytest

from localmind.core.errors import ExtractionError
from localmind.extraction.base import extract_document
from tests.conftest import (
    make_docx_bytes,
    make_pdf_bytes,
    make_pptx_bytes,
    make_scanned_pdf_bytes,
    make_xlsx_bytes,
)


def test_pdf_extraction_preserves_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "physics.pdf"
    pdf_path.write_bytes(
        make_pdf_bytes(
            [
                "Chapter 1 Kinematics\nVelocity equals displacement over time.",
                "Chapter 2 Thermodynamics\nEntropy increases in an isolated system.",
            ]
        )
    )
    doc = extract_document(pdf_path, "pdf")
    assert doc.file_type == "pdf"
    assert doc.page_count == 2
    assert len(doc.sections) == 2
    assert doc.sections[0].page_number == 1
    assert "displacement over time" in doc.sections[0].text
    assert doc.sections[1].page_number == 2
    assert "Entropy increases" in doc.sections[1].text


def test_scanned_pdf_raises_ocr_explanation(tmp_path: Path) -> None:
    pdf_path = tmp_path / "scanned.pdf"
    pdf_path.write_bytes(make_scanned_pdf_bytes())
    with pytest.raises(ExtractionError) as exc_info:
        extract_document(pdf_path, "pdf")
    assert "OCR" in exc_info.value.message
    assert exc_info.value.details.get("is_scanned_pdf") is True


def test_docx_extraction_preserves_headings_and_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "architecture.docx"
    docx_path.write_bytes(
        make_docx_bytes(
            [
                ("Storage Layer", "SQLite stores document metadata and FTS5 keyword tokens."),
                ("Vector Layer", "NumPy performs exact cosine similarity over normalized vectors."),
            ],
            table_rows=[["Component", "Target"], ["RAM", "8 GB"]],
        )
    )
    doc = extract_document(docx_path, "docx")
    assert len(doc.sections) == 2
    assert doc.sections[0].section_heading == "Storage Layer"
    assert "SQLite stores" in doc.sections[0].text
    assert "RAM | 8 GB" in doc.sections[1].text


def test_xlsx_and_pptx_preserve_sheets_and_slides(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "metrics.xlsx"
    xlsx_path.write_bytes(
        make_xlsx_bytes(
            {
                "Latency": [["Mode", "P95_ms"], ["Hybrid", 4.2]],
                "Hardware": [["RAM_GB", "CPU"], [8, "Core i5"]],
            }
        )
    )
    xlsx_doc = extract_document(xlsx_path, "xlsx")
    assert xlsx_doc.sheet_count == 2
    assert xlsx_doc.sections[0].sheet_name == "Latency"
    assert "Hybrid" in xlsx_doc.sections[0].text
    assert xlsx_doc.sections[1].sheet_name == "Hardware"

    pptx_path = tmp_path / "roadmap.pptx"
    pptx_path.write_bytes(
        make_pptx_bytes(
            [
                ("Q1 Launch", "Ship local RAG core", "Mention zero telemetry"),
                ("Q2 Scale", "Add mmap vector blocks", None),
            ]
        )
    )
    pptx_doc = extract_document(pptx_path, "pptx")
    assert pptx_doc.slide_count == 2
    assert pptx_doc.sections[0].slide_number == 1
    assert "Mention zero telemetry" in pptx_doc.sections[0].text
    assert pptx_doc.sections[1].slide_number == 2


def test_markdown_html_csv_json_txt_extraction(tmp_path: Path) -> None:
    md_file = tmp_path / "guide.md"
    md_file.write_text(
        "# Top\n\nIntro paragraph.\n\n## Details\n\nSpecific rule.", encoding="utf-8"
    )
    md_doc = extract_document(md_file, "markdown")
    assert md_doc.sections[1].section_heading == "Top > Details"

    html_file = tmp_path / "page.html"
    html_file.write_text(
        "<html><head><title>Spec</title><script>alert(1)</script></head>"
        "<body><h1>Overview</h1><p>Local-first retrieval.</p></body></html>",
        encoding="utf-8",
    )
    html_doc = extract_document(html_file, "html")
    assert "alert(1)" not in html_doc.sections[0].text
    assert "Local-first retrieval." in html_doc.sections[0].text

    csv_file = tmp_path / "data.csv"
    csv_file.write_text("id,name\n1,LocalMind\n2,SQLite\n", encoding="utf-8")
    csv_doc = extract_document(csv_file, "csv")
    assert "name=LocalMind" in csv_doc.sections[0].text

    json_file = tmp_path / "config.json"
    json_file.write_text('{"engine": {"name": "LocalMind", "port": 8000}}', encoding="utf-8")
    json_doc = extract_document(json_file, "json")
    assert "engine.name: LocalMind" in json_doc.sections[0].text

    txt_file = tmp_path / "note.txt"
    txt_file.write_text("Plain text research note.", encoding="utf-8")
    txt_doc = extract_document(txt_file, "txt")
    assert txt_doc.sections[0].text == "Plain text research note."
