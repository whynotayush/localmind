# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""PDF extraction with page preservation and scanned-PDF detection."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from localmind.core.errors import ExtractionError
from localmind.extraction.cleaning import clean_extracted_text
from localmind.extraction.models import (
    ExtractedDocument,
    ExtractedSection,
    ExtractionDiagnostics,
)


def extract_pdf(file_path: Path) -> ExtractedDocument:
    """Extract per-page text from a PDF, detecting image-only/scanned PDFs."""
    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise ExtractionError(f"Failed to open PDF '{file_path.name}': {exc}") from exc

    if reader.is_encrypted:
        raise ExtractionError(
            f"PDF '{file_path.name}' is encrypted/password-protected and cannot be indexed."
        )

    page_count = len(reader.pages)
    if page_count == 0:
        raise ExtractionError(f"PDF '{file_path.name}' contains zero pages.")

    raw_pages: list[str] = []
    warnings: list[str] = []

    for page in reader.pages:
        try:
            raw_pages.append(page.extract_text() or "")
        except Exception as exc:
            warnings.append(f"pypdf page extraction warning: {exc}")
            raw_pages.append("")

    # Fall back to pdfplumber for pages where pypdf returned little/no text
    low_text_indices = [idx for idx, txt in enumerate(raw_pages) if len(txt.strip()) < 20]
    if low_text_indices:
        try:
            import pdfplumber

            with pdfplumber.open(str(file_path)) as plumber_pdf:
                for idx in low_text_indices:
                    if idx < len(plumber_pdf.pages):
                        alt = plumber_pdf.pages[idx].extract_text() or ""
                        if len(alt.strip()) > len(raw_pages[idx].strip()):
                            raw_pages[idx] = alt
        except Exception as exc:
            warnings.append(f"pdfplumber fallback warning: {exc}")

    sections: list[ExtractedSection] = []
    empty_pages = 0
    total_non_ws = 0

    for page_num, raw in enumerate(raw_pages, start=1):
        cleaned = clean_extracted_text(raw)
        non_ws = len("".join(cleaned.split()))
        total_non_ws += non_ws
        if non_ws == 0:
            empty_pages += 1
            continue
        sections.append(
            ExtractedSection(
                text=cleaned,
                source_location=f"Page {page_num}",
                page_number=page_num,
                section_heading=_infer_pdf_heading(cleaned),
            )
        )

    avg_chars_per_page = total_non_ws / max(page_count, 1)
    if not sections or (total_non_ws < 30 and avg_chars_per_page < 20):
        raise ExtractionError(
            f"PDF '{file_path.name}' appears to be a scanned or image-only document "
            f"({page_count} page(s), {total_non_ws} selectable characters extracted). "
            "OCR preprocessing (for example with Tesseract or OCRmyPDF) is required before indexing.",
            details={
                "is_scanned_pdf": True,
                "page_count": page_count,
                "extracted_non_ws_chars": total_non_ws,
            },
        )

    if empty_pages > 0:
        warnings.append(f"{empty_pages} of {page_count} page(s) contained no selectable text.")

    pdf_meta: dict[str, object] = {}
    if reader.metadata:
        for key in ("/Title", "/Author", "/Subject"):
            val = reader.metadata.get(key)
            if val:
                pdf_meta[key.lstrip("/").lower()] = str(val)

    total_chars = sum(len(s.text) for s in sections)
    return ExtractedDocument(
        file_type="pdf",
        sections=sections,
        page_count=page_count,
        metadata=pdf_meta,
        diagnostics=ExtractionDiagnostics(
            extractor_name="pypdf+pdfplumber",
            total_chars=total_chars,
            section_count=len(sections),
            empty_units=empty_pages,
            is_scanned_pdf=False,
            warnings=warnings,
        ),
    )


def _infer_pdf_heading(page_text: str) -> str | None:
    for line in page_text.splitlines():
        stripped = line.strip()
        if 3 <= len(stripped) <= 90 and not stripped.endswith("."):
            return stripped
        break
    return None
