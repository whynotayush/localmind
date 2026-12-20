# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Document extractor dispatcher."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from localmind.core.errors import ValidationError
from localmind.extraction.docx_ext import extract_docx
from localmind.extraction.models import ExtractedDocument
from localmind.extraction.office import extract_pptx, extract_xlsx
from localmind.extraction.pdf import extract_pdf
from localmind.extraction.web_text import (
    extract_csv,
    extract_html,
    extract_json,
    extract_markdown,
    extract_txt,
)

ExtractorFn = Callable[[Path], ExtractedDocument]

EXTRACTOR_REGISTRY: dict[str, ExtractorFn] = {
    "pdf": extract_pdf,
    "docx": extract_docx,
    "txt": extract_txt,
    "markdown": extract_markdown,
    "html": extract_html,
    "csv": extract_csv,
    "xlsx": extract_xlsx,
    "pptx": extract_pptx,
    "json": extract_json,
}


def extract_document(file_path: Path, file_type: str) -> ExtractedDocument:
    """Dispatch extraction based on canonical file_type."""
    extractor = EXTRACTOR_REGISTRY.get(file_type)
    if extractor is None:
        raise ValidationError(f"No extractor registered for file type '{file_type}'.")
    return extractor(file_path)
