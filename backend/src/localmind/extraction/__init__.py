# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Document extraction and text normalization package."""

from localmind.extraction.base import EXTRACTOR_REGISTRY, extract_document
from localmind.extraction.cleaning import clean_extracted_text
from localmind.extraction.models import (
    ExtractedDocument,
    ExtractedSection,
    ExtractionDiagnostics,
)

__all__ = [
    "EXTRACTOR_REGISTRY",
    "ExtractedDocument",
    "ExtractedSection",
    "ExtractionDiagnostics",
    "clean_extracted_text",
    "extract_document",
]
