# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Chunking data models and configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ChunkingConfig:
    """Deterministic configuration for structure-aware chunking."""

    chunk_size: int = 750
    chunk_overlap: int = 120
    min_chunk_chars: int = 40
    deduplicate: bool = True

    def __post_init__(self) -> None:
        if self.chunk_size < 100:
            raise ValueError("chunk_size must be at least 100 characters.")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be >= 0.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")
        if self.min_chunk_chars < 1:
            raise ValueError("min_chunk_chars must be >= 1.")


@dataclass(slots=True)
class DocumentChunk:
    """A single indexed chunk with full source provenance."""

    id: str
    document_id: str
    collection_id: str
    filename: str
    source_location: str
    page_number: int | None
    slide_number: int | None
    sheet_name: str | None
    section_heading: str | None
    chunk_position: int
    text: str
    content_hash: str
    char_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ChunkingResult:
    """Result returned by the chunking engine."""

    chunks: list[DocumentChunk]
    duplicate_chunks_skipped: int
    empty_chunks_filtered: int
