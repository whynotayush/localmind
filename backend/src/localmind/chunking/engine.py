# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Deterministic structure-aware chunking engine."""

from __future__ import annotations

import hashlib
import re
import uuid

from localmind.chunking.models import ChunkingConfig, ChunkingResult, DocumentChunk
from localmind.extraction.models import ExtractedDocument, ExtractedSection

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_LOCALMIND_CHUNK_NS = uuid.UUID("9c8b4e38-4b75-47d6-93c0-3c46c19f53d1")


def compute_content_hash(text: str) -> str:
    """Return deterministic SHA-256 hex digest of normalized chunk text."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def make_chunk_id(document_id: str, chunk_position: int, content_hash: str) -> str:
    """Generate deterministic chunk ID from document ID, position, and content hash."""
    seed = f"{document_id}:{chunk_position}:{content_hash}"
    return str(uuid.uuid5(_LOCALMIND_CHUNK_NS, seed))


def chunk_document(
    *,
    extracted: ExtractedDocument,
    document_id: str,
    collection_id: str,
    filename: str,
    config: ChunkingConfig,
) -> ChunkingResult:
    """Split an extracted document into deterministic, boundary-preserving chunks."""
    chunks: list[DocumentChunk] = []
    seen_hashes: set[str] = set()
    duplicates_skipped = 0
    empty_filtered = 0
    position = 0

    for section in extracted.sections:
        raw_pieces = _chunk_section_text(section.text, config=config)
        if not raw_pieces:
            empty_filtered += 1
            continue

        # Preserve short standalone sections (e.g. concise slide or short note)
        # while still filtering trivial noise under 10 chars when other content exists.
        for piece in raw_pieces:
            cleaned = piece.strip()
            if not cleaned:
                empty_filtered += 1
                continue
            if len(cleaned) < config.min_chunk_chars and len(raw_pieces) > 1:
                empty_filtered += 1
                continue
            if len(cleaned) < 10 and len(extracted.sections) > 1:
                empty_filtered += 1
                continue

            content_hash = compute_content_hash(cleaned)
            if config.deduplicate and content_hash in seen_hashes:
                duplicates_skipped += 1
                continue
            seen_hashes.add(content_hash)

            chunk_id = make_chunk_id(document_id, position, content_hash)
            inherited_meta = dict(extracted.metadata)
            inherited_meta.update(section.metadata)
            inherited_meta["file_type"] = extracted.file_type

            chunks.append(
                DocumentChunk(
                    id=chunk_id,
                    document_id=document_id,
                    collection_id=collection_id,
                    filename=filename,
                    source_location=section.source_location,
                    page_number=section.page_number,
                    slide_number=section.slide_number,
                    sheet_name=section.sheet_name,
                    section_heading=section.section_heading,
                    chunk_position=position,
                    text=cleaned,
                    content_hash=content_hash,
                    char_count=len(cleaned),
                    metadata=inherited_meta,
                )
            )
            position += 1

    return ChunkingResult(
        chunks=chunks,
        duplicate_chunks_skipped=duplicates_skipped,
        empty_chunks_filtered=empty_filtered,
    )


def _chunk_section_text(text: str, *, config: ChunkingConfig) -> list[str]:
    """Split a single section while respecting paragraph -> sentence -> word hierarchy."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= config.chunk_size:
        return [stripped]

    units = _split_to_atomic_units(stripped, max_chars=config.chunk_size)
    if not units:
        return []

    results: list[str] = []
    current_units: list[str] = []
    current_len = 0

    for unit in units:
        unit_len = len(unit)
        separator_len = 1 if current_units else 0

        if current_units and current_len + separator_len + unit_len > config.chunk_size:
            emitted = _join_units(current_units)
            results.append(emitted)

            # Build overlap prefix from the tail of current_units
            overlap_units: list[str] = []
            overlap_len = 0
            if config.chunk_overlap > 0:
                for tail_unit in reversed(current_units):
                    added = len(tail_unit) + (1 if overlap_units else 0)
                    if overlap_len + added > config.chunk_overlap:
                        break
                    overlap_units.insert(0, tail_unit)
                    overlap_len += added

                # If even the last unit alone exceeded chunk_overlap, slice on word boundary
                if not overlap_units:
                    tail_slice = _tail_word_slice(emitted, max_chars=config.chunk_overlap)
                    if tail_slice:
                        overlap_units = [tail_slice]

                # Ensure forward progress even if overlap + new unit > chunk_size
                while overlap_units and (
                    sum(len(u) for u in overlap_units)
                    + max(0, len(overlap_units) - 1)
                    + 1
                    + unit_len
                    > config.chunk_size
                ):
                    overlap_units.pop(0)

            current_units = [*overlap_units, unit]
            current_len = sum(len(u) for u in current_units) + max(0, len(current_units) - 1)
        else:
            current_units.append(unit)
            current_len += separator_len + unit_len

    if current_units:
        tail = _join_units(current_units)
        # Merge small trailing chunk into previous if it fits cleanly within 15% slack
        if (
            results
            and len(tail) < config.min_chunk_chars
            and len(results[-1]) + 1 + len(tail) <= int(config.chunk_size * 1.15)
        ):
            results[-1] = f"{results[-1]}\n{tail}"
        else:
            results.append(tail)

    return results


def _split_to_atomic_units(text: str, *, max_chars: int) -> list[str]:
    """Break text into paragraphs, oversized paragraphs into sentences, and oversized sentences by words."""
    units: list[str] = []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]

    for para in paragraphs:
        if len(para) <= max_chars:
            units.append(para)
            continue

        # Try line/sentence splitting
        lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        for line in lines:
            if len(line) <= max_chars:
                units.append(line)
                continue
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(line) if s.strip()]
            for sentence in sentences:
                if len(sentence) <= max_chars:
                    units.append(sentence)
                else:
                    units.extend(_split_by_words(sentence, max_chars=max_chars))
    return units


def _split_by_words(text: str, *, max_chars: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    parts: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for word in words:
        if len(word) > max_chars:
            if buf:
                parts.append(" ".join(buf))
                buf = []
                buf_len = 0
            for start in range(0, len(word), max_chars):
                parts.append(word[start : start + max_chars])
            continue

        add_len = len(word) + (1 if buf else 0)
        if buf and buf_len + add_len > max_chars:
            parts.append(" ".join(buf))
            buf = [word]
            buf_len = len(word)
        else:
            buf.append(word)
            buf_len += add_len

    if buf:
        parts.append(" ".join(buf))
    return parts


def _join_units(units: list[str]) -> str:
    return "\n".join(u for u in units if u).strip()


def _tail_word_slice(text: str, *, max_chars: int) -> str:
    """Return a clean word-aligned tail snippet of at most max_chars."""
    if max_chars <= 0 or not text:
        return ""
    if len(text) <= max_chars:
        return text
    raw_tail = text[-max_chars:]
    if " " in raw_tail:
        trimmed = raw_tail.split(" ", 1)[1].strip()
        if trimmed:
            return trimmed
    return raw_tail.strip()


def preview_chunk_section(section: ExtractedSection, config: ChunkingConfig) -> list[str]:
    """Helper to chunk a single ExtractedSection for testing and diagnostics."""
    return _chunk_section_text(section.text, config=config)
