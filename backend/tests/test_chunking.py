"""Unit tests for deterministic structure-aware chunking engine."""

from __future__ import annotations

from localmind.chunking.engine import chunk_document
from localmind.chunking.models import ChunkingConfig
from localmind.extraction.models import ExtractedDocument, ExtractedSection, ExtractionDiagnostics


def test_chunking_determinism_overlap_and_boundary_preservation() -> None:
    p1 = (
        "Sentence one establishes the architecture baseline for LocalMind. "
        "Sentence two details SQLite WAL persistence and foreign key rules. "
        "Sentence three explains how exact cosine similarity runs in NumPy blocks. "
        "Sentence four finishes the first page summary cleanly."
    )
    p2 = (
        "Page two discusses Reciprocal Rank Fusion with constant k=60. "
        "It never merges text from page one into page two chunks."
    )
    extracted = ExtractedDocument(
        file_type="pdf",
        page_count=2,
        sections=[
            ExtractedSection(
                text=p1,
                source_location="Page 1",
                page_number=1,
                section_heading="Architecture",
            ),
            ExtractedSection(
                text=p2,
                source_location="Page 2",
                page_number=2,
                section_heading="Fusion",
            ),
        ],
        diagnostics=ExtractionDiagnostics(
            extractor_name="test", total_chars=len(p1) + len(p2), section_count=2
        ),
    )

    cfg = ChunkingConfig(chunk_size=150, chunk_overlap=45, min_chunk_chars=20)
    res1 = chunk_document(
        extracted=extracted,
        document_id="doc-1",
        collection_id="coll-1",
        filename="manual.pdf",
        config=cfg,
    )
    res2 = chunk_document(
        extracted=extracted,
        document_id="doc-1",
        collection_id="coll-1",
        filename="manual.pdf",
        config=cfg,
    )

    assert [c.id for c in res1.chunks] == [c.id for c in res2.chunks]
    assert [c.content_hash for c in res1.chunks] == [c.content_hash for c in res2.chunks]

    page1_chunks = [c for c in res1.chunks if c.page_number == 1]
    page2_chunks = [c for c in res1.chunks if c.page_number == 2]
    assert len(page1_chunks) >= 2
    assert len(page2_chunks) >= 1

    # Verify page boundary was strictly respected
    assert all("Reciprocal Rank Fusion" not in c.text for c in page1_chunks)
    assert all("Sentence one" not in c.text for c in page2_chunks)

    # Verify overlap exists between consecutive page-1 chunks
    assert (
        any(
            line in page1_chunks[1].text
            for line in page1_chunks[0].text.splitlines()
            if len(line) > 15
        )
        or page1_chunks[0].text[-30:] in page1_chunks[1].text
    )


def test_chunking_filters_empty_and_deduplicates_identical_chunks() -> None:
    repeated = "Repeated boilerplate notice across multiple slides for safety compliance."
    extracted = ExtractedDocument(
        file_type="pptx",
        slide_count=3,
        sections=[
            ExtractedSection(text="   \n\n  ", source_location="Slide 1", slide_number=1),
            ExtractedSection(text=repeated, source_location="Slide 2", slide_number=2),
            ExtractedSection(text=repeated, source_location="Slide 3", slide_number=3),
        ],
        diagnostics=ExtractionDiagnostics(
            extractor_name="test", total_chars=len(repeated) * 2, section_count=3
        ),
    )
    res = chunk_document(
        extracted=extracted,
        document_id="doc-2",
        collection_id="default",
        filename="deck.pptx",
        config=ChunkingConfig(chunk_size=300, chunk_overlap=50, min_chunk_chars=20),
    )
    assert len(res.chunks) == 1
    assert res.empty_chunks_filtered == 1
    assert res.duplicate_chunks_skipped == 1
    assert res.chunks[0].slide_number == 2
    assert res.chunks[0].filename == "deck.pptx"
    assert res.chunks[0].chunk_position == 0


def test_long_unpunctuated_document_splits_without_overflow() -> None:
    huge_text = " ".join(f"token{i}" for i in range(600))
    extracted = ExtractedDocument(
        file_type="txt",
        sections=[ExtractedSection(text=huge_text, source_location="Document Body")],
        diagnostics=ExtractionDiagnostics(
            extractor_name="test", total_chars=len(huge_text), section_count=1
        ),
    )
    res = chunk_document(
        extracted=extracted,
        document_id="doc-3",
        collection_id="default",
        filename="long.txt",
        config=ChunkingConfig(chunk_size=200, chunk_overlap=40, min_chunk_chars=20),
    )
    assert len(res.chunks) > 5
    assert all(len(c.text) <= 230 for c in res.chunks)
