"""Unit tests for SQLite FTS5 BM25 search, phrase/identifier queries, and Python BM25 fallback."""

from __future__ import annotations

from localmind.core.config import Settings
from localmind.database.connection import DatabaseManager
from localmind.database.repositories import ChunkRecord, Repository
from localmind.retrieval.keyword_search import KeywordSearchEngine


def _seed_keyword_docs(repo: Repository) -> None:
    repo.create_document(
        document_id="doc-k1",
        collection_id="default",
        filename="errors.md",
        normalized_filename="errors.md",
        file_type="markdown",
        file_size_bytes=200,
        sha256="hash-k1",
        storage_path="/tmp/fake1",
        status="indexed",
    )
    repo.create_document(
        document_id="doc-k2",
        collection_id="default",
        filename="backup.txt",
        normalized_filename="backup.txt",
        file_type="txt",
        file_size_bytes=200,
        sha256="hash-k2",
        storage_path="/tmp/fake2",
        status="indexed",
    )
    repo.replace_document_chunks(
        "doc-k1",
        [
            ChunkRecord(
                id="ck1",
                document_id="doc-k1",
                collection_id="default",
                filename="errors.md",
                source_location="Heading: Auth",
                page_number=None,
                slide_number=None,
                sheet_name=None,
                section_heading="Auth",
                chunk_position=0,
                text="Error ERR-AUTH-4019 triggers when token clock skew exceeds 45 seconds.",
                content_hash="ch1",
                char_count=71,
                metadata={},
                created_at="2026-01-01T00:00:00Z",
            )
        ],
    )
    repo.replace_document_chunks(
        "doc-k2",
        [
            ChunkRecord(
                id="ck2",
                document_id="doc-k2",
                collection_id="default",
                filename="backup.txt",
                source_location="Document Body",
                page_number=None,
                slide_number=None,
                sheet_name=None,
                section_heading=None,
                chunk_position=0,
                text='Run "exact checkpoint procedure" before archiving SQLite WAL logs.',
                content_hash="ch2",
                char_count=68,
                metadata={},
                created_at="2026-01-01T00:00:00Z",
            )
        ],
    )


def test_fts5_bm25_exact_phrase_identifier_and_fallback(
    tmp_settings: Settings,
    db_repo: tuple[DatabaseManager, Repository],
) -> None:
    del tmp_settings
    db, repo = db_repo
    _seed_keyword_docs(repo)

    fts_engine = KeywordSearchEngine(db, repo, force_fallback=False)
    assert fts_engine.using_fts5 is True

    # Identifier match
    id_hits, diag = fts_engine.search("ERR-AUTH-4019", top_k=5)
    assert diag["engine"] == "fts5_bm25"
    assert id_hits[0].chunk_id == "ck1"

    # Phrase match
    phrase_hits, _ = fts_engine.search('"exact checkpoint procedure"', top_k=5)
    assert phrase_hits[0].chunk_id == "ck2"

    # Document-specific filter
    doc_hits, _ = fts_engine.search("SQLite", top_k=5, document_ids=["doc-k1"])
    assert doc_hits == []

    # Tested non-FTS5 fallback produces equivalent relevant hits
    fallback_engine = KeywordSearchEngine(db, repo, force_fallback=True)
    assert fallback_engine.using_fts5 is False
    fb_hits, fb_diag = fallback_engine.search("ERR-AUTH-4019", top_k=5)
    assert fb_diag["engine"] == "python_bm25_fallback"
    assert fb_hits[0].chunk_id == "ck1"
    fb_phrase, _ = fallback_engine.search('"exact checkpoint procedure"', top_k=5)
    assert fb_phrase[0].chunk_id == "ck2"
