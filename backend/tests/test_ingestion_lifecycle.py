"""Tests for full document ingestion lifecycle, deduplication, failure recovery, deletion, and persistence."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.conftest import make_pdf_bytes, make_scanned_pdf_bytes

from localmind.core.config import Settings
from localmind.core.errors import ExtractionError
from localmind.database.connection import DatabaseManager
from localmind.database.repositories import Repository
from localmind.embeddings.service import EmbeddingService
from localmind.ingestion.service import IngestionService
from localmind.retrieval.keyword_search import KeywordSearchEngine
from localmind.retrieval.vector_store import NumpyVectorStore


def test_ingestion_dedup_failure_isolation_and_complete_deletion(
    tmp_settings: Settings,
    db_repo: tuple[DatabaseManager, Repository],
) -> None:
    db, repo = db_repo
    emb = EmbeddingService(tmp_settings, repo)
    vec = NumpyVectorStore(tmp_settings.vectors_dir)
    kw = KeywordSearchEngine(db, repo)
    ing = IngestionService(settings=tmp_settings, repo=repo, embeddings=emb, vector_store=vec)

    pdf_bytes = make_pdf_bytes(["LocalMind stores vectors persistently on disk."])
    out1 = ing.ingest_bytes(filename="notes.pdf", content=pdf_bytes)
    assert out1.duplicate is False
    assert out1.document.status == "indexed"
    assert out1.chunks_created >= 1
    assert vec.count == out1.chunks_created

    # Duplicate upload detected cleanly
    out2 = ing.ingest_bytes(filename="notes_copy.pdf", content=pdf_bytes)
    assert out2.duplicate is True
    assert out2.document.id == out1.document.id
    assert vec.count == out1.chunks_created

    # Scanned PDF fails cleanly and is NEVER marked indexed
    with pytest.raises(ExtractionError):
        ing.ingest_bytes(filename="scan.pdf", content=make_scanned_pdf_bytes())
    failed_docs = repo.list_documents(status="failed")
    assert len(failed_docs) == 1
    assert failed_docs[0].chunk_count == 0

    # Delete valid document and verify purge from SQLite, FTS5, NumPy vector store, and disk
    stored_file = Path(out1.document.storage_path)
    assert stored_file.is_file()
    del_res = ing.delete_document(out1.document.id)
    assert del_res["file_deleted"] is True
    assert not stored_file.exists()
    assert vec.count == 0
    assert repo.list_chunks_by_document(out1.document.id) == []
    kw_hits, _ = kw.search("persistently", top_k=5)
    assert kw_hits == []


def test_directory_import_and_reindex_all(
    tmp_path: Path,
    tmp_settings: Settings,
    db_repo: tuple[DatabaseManager, Repository],
) -> None:
    _, repo = db_repo
    emb = EmbeddingService(tmp_settings, repo)
    vec = NumpyVectorStore(tmp_settings.vectors_dir)
    ing = IngestionService(settings=tmp_settings, repo=repo, embeddings=emb, vector_store=vec)

    src_dir = tmp_path / "import_src"
    src_dir.mkdir()
    (src_dir / "alpha.md").write_text("# Alpha\n\nAlpha engineering notes.", encoding="utf-8")
    (src_dir / "beta.txt").write_text("Beta technical specification.", encoding="utf-8")
    (src_dir / ".hidden.txt").write_text("Should be skipped", encoding="utf-8")

    summary = ing.import_directory(directory_path=str(src_dir), collection_id="default")
    assert summary["imported_count"] == 2
    assert summary["skipped_count"] >= 1
    assert vec.count >= 2

    reindexed = ing.reindex_all()
    assert reindexed["reindexed_count"] == 2
    assert reindexed["failed_count"] == 0
