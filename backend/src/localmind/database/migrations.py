# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Idempotent SQLite schema migrations and interrupted-job recovery."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

from localmind.database.connection import DatabaseManager

CURRENT_SCHEMA_VERSION = 1


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def run_migrations(db: DatabaseManager) -> dict[str, object]:
    """Apply pending SQLite migrations and ensure FTS5 table state matches availability."""
    fts5_available = db.check_fts5_available()
    with db.session(write=True) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            );
            """
        )
        applied_rows = conn.execute("SELECT version FROM schema_migrations;").fetchall()
        applied = {int(row["version"]) for row in applied_rows}

        if 1 not in applied:
            _apply_v1(conn, fts5_available=fts5_available)
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?);",
                (1, utc_now_iso()),
            )
        elif fts5_available:
            # Ensure FTS5 virtual table exists if database moved to an FTS5-enabled build
            _ensure_fts5_table(conn)

        # Ensure a default collection always exists
        now = utc_now_iso()
        conn.execute(
            """
            INSERT OR IGNORE INTO collections (id, name, description, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?);
            """,
            (
                "default",
                "General",
                "Default local knowledge collection",
                now,
                now,
            ),
        )

    return {"schema_version": CURRENT_SCHEMA_VERSION, "fts5_available": fts5_available}


def recover_interrupted_jobs(db: DatabaseManager) -> int:
    """Mark unfinished indexing jobs and processing documents after unexpected restart."""
    now = utc_now_iso()
    with db.session(write=True) as conn:
        job_cur = conn.execute(
            """
            UPDATE indexing_jobs
            SET status = 'interrupted',
                error_message = 'Indexing interrupted before completion; run Reindex to recover.',
                updated_at = ?,
                finished_at = ?
            WHERE status IN ('queued', 'running');
            """,
            (now, now),
        )
        conn.execute(
            """
            UPDATE documents
            SET status = 'failed',
                error_message = 'Indexing interrupted before completion; click Reindex to retry.',
                updated_at = ?
            WHERE status IN ('queued', 'processing');
            """,
            (now,),
        )
        return int(job_cur.rowcount)


def _ensure_fts5_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            chunk_id UNINDEXED,
            document_id UNINDEXED,
            collection_id UNINDEXED,
            filename,
            section_heading,
            text,
            tokenize = 'unicode61 remove_diacritics 2'
        );
        """
    )


def _apply_v1(conn: sqlite3.Connection, *, fts5_available: bool) -> None:
    ddl_statements = [
        """
        CREATE TABLE IF NOT EXISTS collections (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            description TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
            filename TEXT NOT NULL,
            normalized_filename TEXT NOT NULL,
            file_type TEXT NOT NULL,
            file_size_bytes INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            storage_path TEXT NOT NULL,
            status TEXT NOT NULL,
            error_message TEXT,
            page_count INTEGER,
            slide_count INTEGER,
            sheet_count INTEGER,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            indexed_at TEXT,
            UNIQUE(collection_id, sha256)
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_documents_collection ON documents(collection_id);",
        "CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256);",
        "CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);",
        "CREATE INDEX IF NOT EXISTS idx_documents_file_type ON documents(file_type);",
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
            filename TEXT NOT NULL,
            source_location TEXT NOT NULL,
            page_number INTEGER,
            slide_number INTEGER,
            sheet_name TEXT,
            section_heading TEXT,
            chunk_position INTEGER NOT NULL,
            text TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            char_count INTEGER NOT NULL,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);",
        "CREATE INDEX IF NOT EXISTS idx_chunks_collection ON chunks(collection_id);",
        "CREATE INDEX IF NOT EXISTS idx_chunks_content_hash ON chunks(content_hash);",
        """
        CREATE TABLE IF NOT EXISTS embedding_metadata (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            provider TEXT NOT NULL,
            model_name TEXT NOT NULL,
            dimension INTEGER NOT NULL,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS embedding_cache (
            cache_key TEXT PRIMARY KEY,
            model_name TEXT NOT NULL,
            dimension INTEGER NOT NULL,
            vector_blob BLOB NOT NULL,
            created_at TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_embedding_cache_model ON embedding_cache(model_name);",
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            collection_id TEXT REFERENCES collections(id) ON DELETE SET NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            citations_json TEXT NOT NULL DEFAULT '[]',
            diagnostics_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id);",
        """
        CREATE TABLE IF NOT EXISTS indexing_jobs (
            id TEXT PRIMARY KEY,
            document_id TEXT REFERENCES documents(id) ON DELETE CASCADE,
            collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
            job_type TEXT NOT NULL,
            status TEXT NOT NULL,
            total_steps INTEGER NOT NULL DEFAULT 0,
            completed_steps INTEGER NOT NULL DEFAULT 0,
            message TEXT NOT NULL DEFAULT '',
            error_message TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            finished_at TEXT
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_jobs_collection ON indexing_jobs(collection_id);",
        "CREATE INDEX IF NOT EXISTS idx_jobs_status ON indexing_jobs(status);",
        """
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """,
    ]
    for stmt in ddl_statements:
        conn.execute(stmt)
    if fts5_available:
        _ensure_fts5_table(conn)
