# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Parameterized SQLite repositories for LocalMind entities."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from localmind.core.errors import ConflictError, NotFoundError
from localmind.database.connection import DatabaseManager
from localmind.database.migrations import utc_now_iso


@dataclass(slots=True)
class CollectionRecord:
    id: str
    name: str
    description: str
    created_at: str
    updated_at: str
    document_count: int = 0
    chunk_count: int = 0


@dataclass(slots=True)
class DocumentRecord:
    id: str
    collection_id: str
    filename: str
    normalized_filename: str
    file_type: str
    file_size_bytes: int
    sha256: str
    storage_path: str
    status: str
    error_message: str | None
    page_count: int | None
    slide_count: int | None
    sheet_count: int | None
    chunk_count: int
    metadata: dict[str, Any]
    created_at: str
    updated_at: str
    indexed_at: str | None


@dataclass(slots=True)
class ChunkRecord:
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
    metadata: dict[str, Any]
    created_at: str


@dataclass(slots=True)
class EmbeddingMetaRecord:
    provider: str
    model_name: str
    dimension: int
    chunk_count: int
    updated_at: str


@dataclass(slots=True)
class ConversationRecord:
    id: str
    title: str
    collection_id: str | None
    created_at: str
    updated_at: str


@dataclass(slots=True)
class MessageRecord:
    id: str
    conversation_id: str
    role: str
    content: str
    citations: list[dict[str, Any]]
    diagnostics: dict[str, Any]
    created_at: str


@dataclass(slots=True)
class IndexingJobRecord:
    id: str
    document_id: str | None
    collection_id: str
    job_type: str
    status: str
    total_steps: int
    completed_steps: int
    message: str
    error_message: str | None
    created_at: str
    updated_at: str
    finished_at: str | None


def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
    return DocumentRecord(
        id=str(row["id"]),
        collection_id=str(row["collection_id"]),
        filename=str(row["filename"]),
        normalized_filename=str(row["normalized_filename"]),
        file_type=str(row["file_type"]),
        file_size_bytes=int(row["file_size_bytes"]),
        sha256=str(row["sha256"]),
        storage_path=str(row["storage_path"]),
        status=str(row["status"]),
        error_message=row["error_message"],
        page_count=row["page_count"],
        slide_count=row["slide_count"],
        sheet_count=row["sheet_count"],
        chunk_count=int(row["chunk_count"]),
        metadata=json.loads(row["metadata_json"] or "{}"),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        indexed_at=row["indexed_at"],
    )


def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
    return ChunkRecord(
        id=str(row["id"]),
        document_id=str(row["document_id"]),
        collection_id=str(row["collection_id"]),
        filename=str(row["filename"]),
        source_location=str(row["source_location"]),
        page_number=row["page_number"],
        slide_number=row["slide_number"],
        sheet_name=row["sheet_name"],
        section_heading=row["section_heading"],
        chunk_position=int(row["chunk_position"]),
        text=str(row["text"]),
        content_hash=str(row["content_hash"]),
        char_count=int(row["char_count"]),
        metadata=json.loads(row["metadata_json"] or "{}"),
        created_at=str(row["created_at"]),
    )


class Repository:
    """Data access layer for LocalMind SQLite tables."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Collections
    # ------------------------------------------------------------------
    def list_collections(self) -> list[CollectionRecord]:
        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT c.*,
                       COUNT(DISTINCT d.id) AS document_count,
                       COALESCE(SUM(d.chunk_count), 0) AS chunk_count
                FROM collections c
                LEFT JOIN documents d ON d.collection_id = c.id
                GROUP BY c.id
                ORDER BY CASE WHEN c.id = 'default' THEN 0 ELSE 1 END, c.name COLLATE NOCASE;
                """
            ).fetchall()
            return [
                CollectionRecord(
                    id=str(r["id"]),
                    name=str(r["name"]),
                    description=str(r["description"]),
                    created_at=str(r["created_at"]),
                    updated_at=str(r["updated_at"]),
                    document_count=int(r["document_count"]),
                    chunk_count=int(r["chunk_count"]),
                )
                for r in rows
            ]

    def get_collection(self, collection_id: str) -> CollectionRecord:
        with self.db.session() as conn:
            row = conn.execute(
                """
                SELECT c.*,
                       COUNT(DISTINCT d.id) AS document_count,
                       COALESCE(SUM(d.chunk_count), 0) AS chunk_count
                FROM collections c
                LEFT JOIN documents d ON d.collection_id = c.id
                WHERE c.id = ?
                GROUP BY c.id;
                """,
                (collection_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Collection '{collection_id}' not found.")
            return CollectionRecord(
                id=str(row["id"]),
                name=str(row["name"]),
                description=str(row["description"]),
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
                document_count=int(row["document_count"]),
                chunk_count=int(row["chunk_count"]),
            )

    def create_collection(
        self, collection_id: str, name: str, description: str = ""
    ) -> CollectionRecord:
        now = utc_now_iso()
        try:
            with self.db.session(write=True) as conn:
                conn.execute(
                    """
                    INSERT INTO collections (id, name, description, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (collection_id, name.strip(), description.strip(), now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise ConflictError(f"Collection '{name}' already exists.") from exc
        return self.get_collection(collection_id)

    def delete_collection(self, collection_id: str) -> list[DocumentRecord]:
        if collection_id == "default":
            raise ConflictError("Cannot delete the default collection.")
        docs = self.list_documents(collection_id=collection_id)
        fts_enabled = self.db.check_fts5_available()
        with self.db.session(write=True) as conn:
            row = conn.execute(
                "SELECT id FROM collections WHERE id = ?;", (collection_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Collection '{collection_id}' not found.")
            if fts_enabled:
                conn.execute("DELETE FROM chunks_fts WHERE collection_id = ?;", (collection_id,))
            conn.execute("DELETE FROM collections WHERE id = ?;", (collection_id,))
        return docs

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------
    def find_document_by_hash(self, collection_id: str, sha256: str) -> DocumentRecord | None:
        with self.db.session() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE collection_id = ? AND sha256 = ?;",
                (collection_id, sha256),
            ).fetchone()
            return _row_to_document(row) if row is not None else None

    def get_document(self, document_id: str) -> DocumentRecord:
        with self.db.session() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?;", (document_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"Document '{document_id}' not found.")
            return _row_to_document(row)

    def list_documents(
        self,
        *,
        collection_id: str | None = None,
        file_type: str | None = None,
        status: str | None = None,
        search: str | None = None,
    ) -> list[DocumentRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if collection_id:
            clauses.append("collection_id = ?")
            params.append(collection_id)
        if file_type:
            clauses.append("file_type = ?")
            params.append(file_type)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if search:
            clauses.append("(filename LIKE ? OR normalized_filename LIKE ?)")
            term = f"%{search.strip()}%"
            params.extend([term, term])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM documents {where} ORDER BY created_at DESC;"  # noqa: S608  # nosec B608
        with self.db.session() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_document(r) for r in rows]

    def create_document(
        self,
        *,
        document_id: str,
        collection_id: str,
        filename: str,
        normalized_filename: str,
        file_type: str,
        file_size_bytes: int,
        sha256: str,
        storage_path: str,
        status: str = "processing",
        metadata: dict[str, Any] | None = None,
    ) -> DocumentRecord:
        now = utc_now_iso()
        try:
            with self.db.session(write=True) as conn:
                conn.execute(
                    """
                    INSERT INTO documents (
                        id, collection_id, filename, normalized_filename, file_type,
                        file_size_bytes, sha256, storage_path, status, metadata_json,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        document_id,
                        collection_id,
                        filename,
                        normalized_filename,
                        file_type,
                        file_size_bytes,
                        sha256,
                        storage_path,
                        status,
                        json.dumps(metadata or {}),
                        now,
                        now,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ConflictError("Document already exists in this collection.") from exc
        return self.get_document(document_id)

    def update_document_status(
        self,
        document_id: str,
        *,
        status: str,
        error_message: str | None = None,
        page_count: int | None = None,
        slide_count: int | None = None,
        sheet_count: int | None = None,
        chunk_count: int | None = None,
        metadata: dict[str, Any] | None = None,
        indexed_at: str | None = None,
    ) -> DocumentRecord:
        now = utc_now_iso()
        with self.db.session(write=True) as conn:
            current = conn.execute(
                "SELECT * FROM documents WHERE id = ?;", (document_id,)
            ).fetchone()
            if current is None:
                raise NotFoundError(f"Document '{document_id}' not found.")
            conn.execute(
                """
                UPDATE documents
                SET status = ?,
                    error_message = ?,
                    page_count = COALESCE(?, page_count),
                    slide_count = COALESCE(?, slide_count),
                    sheet_count = COALESCE(?, sheet_count),
                    chunk_count = COALESCE(?, chunk_count),
                    metadata_json = COALESCE(?, metadata_json),
                    updated_at = ?,
                    indexed_at = COALESCE(?, indexed_at)
                WHERE id = ?;
                """,
                (
                    status,
                    error_message,
                    page_count,
                    slide_count,
                    sheet_count,
                    chunk_count,
                    json.dumps(metadata) if metadata is not None else None,
                    now,
                    indexed_at,
                    document_id,
                ),
            )
        return self.get_document(document_id)

    def delete_document(self, document_id: str) -> tuple[DocumentRecord, list[str]]:
        """Delete a document and its chunks/FTS entries atomically, returning deleted chunk IDs."""
        doc = self.get_document(document_id)
        fts_enabled = self.db.check_fts5_available()
        with self.db.session(write=True) as conn:
            chunk_rows = conn.execute(
                "SELECT id FROM chunks WHERE document_id = ?;", (document_id,)
            ).fetchall()
            chunk_ids = [str(r["id"]) for r in chunk_rows]
            if fts_enabled:
                conn.execute("DELETE FROM chunks_fts WHERE document_id = ?;", (document_id,))
            conn.execute("DELETE FROM chunks WHERE document_id = ?;", (document_id,))
            conn.execute("DELETE FROM documents WHERE id = ?;", (document_id,))
        return doc, chunk_ids

    # ------------------------------------------------------------------
    # Chunks & FTS5
    # ------------------------------------------------------------------
    def replace_document_chunks(
        self,
        document_id: str,
        chunks: list[ChunkRecord],
    ) -> list[str]:
        """Replace all chunks and FTS5 rows for a document atomically; returns old chunk IDs."""
        fts_enabled = self.db.check_fts5_available()
        with self.db.session(write=True) as conn:
            old_rows = conn.execute(
                "SELECT id FROM chunks WHERE document_id = ?;", (document_id,)
            ).fetchall()
            old_ids = [str(r["id"]) for r in old_rows]
            if fts_enabled:
                conn.execute("DELETE FROM chunks_fts WHERE document_id = ?;", (document_id,))
            conn.execute("DELETE FROM chunks WHERE document_id = ?;", (document_id,))

            if chunks:
                conn.executemany(
                    """
                    INSERT INTO chunks (
                        id, document_id, collection_id, filename, source_location,
                        page_number, slide_number, sheet_name, section_heading,
                        chunk_position, text, content_hash, char_count, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        (
                            c.id,
                            c.document_id,
                            c.collection_id,
                            c.filename,
                            c.source_location,
                            c.page_number,
                            c.slide_number,
                            c.sheet_name,
                            c.section_heading,
                            c.chunk_position,
                            c.text,
                            c.content_hash,
                            c.char_count,
                            json.dumps(c.metadata),
                            c.created_at,
                        )
                        for c in chunks
                    ],
                )
                if fts_enabled:
                    conn.executemany(
                        """
                        INSERT INTO chunks_fts (
                            chunk_id, document_id, collection_id, filename, section_heading, text
                        ) VALUES (?, ?, ?, ?, ?, ?);
                        """,
                        [
                            (
                                c.id,
                                c.document_id,
                                c.collection_id,
                                c.filename,
                                c.section_heading or "",
                                c.text,
                            )
                            for c in chunks
                        ],
                    )
        return old_ids

    def list_chunks_by_document(self, document_id: str) -> list[ChunkRecord]:
        with self.db.session() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_position ASC;",
                (document_id,),
            ).fetchall()
            return [_row_to_chunk(r) for r in rows]

    def list_all_chunks(
        self,
        *,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        file_types: list[str] | None = None,
    ) -> list[ChunkRecord]:
        clauses: list[str] = ["d.status = 'indexed'"]
        params: list[Any] = []
        if collection_id:
            clauses.append("c.collection_id = ?")
            params.append(collection_id)
        if document_ids:
            placeholders = ",".join("?" for _ in document_ids)
            clauses.append(f"c.document_id IN ({placeholders})")
            params.extend(document_ids)
        if file_types:
            placeholders = ",".join("?" for _ in file_types)
            clauses.append(f"d.file_type IN ({placeholders})")
            params.extend(file_types)

        where = " AND ".join(clauses)
        sql = f"""
            SELECT c.*
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE {where}
            ORDER BY c.document_id, c.chunk_position ASC;
        """  # noqa: S608  # nosec B608
        with self.db.session() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_chunk(r) for r in rows]

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        sql = f"SELECT * FROM chunks WHERE id IN ({placeholders});"  # noqa: S608  # nosec B608
        with self.db.session() as conn:
            rows = conn.execute(sql, chunk_ids).fetchall()
            return {str(r["id"]): _row_to_chunk(r) for r in rows}

    def filter_chunk_ids(
        self,
        *,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        file_types: list[str] | None = None,
    ) -> set[str] | None:
        """Return matching chunk IDs if any metadata filter is active, else None."""
        if not collection_id and not document_ids and not file_types:
            return None
        clauses: list[str] = ["d.status = 'indexed'"]
        params: list[Any] = []
        if collection_id:
            clauses.append("c.collection_id = ?")
            params.append(collection_id)
        if document_ids:
            placeholders = ",".join("?" for _ in document_ids)
            clauses.append(f"c.document_id IN ({placeholders})")
            params.extend(document_ids)
        if file_types:
            placeholders = ",".join("?" for _ in file_types)
            clauses.append(f"d.file_type IN ({placeholders})")
            params.extend(file_types)

        sql = f"""
            SELECT c.id
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE {" AND ".join(clauses)};
        """  # noqa: S608  # nosec B608
        with self.db.session() as conn:
            rows = conn.execute(sql, params).fetchall()
            return {str(r["id"]) for r in rows}

    # ------------------------------------------------------------------
    # Embedding Metadata & Cache
    # ------------------------------------------------------------------
    def get_embedding_metadata(self) -> EmbeddingMetaRecord | None:
        with self.db.session() as conn:
            row = conn.execute("SELECT * FROM embedding_metadata WHERE id = 1;").fetchone()
            if row is None:
                return None
            return EmbeddingMetaRecord(
                provider=str(row["provider"]),
                model_name=str(row["model_name"]),
                dimension=int(row["dimension"]),
                chunk_count=int(row["chunk_count"]),
                updated_at=str(row["updated_at"]),
            )

    def upsert_embedding_metadata(
        self,
        *,
        provider: str,
        model_name: str,
        dimension: int,
        chunk_count: int,
    ) -> EmbeddingMetaRecord:
        now = utc_now_iso()
        with self.db.session(write=True) as conn:
            conn.execute(
                """
                INSERT INTO embedding_metadata (id, provider, model_name, dimension, chunk_count, updated_at)
                VALUES (1, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    provider = excluded.provider,
                    model_name = excluded.model_name,
                    dimension = excluded.dimension,
                    chunk_count = excluded.chunk_count,
                    updated_at = excluded.updated_at;
                """,
                (provider, model_name, dimension, chunk_count, now),
            )
        meta = self.get_embedding_metadata()
        if meta is None:
            raise RuntimeError("Failed to persist embedding metadata.")
        return meta

    def get_cached_embeddings(self, cache_keys: list[str]) -> dict[str, tuple[int, bytes]]:
        if not cache_keys:
            return {}
        results: dict[str, tuple[int, bytes]] = {}
        # Query in batches to stay well below SQLite variable limit
        with self.db.session() as conn:
            for idx in range(0, len(cache_keys), 500):
                batch = cache_keys[idx : idx + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT cache_key, dimension, vector_blob FROM embedding_cache WHERE cache_key IN ({placeholders});",  # noqa: S608  # nosec B608
                    batch,
                ).fetchall()
                for r in rows:
                    results[str(r["cache_key"])] = (int(r["dimension"]), bytes(r["vector_blob"]))
        return results

    def put_cached_embeddings(
        self,
        entries: list[tuple[str, str, int, bytes]],
    ) -> None:
        if not entries:
            return
        now = utc_now_iso()
        with self.db.session(write=True) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO embedding_cache (
                    cache_key, model_name, dimension, vector_blob, created_at
                ) VALUES (?, ?, ?, ?, ?);
                """,
                [(k, model, dim, blob, now) for k, model, dim, blob in entries],
            )

    def clear_embedding_cache(self) -> int:
        with self.db.session(write=True) as conn:
            cur = conn.execute("DELETE FROM embedding_cache;")
            return int(cur.rowcount)

    # ------------------------------------------------------------------
    # Conversations & Messages
    # ------------------------------------------------------------------
    def create_conversation(
        self,
        conversation_id: str,
        title: str,
        collection_id: str | None = None,
    ) -> ConversationRecord:
        now = utc_now_iso()
        with self.db.session(write=True) as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, title, collection_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (conversation_id, title.strip() or "New Conversation", collection_id, now, now),
            )
        return self.get_conversation(conversation_id)

    def get_conversation(self, conversation_id: str) -> ConversationRecord:
        with self.db.session() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ?;", (conversation_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Conversation '{conversation_id}' not found.")
            return ConversationRecord(
                id=str(row["id"]),
                title=str(row["title"]),
                collection_id=row["collection_id"],
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
            )

    def list_conversations(self) -> list[ConversationRecord]:
        with self.db.session() as conn:
            rows = conn.execute("SELECT * FROM conversations ORDER BY updated_at DESC;").fetchall()
            return [
                ConversationRecord(
                    id=str(r["id"]),
                    title=str(r["title"]),
                    collection_id=r["collection_id"],
                    created_at=str(r["created_at"]),
                    updated_at=str(r["updated_at"]),
                )
                for r in rows
            ]

    def delete_conversation(self, conversation_id: str) -> None:
        with self.db.session(write=True) as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?;", (conversation_id,))
            if cur.rowcount == 0:
                raise NotFoundError(f"Conversation '{conversation_id}' not found.")

    def add_message(
        self,
        *,
        message_id: str,
        conversation_id: str,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        diagnostics: dict[str, Any] | None = None,
    ) -> MessageRecord:
        now = utc_now_iso()
        with self.db.session(write=True) as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, role, content, citations_json, diagnostics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    message_id,
                    conversation_id,
                    role,
                    content,
                    json.dumps(citations or []),
                    json.dumps(diagnostics or {}),
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?;",
                (now, conversation_id),
            )
        return MessageRecord(
            id=message_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            citations=citations or [],
            diagnostics=diagnostics or {},
            created_at=now,
        )

    def list_messages(self, conversation_id: str) -> list[MessageRecord]:
        # Verify conversation exists
        self.get_conversation(conversation_id)
        with self.db.session() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC;",
                (conversation_id,),
            ).fetchall()
            return [
                MessageRecord(
                    id=str(r["id"]),
                    conversation_id=str(r["conversation_id"]),
                    role=str(r["role"]),
                    content=str(r["content"]),
                    citations=json.loads(r["citations_json"] or "[]"),
                    diagnostics=json.loads(r["diagnostics_json"] or "{}"),
                    created_at=str(r["created_at"]),
                )
                for r in rows
            ]

    # ------------------------------------------------------------------
    # Indexing Jobs
    # ------------------------------------------------------------------
    def create_job(
        self,
        *,
        job_id: str,
        collection_id: str,
        job_type: str,
        document_id: str | None = None,
        total_steps: int = 4,
        message: str = "Queued",
    ) -> IndexingJobRecord:
        now = utc_now_iso()
        with self.db.session(write=True) as conn:
            conn.execute(
                """
                INSERT INTO indexing_jobs (
                    id, document_id, collection_id, job_type, status,
                    total_steps, completed_steps, message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'running', ?, 0, ?, ?, ?);
                """,
                (job_id, document_id, collection_id, job_type, total_steps, message, now, now),
            )
        return self.get_job(job_id)

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        completed_steps: int | None = None,
        total_steps: int | None = None,
        message: str | None = None,
        error_message: str | None = None,
        finished: bool = False,
    ) -> IndexingJobRecord:
        now = utc_now_iso()
        with self.db.session(write=True) as conn:
            conn.execute(
                """
                UPDATE indexing_jobs
                SET status = COALESCE(?, status),
                    completed_steps = COALESCE(?, completed_steps),
                    total_steps = COALESCE(?, total_steps),
                    message = COALESCE(?, message),
                    error_message = COALESCE(?, error_message),
                    updated_at = ?,
                    finished_at = CASE WHEN ? THEN ? ELSE finished_at END
                WHERE id = ?;
                """,
                (
                    status,
                    completed_steps,
                    total_steps,
                    message,
                    error_message,
                    now,
                    finished,
                    now,
                    job_id,
                ),
            )
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> IndexingJobRecord:
        with self.db.session() as conn:
            row = conn.execute("SELECT * FROM indexing_jobs WHERE id = ?;", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"Indexing job '{job_id}' not found.")
            return IndexingJobRecord(
                id=str(row["id"]),
                document_id=row["document_id"],
                collection_id=str(row["collection_id"]),
                job_type=str(row["job_type"]),
                status=str(row["status"]),
                total_steps=int(row["total_steps"]),
                completed_steps=int(row["completed_steps"]),
                message=str(row["message"]),
                error_message=row["error_message"],
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
                finished_at=row["finished_at"],
            )

    def list_jobs(self, limit: int = 25) -> list[IndexingJobRecord]:
        with self.db.session() as conn:
            rows = conn.execute(
                "SELECT * FROM indexing_jobs ORDER BY created_at DESC LIMIT ?;",
                (limit,),
            ).fetchall()
            return [
                IndexingJobRecord(
                    id=str(r["id"]),
                    document_id=r["document_id"],
                    collection_id=str(r["collection_id"]),
                    job_type=str(r["job_type"]),
                    status=str(r["status"]),
                    total_steps=int(r["total_steps"]),
                    completed_steps=int(r["completed_steps"]),
                    message=str(r["message"]),
                    error_message=r["error_message"],
                    created_at=str(r["created_at"]),
                    updated_at=str(r["updated_at"]),
                    finished_at=r["finished_at"],
                )
                for r in rows
            ]

    # ------------------------------------------------------------------
    # Settings & Stats
    # ------------------------------------------------------------------
    def get_app_settings(self) -> dict[str, Any]:
        with self.db.session() as conn:
            rows = conn.execute("SELECT key, value_json FROM app_settings;").fetchall()
            return {str(r["key"]): json.loads(r["value_json"]) for r in rows}

    def set_app_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with self.db.session(write=True) as conn:
            for key, value in updates.items():
                conn.execute(
                    """
                    INSERT INTO app_settings (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at;
                    """,
                    (key, json.dumps(value), now),
                )
        return self.get_app_settings()

    def get_stats(self) -> dict[str, Any]:
        with self.db.session() as conn:
            doc_counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_documents,
                    COALESCE(SUM(CASE WHEN status = 'indexed' THEN 1 ELSE 0 END), 0) AS indexed_documents,
                    COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_documents,
                    COALESCE(SUM(file_size_bytes), 0) AS total_bytes
                FROM documents;
                """
            ).fetchone()
            coll_count = conn.execute("SELECT COUNT(*) AS c FROM collections;").fetchone()
            chunk_count = conn.execute("SELECT COUNT(*) AS c FROM chunks;").fetchone()
            conv_count = conn.execute("SELECT COUNT(*) AS c FROM conversations;").fetchone()
            return {
                "total_documents": int(doc_counts["total_documents"]),
                "indexed_documents": int(doc_counts["indexed_documents"]),
                "failed_documents": int(doc_counts["failed_documents"]),
                "total_bytes": int(doc_counts["total_bytes"]),
                "total_collections": int(coll_count["c"]),
                "total_chunks": int(chunk_count["c"]),
                "total_conversations": int(conv_count["c"]),
                "fts5_available": self.db.check_fts5_available(),
            }
