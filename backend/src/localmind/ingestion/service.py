# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Document ingestion, deduplication, background jobs, reindexing, and deletion."""

from __future__ import annotations

import hashlib
import logging
import os
import uuid
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from localmind.chunking.engine import chunk_document
from localmind.chunking.models import ChunkingConfig
from localmind.core.config import Settings
from localmind.core.errors import (
    ExtractionError,
    LocalMindError,
    SecurityViolationError,
    ValidationError,
)
from localmind.database.migrations import utc_now_iso
from localmind.database.repositories import (
    ChunkRecord,
    DocumentRecord,
    IndexingJobRecord,
    Repository,
)
from localmind.embeddings.service import EmbeddingService
from localmind.extraction.base import extract_document
from localmind.retrieval.vector_store import VectorIndex
from localmind.security.validation import (
    SUPPORTED_EXTENSION_MAP,
    resolve_safe_path,
    sanitize_filename,
    validate_import_directory,
    validate_upload_content,
)

logger = logging.getLogger("localmind.ingestion")


@dataclass(slots=True)
class IngestOutcome:
    """Result of ingesting a single document."""

    document: DocumentRecord
    job: IndexingJobRecord | None
    duplicate: bool = False
    chunks_created: int = 0
    duplicates_skipped_chunks: int = 0


class IngestionService:
    """Orchestrates validation, storage, extraction, chunking, embedding, and deletion."""

    def __init__(
        self,
        *,
        settings: Settings,
        repo: Repository,
        embeddings: EmbeddingService,
        vector_store: VectorIndex,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.embeddings = embeddings
        self.vector_store = vector_store

    def reconfigure(self, settings: Settings) -> None:
        self.settings = settings

    def _chunking_config(self) -> ChunkingConfig:
        overlap = min(self.settings.chunk_overlap, max(0, self.settings.chunk_size - 50))
        return ChunkingConfig(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=overlap,
            min_chunk_chars=self.settings.min_chunk_chars,
        )

    def ingest_bytes(
        self,
        *,
        filename: str,
        content: bytes,
        collection_id: str = "default",
    ) -> IngestOutcome:
        """Synchronously validate, extract, chunk, embed, and persist a document."""
        self.repo.get_collection(collection_id)

        safe_name = sanitize_filename(filename)
        file_type = validate_upload_content(
            safe_name,
            content,
            max_bytes=self.settings.max_upload_bytes,
            max_uncompressed_bytes=self.settings.max_archive_uncompressed_mb * 1024 * 1024,
        )
        sha256 = hashlib.sha256(content).hexdigest()

        existing = self.repo.find_document_by_hash(collection_id, sha256)
        if existing is not None:
            return IngestOutcome(document=existing, job=None, duplicate=True)

        # Ensure embedding model is compatible BEFORE mutating index if vectors exist
        self.embeddings.check_index_compatibility(vector_count=self.vector_store.count)

        doc_id = str(uuid.uuid4())
        stored_rel = f"{doc_id}_{safe_name}"
        storage_path = resolve_safe_path(self.settings.documents_dir, stored_rel)
        storage_path.parent.mkdir(parents=True, exist_ok=True)
        storage_path.write_bytes(content)
        if os.name == "posix":
            with suppress(OSError):
                storage_path.chmod(0o600)

        doc = self.repo.create_document(
            document_id=doc_id,
            collection_id=collection_id,
            filename=safe_name,
            normalized_filename=safe_name.lower(),
            file_type=file_type,
            file_size_bytes=len(content),
            sha256=sha256,
            storage_path=str(storage_path),
            status="processing",
        )
        job = self.repo.create_job(
            job_id=str(uuid.uuid4()),
            document_id=doc.id,
            collection_id=collection_id,
            job_type="ingest",
            total_steps=4,
            message=f"Validating {safe_name}",
        )
        return self._run_indexing_pipeline(doc=doc, job=job)

    def prepare_background_ingest(
        self,
        *,
        filename: str,
        content: bytes,
        collection_id: str = "default",
    ) -> tuple[DocumentRecord, IndexingJobRecord | None, bool]:
        """Validate upload and create DB/job rows immediately so background task can process."""
        self.repo.get_collection(collection_id)
        safe_name = sanitize_filename(filename)
        file_type = validate_upload_content(
            safe_name,
            content,
            max_bytes=self.settings.max_upload_bytes,
            max_uncompressed_bytes=self.settings.max_archive_uncompressed_mb * 1024 * 1024,
        )
        sha256 = hashlib.sha256(content).hexdigest()
        existing = self.repo.find_document_by_hash(collection_id, sha256)
        if existing is not None:
            return existing, None, True

        self.embeddings.check_index_compatibility(vector_count=self.vector_store.count)

        doc_id = str(uuid.uuid4())
        stored_rel = f"{doc_id}_{safe_name}"
        storage_path = resolve_safe_path(self.settings.documents_dir, stored_rel)
        storage_path.parent.mkdir(parents=True, exist_ok=True)
        storage_path.write_bytes(content)
        if os.name == "posix":
            with suppress(OSError):
                storage_path.chmod(0o600)

        doc = self.repo.create_document(
            document_id=doc_id,
            collection_id=collection_id,
            filename=safe_name,
            normalized_filename=safe_name.lower(),
            file_type=file_type,
            file_size_bytes=len(content),
            sha256=sha256,
            storage_path=str(storage_path),
            status="queued",
        )
        job = self.repo.create_job(
            job_id=str(uuid.uuid4()),
            document_id=doc.id,
            collection_id=collection_id,
            job_type="ingest",
            total_steps=4,
            message=f"Queued {safe_name}",
        )
        return doc, job, False

    def execute_prepared_job(self, document_id: str, job_id: str) -> IngestOutcome:
        """Run extraction, chunking, and embedding for a previously queued document."""
        doc = self.repo.get_document(document_id)
        job = self.repo.get_job(job_id)
        return self._run_indexing_pipeline(doc=doc, job=job)

    def _run_indexing_pipeline(
        self, *, doc: DocumentRecord, job: IndexingJobRecord
    ) -> IngestOutcome:
        storage_path = Path(doc.storage_path)
        try:
            self.repo.update_document_status(doc.id, status="processing", error_message=None)
            self.repo.update_job(
                job.id,
                status="running",
                completed_steps=1,
                message=f"Extracting {doc.filename}",
            )

            extracted = extract_document(storage_path, doc.file_type)

            self.repo.update_job(
                job.id,
                completed_steps=2,
                message=f"Chunking {doc.filename}",
            )
            chunk_result = chunk_document(
                extracted=extracted,
                document_id=doc.id,
                collection_id=doc.collection_id,
                filename=doc.filename,
                config=self._chunking_config(),
            )
            if not chunk_result.chunks:
                raise ExtractionError(f"No non-empty chunks were produced from '{doc.filename}'.")

            self.repo.update_job(
                job.id,
                completed_steps=3,
                message=f"Generating embeddings for {len(chunk_result.chunks)} chunk(s)",
            )
            chunk_texts = [c.text for c in chunk_result.chunks]
            chunk_hashes = [c.content_hash for c in chunk_result.chunks]
            vectors = self.embeddings.embed_passages(chunk_texts, content_hashes=chunk_hashes)

            now = utc_now_iso()
            db_chunks = [
                ChunkRecord(
                    id=c.id,
                    document_id=c.document_id,
                    collection_id=c.collection_id,
                    filename=c.filename,
                    source_location=c.source_location,
                    page_number=c.page_number,
                    slide_number=c.slide_number,
                    sheet_name=c.sheet_name,
                    section_heading=c.section_heading,
                    chunk_position=c.chunk_position,
                    text=c.text,
                    content_hash=c.content_hash,
                    char_count=c.char_count,
                    metadata=c.metadata,
                    created_at=now,
                )
                for c in chunk_result.chunks
            ]

            old_chunk_ids = self.repo.replace_document_chunks(doc.id, db_chunks)
            if old_chunk_ids:
                self.vector_store.delete_chunks(old_chunk_ids)

            self.vector_store.upsert(
                chunk_ids=[c.id for c in db_chunks],
                document_ids=[c.document_id for c in db_chunks],
                collection_ids=[c.collection_id for c in db_chunks],
                file_types=[doc.file_type for _ in db_chunks],
                vectors=vectors,
            )

            provider_name, model_name, dim = self.embeddings.get_active_identity()
            self.repo.upsert_embedding_metadata(
                provider=provider_name,
                model_name=model_name,
                dimension=dim,
                chunk_count=self.vector_store.count,
            )

            combined_meta = dict(extracted.metadata)
            combined_meta["extraction"] = {
                "extractor": extracted.diagnostics.extractor_name,
                "total_chars": extracted.diagnostics.total_chars,
                "section_count": extracted.diagnostics.section_count,
                "empty_units": extracted.diagnostics.empty_units,
                "warnings": extracted.diagnostics.warnings,
                "duplicate_chunks_skipped": chunk_result.duplicate_chunks_skipped,
                "empty_chunks_filtered": chunk_result.empty_chunks_filtered,
            }

            updated_doc = self.repo.update_document_status(
                doc.id,
                status="indexed",
                error_message=None,
                page_count=extracted.page_count,
                slide_count=extracted.slide_count,
                sheet_count=extracted.sheet_count,
                chunk_count=len(db_chunks),
                metadata=combined_meta,
                indexed_at=now,
            )
            finished_job = self.repo.update_job(
                job.id,
                status="completed",
                completed_steps=4,
                message=f"Indexed {doc.filename} ({len(db_chunks)} chunks)",
                finished=True,
            )
            logger.info("Indexed document_id=%s chunks=%d", doc.id, len(db_chunks))
            return IngestOutcome(
                document=updated_doc,
                job=finished_job,
                duplicate=False,
                chunks_created=len(db_chunks),
                duplicates_skipped_chunks=chunk_result.duplicate_chunks_skipped,
            )

        except Exception as exc:
            msg = exc.message if isinstance(exc, LocalMindError) else str(exc)
            # Never leave partial chunks or vectors when extraction/embedding fails
            old_ids = self.repo.replace_document_chunks(doc.id, [])
            if old_ids:
                self.vector_store.delete_chunks(old_ids)
            self.repo.update_document_status(
                doc.id,
                status="failed",
                error_message=msg,
                chunk_count=0,
            )
            self.repo.update_job(
                job.id,
                status="failed",
                error_message=msg,
                message=f"Failed indexing {doc.filename}",
                finished=True,
            )
            logger.warning("Failed indexing document_id=%s reason=%s", doc.id, msg)
            raise

    def import_directory(
        self,
        *,
        directory_path: str,
        collection_id: str = "default",
        recursive: bool = True,
        allowed_roots: list[Path] | None = None,
    ) -> dict[str, Any]:
        """Import supported files from a local directory safely."""
        self.repo.get_collection(collection_id)
        target_dir = validate_import_directory(directory_path, allowed_roots=allowed_roots)

        iterator = target_dir.rglob("*") if recursive else target_dir.iterdir()
        imported: list[str] = []
        duplicates: list[str] = []
        failed: list[dict[str, str]] = []
        skipped = 0

        for path in sorted(iterator):
            if path.is_symlink() or not path.is_file():
                skipped += 1
                continue
            resolved_file = path.resolve()
            if not resolved_file.is_relative_to(target_dir):
                skipped += 1
                continue
            if any(part.startswith(".") for part in path.relative_to(target_dir).parts):
                skipped += 1
                continue
            if path.suffix.lower() not in SUPPORTED_EXTENSION_MAP:
                skipped += 1
                continue
            try:
                file_size = resolved_file.stat().st_size
                if file_size > self.settings.max_upload_bytes:
                    raise SecurityViolationError(
                        f"File exceeds maximum allowed size of {self.settings.max_upload_size_mb} MB."
                    )
                content = resolved_file.read_bytes()
                outcome = self.ingest_bytes(
                    filename=path.name,
                    content=content,
                    collection_id=collection_id,
                )
                if outcome.duplicate:
                    duplicates.append(path.name)
                else:
                    imported.append(outcome.document.id)
            except Exception as exc:
                err = exc.message if isinstance(exc, LocalMindError) else str(exc)
                failed.append({"filename": path.name, "error": err})

        return {
            "directory": str(target_dir),
            "collection_id": collection_id,
            "imported_count": len(imported),
            "duplicate_count": len(duplicates),
            "failed_count": len(failed),
            "skipped_count": skipped,
            "imported_document_ids": imported,
            "duplicates": duplicates,
            "failures": failed,
        }

    def reindex_document(self, document_id: str) -> IngestOutcome:
        """Re-extract, re-chunk, and re-embed a single stored document."""
        doc = self.repo.get_document(document_id)
        storage_path = resolve_safe_path(self.settings.documents_dir, Path(doc.storage_path))
        if not storage_path.is_file():
            raise ValidationError(
                f"Stored file for '{doc.filename}' is missing from '{self.settings.documents_dir}'."
            )
        self.embeddings.check_index_compatibility(vector_count=self.vector_store.count)
        job = self.repo.create_job(
            job_id=str(uuid.uuid4()),
            document_id=doc.id,
            collection_id=doc.collection_id,
            job_type="reindex",
            total_steps=4,
            message=f"Reindexing {doc.filename}",
        )
        return self._run_indexing_pipeline(doc=doc, job=job)

    def reindex_all(self) -> dict[str, Any]:
        """Rebuild all chunks, FTS5 entries, and vectors from stored documents.

        Safe to run after changing embedding models or chunking parameters.
        """
        docs = self.repo.list_documents()
        self.vector_store.clear()
        provider_name, model_name, dim = self.embeddings.get_active_identity()
        self.repo.upsert_embedding_metadata(
            provider=provider_name,
            model_name=model_name,
            dimension=dim,
            chunk_count=0,
        )

        reindexed = 0
        failures: list[dict[str, str]] = []
        for doc in docs:
            try:
                job = self.repo.create_job(
                    job_id=str(uuid.uuid4()),
                    document_id=doc.id,
                    collection_id=doc.collection_id,
                    job_type="reindex_all",
                    total_steps=4,
                    message=f"Reindexing {doc.filename}",
                )
                self._run_indexing_pipeline(doc=doc, job=job)
                reindexed += 1
            except Exception as exc:
                err = exc.message if isinstance(exc, LocalMindError) else str(exc)
                failures.append({"document_id": doc.id, "filename": doc.filename, "error": err})

        return {
            "total_documents": len(docs),
            "reindexed_count": reindexed,
            "failed_count": len(failures),
            "failures": failures,
            "embedding_model": model_name,
            "embedding_dimension": dim,
        }

    def delete_document(self, document_id: str) -> dict[str, Any]:
        """Remove a document completely from SQLite, FTS5, NumPy vector store, and disk."""
        doc, chunk_ids = self.repo.delete_document(document_id)
        removed_vectors = self.vector_store.delete_document(document_id)
        if chunk_ids:
            removed_vectors = max(removed_vectors, self.vector_store.delete_chunks(chunk_ids))

        # Update stored embedding count cleanly
        meta = self.repo.get_embedding_metadata()
        if meta is not None:
            self.repo.upsert_embedding_metadata(
                provider=meta.provider,
                model_name=meta.model_name,
                dimension=meta.dimension,
                chunk_count=self.vector_store.count,
            )

        file_deleted = False
        try:
            storage_path = resolve_safe_path(self.settings.documents_dir, Path(doc.storage_path))
            if storage_path.is_file():
                storage_path.unlink()
                file_deleted = True
        except SecurityViolationError:
            pass

        logger.info("Deleted document_id=%s vectors_removed=%d", document_id, removed_vectors)
        return {
            "deleted_document_id": doc.id,
            "filename": doc.filename,
            "chunks_removed": len(chunk_ids),
            "vectors_removed": removed_vectors,
            "file_deleted": file_deleted,
        }

    def get_document_preview(self, document_id: str, *, max_chunks: int = 50) -> dict[str, Any]:
        """Return safe structured document preview from stored chunks and metadata."""
        doc = self.repo.get_document(document_id)
        chunks = self.repo.list_chunks_by_document(document_id)[:max_chunks]
        return {
            "document": doc,
            "chunks": chunks,
            "truncated": doc.chunk_count > len(chunks),
        }
