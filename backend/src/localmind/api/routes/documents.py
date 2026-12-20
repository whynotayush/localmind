# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Document upload, directory import, preview, reindex, deletion, and job tracking routes."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Query, UploadFile

from localmind.api.deps import AppContainer, get_container
from localmind.api.schemas import DirectoryImportRequest, serialize_dataclass
from localmind.core.errors import LocalMindError
from localmind.security.validation import read_upload_bounded

logger = logging.getLogger("localmind.api.documents")
router = APIRouter(tags=["documents"])


def _run_background_job(container: AppContainer, doc_id: str, job_id: str) -> None:
    try:
        container.ingestion.execute_prepared_job(doc_id, job_id)
    except Exception as exc:
        # Failure status and message are persisted on document & job inside IngestionService
        logger.warning("Background indexing job %s failed: %s", job_id, exc)


@router.get("/api/documents")
async def list_documents(
    collection_id: str | None = Query(default=None),
    file_type: str | None = Query(default=None),
    status: str | None = Query(default=None),
    search: str | None = Query(default=None),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    docs = container.repo.list_documents(
        collection_id=collection_id,
        file_type=file_type,
        status=status,
        search=search,
    )
    return {"documents": [serialize_dataclass(d) for d in docs]}


@router.post("/api/documents/upload")
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    collection_id: str = Form(default="default"),
    background: bool = Form(default=False),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for upload in files:
        raw_name = upload.filename or "untitled"
        try:
            content = await read_upload_bounded(
                upload,
                max_bytes=container.settings.max_upload_bytes,
            )
            if background:
                doc, job, is_dup = container.ingestion.prepare_background_ingest(
                    filename=raw_name,
                    content=content,
                    collection_id=collection_id,
                )
                if not is_dup and job is not None:
                    background_tasks.add_task(_run_background_job, container, doc.id, job.id)
                results.append(
                    {
                        "filename": doc.filename,
                        "status": "duplicate" if is_dup else "queued",
                        "duplicate": is_dup,
                        "document": serialize_dataclass(doc),
                        "job": serialize_dataclass(job) if job else None,
                    }
                )
            else:
                outcome = container.ingestion.ingest_bytes(
                    filename=raw_name,
                    content=content,
                    collection_id=collection_id,
                )
                results.append(
                    {
                        "filename": outcome.document.filename,
                        "status": "duplicate" if outcome.duplicate else outcome.document.status,
                        "duplicate": outcome.duplicate,
                        "chunks_created": outcome.chunks_created,
                        "document": serialize_dataclass(outcome.document),
                        "job": serialize_dataclass(outcome.job) if outcome.job else None,
                    }
                )
        except LocalMindError as exc:
            results.append(
                {
                    "filename": raw_name,
                    "status": "failed",
                    "duplicate": False,
                    "error": exc.message,
                    "error_code": exc.error_code,
                    "details": exc.details,
                }
            )
        finally:
            await upload.close()

    return {"results": results}


@router.post("/api/documents/import-directory")
async def import_directory(
    body: DirectoryImportRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    return container.ingestion.import_directory(
        directory_path=body.directory_path,
        collection_id=body.collection_id,
        recursive=body.recursive,
        allowed_roots=container.settings.allowed_import_root_paths or None,
    )


@router.post("/api/documents/reindex-all")
async def reindex_all(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    return container.ingestion.reindex_all()


@router.get("/api/documents/{document_id}")
async def get_document(
    document_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    doc = container.repo.get_document(document_id)
    return {"document": serialize_dataclass(doc)}


@router.get("/api/documents/{document_id}/preview")
async def preview_document(
    document_id: str,
    max_chunks: int = Query(default=50, ge=1, le=200),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    preview = container.ingestion.get_document_preview(document_id, max_chunks=max_chunks)
    return {
        "document": serialize_dataclass(preview["document"]),
        "chunks": [serialize_dataclass(c) for c in preview["chunks"]],
        "truncated": preview["truncated"],
    }


@router.post("/api/documents/{document_id}/reindex")
async def reindex_document(
    document_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    outcome = container.ingestion.reindex_document(document_id)
    return {
        "document": serialize_dataclass(outcome.document),
        "job": serialize_dataclass(outcome.job) if outcome.job else None,
        "chunks_created": outcome.chunks_created,
    }


@router.delete("/api/documents/{document_id}")
async def delete_document(
    document_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    return container.ingestion.delete_document(document_id)


@router.get("/api/jobs")
async def list_jobs(
    limit: int = Query(default=25, ge=1, le=100),
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    jobs = container.repo.list_jobs(limit=limit)
    return {"jobs": [serialize_dataclass(j) for j in jobs]}


@router.get("/api/jobs/{job_id}")
async def get_job(
    job_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    return {"job": serialize_dataclass(container.repo.get_job(job_id))}
