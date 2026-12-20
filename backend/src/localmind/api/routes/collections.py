# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Collection management routes."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends

from localmind.api.deps import AppContainer, get_container
from localmind.api.schemas import CollectionCreateRequest, serialize_dataclass
from localmind.security.validation import resolve_safe_path

logger = logging.getLogger("localmind.api.collections")
router = APIRouter(prefix="/api/collections", tags=["collections"])


@router.get("")
async def list_collections(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    items = [serialize_dataclass(c) for c in container.repo.list_collections()]
    return {"collections": items}


@router.post("", status_code=201)
async def create_collection(
    body: CollectionCreateRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    cid = str(uuid.uuid4())
    record = container.repo.create_collection(cid, body.name, body.description)
    return {"collection": serialize_dataclass(record)}


@router.delete("/{collection_id}")
async def delete_collection(
    collection_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    docs = container.repo.delete_collection(collection_id)
    removed_vectors = 0
    files_deleted = 0
    for doc in docs:
        removed_vectors += container.vector_store.delete_document(doc.id)
        try:
            stored = resolve_safe_path(container.settings.documents_dir, Path(doc.storage_path))
            if stored.is_file():
                stored.unlink()
                files_deleted += 1
        except Exception as exc:
            logger.warning(
                "Could not delete stored document file during collection cleanup: %s", exc
            )
    meta = container.repo.get_embedding_metadata()
    if meta is not None:
        container.repo.upsert_embedding_metadata(
            provider=meta.provider,
            model_name=meta.model_name,
            dimension=meta.dimension,
            chunk_count=container.vector_store.count,
        )
    return {
        "deleted_collection_id": collection_id,
        "documents_deleted": len(docs),
        "vectors_removed": removed_vectors,
        "files_deleted": files_deleted,
    }
