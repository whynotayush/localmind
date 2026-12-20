# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Settings and local model management routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from localmind.api.deps import AppContainer, get_container
from localmind.api.schemas import SettingsUpdateRequest, serialize_dataclass

router = APIRouter(tags=["settings"])


def _settings_payload(container: AppContainer) -> dict[str, Any]:
    s = container.settings
    return {
        "host": s.host,
        "port": s.port,
        "data_dir": str(s.data_dir),
        "max_upload_size_mb": s.max_upload_size_mb,
        "chunk_size": s.chunk_size,
        "chunk_overlap": s.chunk_overlap,
        "min_chunk_chars": s.min_chunk_chars,
        "embedding_provider": s.embedding_provider,
        "embedding_model": s.embedding_model,
        "embedding_auto_download": s.embedding_auto_download,
        "embedding_batch_size": s.embedding_batch_size,
        "semantic_candidates": s.semantic_candidates,
        "keyword_candidates": s.keyword_candidates,
        "rrf_k": s.rrf_k,
        "final_top_k": s.final_top_k,
        "reranker_enabled": s.reranker_enabled,
        "reranker_provider": s.reranker_provider,
        "llm_provider": s.llm_provider,
        "ollama_base_url": s.ollama_base_url,
        "ollama_model": s.ollama_model,
        "llm_temperature": s.llm_temperature,
        "llm_timeout_seconds": s.llm_timeout_seconds,
        "max_context_chars": s.max_context_chars,
        "log_content": s.log_content,
    }


@router.get("/api/settings")
async def get_settings(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    return {"settings": _settings_payload(container)}


@router.patch("/api/settings")
async def update_settings(
    body: SettingsUpdateRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    updates = body.model_dump(exclude_none=True)
    container.apply_settings_update(updates)
    return {
        "settings": _settings_payload(container),
        "embedding": container.embeddings.get_status(vector_count=container.vector_store.count),
    }


@router.get("/api/models/embedding")
async def embedding_model_status(
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    return container.embeddings.get_status(vector_count=container.vector_store.count)


@router.post("/api/models/embedding/download")
async def download_embedding_model(
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    result = container.embeddings.download_active_model()
    return {
        "result": result,
        "status": container.embeddings.get_status(vector_count=container.vector_store.count),
    }


@router.post("/api/models/cache/clear")
async def clear_embedding_cache(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    cleared = container.repo.clear_embedding_cache()
    return {"cleared_entries": cleared}


@router.get("/api/models/llm")
async def llm_model_status(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    connection = await container.generation.provider.check_connection()
    models: list[dict[str, Any]] = []
    if connection.get("available"):
        try:
            models = [
                serialize_dataclass(m) for m in await container.generation.provider.list_models()
            ]
        except Exception:
            models = []
    return {"connection": connection, "models": models}
