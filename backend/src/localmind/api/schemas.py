# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Pydantic request and response schemas for LocalMind API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CollectionCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)


class DirectoryImportRequest(BaseModel):
    directory_path: str = Field(min_length=1, max_length=1000)
    collection_id: str = Field(default="default", min_length=1, max_length=100)
    recursive: bool = True


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"
    top_k: int = Field(default=6, ge=1, le=50)
    collection_id: str | None = None
    document_ids: list[str] | None = None
    file_types: list[str] | None = None
    use_reranker: bool | None = None
    rrf_k: int | None = Field(default=None, ge=1, le=500)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    collection_id: str | None = None
    document_ids: list[str] | None = None
    mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"
    top_k: int | None = Field(default=None, ge=1, le=20)
    use_reranker: bool | None = None


class SettingsUpdateRequest(BaseModel):
    chunk_size: int | None = Field(default=None, ge=150, le=4000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=1000)
    min_chunk_chars: int | None = Field(default=None, ge=10, le=500)
    embedding_provider: Literal["fastembed", "hash"] | None = None
    embedding_model: str | None = Field(default=None, min_length=1, max_length=200)
    embedding_auto_download: bool | None = None
    embedding_batch_size: int | None = Field(default=None, ge=1, le=128)
    semantic_candidates: int | None = Field(default=None, ge=1, le=200)
    keyword_candidates: int | None = Field(default=None, ge=1, le=200)
    rrf_k: int | None = Field(default=None, ge=1, le=500)
    final_top_k: int | None = Field(default=None, ge=1, le=50)
    reranker_enabled: bool | None = None
    reranker_provider: Literal["lexical", "cross_encoder"] | None = None
    llm_provider: Literal["ollama", "mock", "none"] | None = None
    ollama_base_url: str | None = Field(default=None, min_length=1, max_length=300)
    ollama_model: str | None = Field(default=None, min_length=1, max_length=200)
    llm_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    llm_timeout_seconds: float | None = Field(default=None, ge=5.0, le=600.0)
    max_context_chars: int | None = Field(default=None, ge=1000, le=64000)
    log_content: bool | None = None


def serialize_dataclass(obj: Any) -> Any:
    """Convert slot-based dataclasses cleanly into JSON-serializable structures."""
    if hasattr(obj, "__dataclass_fields__"):
        return {
            field_name: serialize_dataclass(getattr(obj, field_name))
            for field_name in obj.__dataclass_fields__
        }
    if isinstance(obj, list):
        return [serialize_dataclass(x) for x in obj]
    return obj
