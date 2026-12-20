# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Embedding service: caching, batching, dimension validation, and model-change safety."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import numpy as np

from localmind.core.config import Settings
from localmind.core.errors import EmbeddingError, EmbeddingModelMismatchError
from localmind.database.repositories import EmbeddingMetaRecord, Repository
from localmind.embeddings.base import (
    SUPPORTED_EMBEDDING_MODELS,
    EmbeddingProvider,
    Float32Matrix,
    l2_normalize_rows,
)
from localmind.embeddings.fastembed_provider import FastEmbedProvider
from localmind.embeddings.mock_provider import HashEmbeddingProvider

logger = logging.getLogger("localmind.embeddings")


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Create the configured embedding provider without loading model weights eagerly."""
    provider_name = settings.embedding_provider.lower().strip()
    if provider_name == "hash":
        return HashEmbeddingProvider(
            model_name=f"hash-{settings.hash_embedding_dim}",
            dimension=settings.hash_embedding_dim,
        )
    if provider_name == "fastembed":
        return FastEmbedProvider(
            model_name=settings.embedding_model,
            cache_dir=settings.cache_dir,
            auto_download=settings.embedding_auto_download,
        )
    raise EmbeddingError(f"Unsupported embedding provider '{settings.embedding_provider}'.")


class EmbeddingService:
    """Coordinates embedding generation, SQLite cache, and model compatibility checks."""

    def __init__(
        self, settings: Settings, repo: Repository, provider: EmbeddingProvider | None = None
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.provider: EmbeddingProvider = provider or build_embedding_provider(settings)

    def reconfigure(self, settings: Settings) -> None:
        """Swap embedding provider when configuration changes."""
        self.provider.unload()
        self.settings = settings
        self.provider = build_embedding_provider(settings)

    def get_active_identity(self) -> tuple[str, str, int]:
        """Return (provider_name, model_name, expected_dimension)."""
        return (
            self.provider.provider_name,
            self.provider.model_name,
            self.provider.dimension,
        )

    def check_index_compatibility(self, *, vector_count: int) -> EmbeddingMetaRecord | None:
        """Verify active embedding model matches stored vector metadata if vectors exist."""
        meta = self.repo.get_embedding_metadata()
        if meta is None or vector_count == 0:
            return meta
        provider_name, model_name, dim = self.get_active_identity()
        if meta.provider != provider_name or meta.model_name != model_name or meta.dimension != dim:
            raise EmbeddingModelMismatchError(
                f"Stored embeddings were built with {meta.provider}:{meta.model_name} "
                f"(dim={meta.dimension}), but active model is {provider_name}:{model_name} "
                f"(dim={dim}). Run Reindex All to re-embed existing chunks cleanly.",
                details={
                    "indexed_provider": meta.provider,
                    "indexed_model": meta.model_name,
                    "indexed_dimension": meta.dimension,
                    "active_provider": provider_name,
                    "active_model": model_name,
                    "active_dimension": dim,
                },
            )
        return meta

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single search query and validate its vector dimension."""
        matrix = self.provider.embed_texts([query], is_query=True)
        self._validate_matrix(matrix, expected_rows=1)
        return np.asarray(matrix[0], dtype=np.float32)

    def embed_passages(
        self,
        texts: list[str],
        content_hashes: list[str] | None = None,
    ) -> Float32Matrix:
        """Embed passages in CPU-friendly batches, using SQLite cache keyed by model+hash."""
        if not texts:
            return np.zeros((0, self.provider.dimension), dtype=np.float32)

        hashes = content_hashes or [
            hashlib.sha256(text.strip().encode("utf-8")).hexdigest() for text in texts
        ]
        if len(hashes) != len(texts):
            raise EmbeddingError("content_hashes length must match texts length.")

        provider_name, model_name, expected_dim = self.get_active_identity()
        cache_keys = [f"{provider_name}:{model_name}:{h}" for h in hashes]
        cached_blobs = self.repo.get_cached_embeddings(cache_keys)

        output = np.zeros((len(texts), expected_dim), dtype=np.float32)
        missing_indices: list[int] = []

        for idx, key in enumerate(cache_keys):
            entry = cached_blobs.get(key)
            if entry is not None and entry[0] == expected_dim:
                vec = np.frombuffer(entry[1], dtype=np.float32)
                if vec.shape == (expected_dim,) and np.all(np.isfinite(vec)):
                    output[idx] = vec
                    continue
            missing_indices.append(idx)

        if missing_indices:
            batch_size = max(1, self.settings.embedding_batch_size)
            new_cache_entries: list[tuple[str, str, int, bytes]] = []
            for start in range(0, len(missing_indices), batch_size):
                batch_idx = missing_indices[start : start + batch_size]
                batch_texts = [texts[i] for i in batch_idx]
                batch_matrix = self.provider.embed_texts(batch_texts, is_query=False)
                self._validate_matrix(batch_matrix, expected_rows=len(batch_texts))
                for local_i, orig_i in enumerate(batch_idx):
                    vec = batch_matrix[local_i]
                    output[orig_i] = vec
                    new_cache_entries.append(
                        (cache_keys[orig_i], model_name, expected_dim, vec.tobytes())
                    )
            self.repo.put_cached_embeddings(new_cache_entries)

        return l2_normalize_rows(output)

    def _validate_matrix(self, matrix: Float32Matrix, *, expected_rows: int) -> None:
        expected_dim = self.provider.dimension
        if matrix.ndim != 2 or matrix.shape != (expected_rows, expected_dim):
            raise EmbeddingError(
                f"Embedding dimension mismatch: expected ({expected_rows}, {expected_dim}), "
                f"got {tuple(matrix.shape)}."
            )
        if not np.all(np.isfinite(matrix)):
            raise EmbeddingError("Embedding provider returned non-finite (NaN/Inf) values.")

    def download_active_model(self) -> dict[str, Any]:
        """Explicitly download and warm up the active embedding model on user request."""
        self.provider.ensure_ready(allow_download=True)
        probe = self.embed_query("LocalMind model initialization check")
        return {
            "provider": self.provider.provider_name,
            "model_name": self.provider.model_name,
            "dimension": int(probe.shape[0]),
            "downloaded": self.provider.is_model_available_locally(),
            "loaded": self.provider.is_loaded,
        }

    def get_status(self, *, vector_count: int) -> dict[str, Any]:
        """Return explicit model management and compatibility status."""
        stored = self.repo.get_embedding_metadata()
        compatible = True
        mismatch_reason: str | None = None
        if (
            stored is not None
            and vector_count > 0
            and (
                stored.provider != self.provider.provider_name
                or stored.model_name != self.provider.model_name
                or stored.dimension != self.provider.dimension
            )
        ):
            compatible = False
            mismatch_reason = (
                f"Index built with {stored.provider}:{stored.model_name} (dim={stored.dimension}); "
                f"active is {self.provider.provider_name}:{self.provider.model_name} "
                f"(dim={self.provider.dimension})."
            )

        return {
            "provider": self.provider.provider_name,
            "model_name": self.provider.model_name,
            "dimension": self.provider.dimension,
            "loaded": self.provider.is_loaded,
            "available_locally": self.provider.is_model_available_locally(),
            "auto_download": self.settings.embedding_auto_download,
            "compatible_with_index": compatible,
            "mismatch_reason": mismatch_reason,
            "indexed_metadata": (
                {
                    "provider": stored.provider,
                    "model_name": stored.model_name,
                    "dimension": stored.dimension,
                    "chunk_count": stored.chunk_count,
                    "updated_at": stored.updated_at,
                }
                if stored
                else None
            ),
            "supported_models": [
                {
                    "model_name": spec.model_name,
                    "dimension": spec.dimension,
                    "size_mb_approx": spec.size_mb_approx,
                    "multilingual": spec.multilingual,
                    "description": spec.description,
                }
                for spec in SUPPORTED_EMBEDDING_MODELS.values()
            ],
        }
