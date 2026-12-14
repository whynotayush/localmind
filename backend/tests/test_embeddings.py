"""Unit tests for embedding service caching, model-change checks, and download gates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from localmind.core.config import Settings
from localmind.core.errors import EmbeddingError, EmbeddingModelMismatchError
from localmind.database.connection import DatabaseManager
from localmind.database.repositories import Repository
from localmind.embeddings.fastembed_provider import FastEmbedProvider
from localmind.embeddings.service import EmbeddingService


def test_embedding_batching_caching_and_normalization(
    tmp_settings: Settings,
    db_repo: tuple[DatabaseManager, Repository],
) -> None:
    _, repo = db_repo
    service = EmbeddingService(tmp_settings, repo)
    texts = [
        "SQLite FTS5 supports BM25 lexical ranking.",
        "NumPy computes exact cosine similarity.",
        "SQLite FTS5 supports BM25 lexical ranking.",
    ]
    mat1 = service.embed_passages(texts)
    assert mat1.shape == (3, tmp_settings.hash_embedding_dim)
    assert mat1.dtype == np.float32
    norms = np.linalg.norm(mat1, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert np.allclose(mat1[0], mat1[2])

    # Second pass hits SQLite embedding cache
    cached = repo.get_cached_embeddings(
        [
            f"hash:{service.provider.model_name}:{__import__('hashlib').sha256(texts[0].encode()).hexdigest()}"
        ]
    )
    assert len(cached) == 1


def test_embedding_model_mismatch_raises_conflict(
    tmp_settings: Settings,
    db_repo: tuple[DatabaseManager, Repository],
) -> None:
    _, repo = db_repo
    repo.upsert_embedding_metadata(
        provider="fastembed",
        model_name="BAAI/bge-small-en-v1.5",
        dimension=384,
        chunk_count=10,
    )
    service = EmbeddingService(tmp_settings, repo)  # active is hash:hash-384
    with pytest.raises(EmbeddingModelMismatchError):
        service.check_index_compatibility(vector_count=10)


def test_fastembed_refuses_silent_download_when_disabled(tmp_path: Path) -> None:
    provider = FastEmbedProvider(
        model_name="BAAI/bge-small-en-v1.5",
        cache_dir=tmp_path / "cache",
        auto_download=False,
    )
    assert provider.is_model_available_locally() is False
    assert provider.is_loaded is False
    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed_texts(["hello world"])
    assert "automatic downloads are disabled" in exc_info.value.message
