"""Unit tests for custom NumPy vector store, filtering, persistence, and error handling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from localmind.core.errors import EmbeddingModelMismatchError, RetrievalError
from localmind.retrieval.vector_store import NumpyVectorStore


def test_vector_store_cosine_search_filter_persistence_and_delete(tmp_path: Path) -> None:
    vec_dir = tmp_path / "vectors"
    store = NumpyVectorStore(vec_dir, scan_block_size=2)

    # Empty index handling
    empty_hits, diag = store.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=3)
    assert empty_hits == []
    assert diag["total_vectors"] == 0

    vectors = np.array(
        [
            [2.0, 0.0, 0.0, 0.0],  # unnormalized -> store normalizes
            [0.0, 3.0, 0.0, 0.0],
            [0.7, 0.7, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    store.upsert(
        chunk_ids=["c1", "c2", "c3"],
        document_ids=["d1", "d2", "d1"],
        collection_ids=["colA", "colB", "colA"],
        file_types=["pdf", "txt", "pdf"],
        vectors=vectors,
    )
    assert store.count == 3
    assert store.dimension == 4

    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    hits, _ = store.search(q, top_k=3)
    assert [h.chunk_id for h in hits] == ["c1", "c3", "c2"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)

    # Metadata filters
    col_hits, _ = store.search(q, top_k=3, collection_id="colB")
    assert [h.chunk_id for h in col_hits] == ["c2"]

    # Persistence across fresh store instance
    reloaded = NumpyVectorStore(vec_dir, scan_block_size=2)
    assert reloaded.count == 3
    reloaded_hits, _ = reloaded.search(q, top_k=2, file_types=["pdf"])
    assert [h.chunk_id for h in reloaded_hits] == ["c1", "c3"]

    # Deletion and rebuild
    removed = reloaded.delete_document("d1")
    assert removed == 2
    assert reloaded.count == 1
    assert reloaded.search(q, top_k=5)[0][0].chunk_id == "c2"


def test_vector_store_numerical_and_dimension_guards(tmp_path: Path) -> None:
    store = NumpyVectorStore(tmp_path / "vectors")
    store.upsert(
        chunk_ids=["c1"],
        document_ids=["d1"],
        collection_ids=["default"],
        file_types=["txt"],
        vectors=np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    with pytest.raises(EmbeddingModelMismatchError):
        store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=2)

    with pytest.raises(RetrievalError):
        store.search(np.array([np.nan, 0.0, 0.0], dtype=np.float32), top_k=2)

    zero_hits, _ = store.search(np.array([0.0, 0.0, 0.0], dtype=np.float32), top_k=2)
    assert zero_hits == []
