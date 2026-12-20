# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Custom memory-efficient NumPy vector store with exact cosine similarity."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt

from localmind.core.errors import EmbeddingModelMismatchError, RetrievalError
from localmind.embeddings.base import l2_normalize_rows


@dataclass(slots=True)
class VectorHit:
    """Single hit returned from vector similarity search."""

    chunk_id: str
    document_id: str
    collection_id: str
    file_type: str
    score: float
    rank: int


class VectorIndex(Protocol):
    """Replaceable interface for vector indexes (exact NumPy today, ANN in future)."""

    @property
    def count(self) -> int: ...

    @property
    def dimension(self) -> int: ...

    def upsert(
        self,
        *,
        chunk_ids: list[str],
        document_ids: list[str],
        collection_ids: list[str],
        file_types: list[str],
        vectors: npt.NDArray[np.float32],
    ) -> None: ...

    def delete_chunks(self, chunk_ids: list[str]) -> int: ...

    def delete_document(self, document_id: str) -> int: ...

    def rebuild(
        self,
        *,
        chunk_ids: list[str],
        document_ids: list[str],
        collection_ids: list[str],
        file_types: list[str],
        vectors: npt.NDArray[np.float32],
    ) -> None: ...

    def clear(self) -> None: ...

    def search(
        self,
        query_vector: npt.NDArray[np.float32],
        *,
        top_k: int,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        file_types: list[str] | None = None,
    ) -> tuple[list[VectorHit], dict[str, Any]]: ...


class NumpyVectorStore:
    """Persistent exact cosine-similarity vector store backed by mmap NumPy arrays.

    Vectors are stored L2-normalized as float32 on disk and scanned in fixed-size
    blocks via memory mapping so search RAM stays bounded on 8 GB systems.
    """

    def __init__(self, vectors_dir: Path, *, scan_block_size: int = 4096) -> None:
        self.vectors_dir = vectors_dir
        self.vectors_dir.mkdir(parents=True, exist_ok=True)
        self.npy_path = self.vectors_dir / "embeddings.npy"
        self.meta_path = self.vectors_dir / "index_meta.json"
        self.scan_block_size = max(256, scan_block_size)
        self._lock = threading.RLock()

        self._dimension: int = 0
        self._chunk_ids: list[str] = []
        self._document_ids: list[str] = []
        self._collection_ids: list[str] = []
        self._file_types: list[str] = []
        self._load_metadata()

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._chunk_ids)

    @property
    def dimension(self) -> int:
        with self._lock:
            return self._dimension

    def _load_metadata(self) -> None:
        if not self.meta_path.is_file() or not self.npy_path.is_file():
            self._reset_in_memory()
            return
        try:
            raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self._dimension = int(raw.get("dimension", 0))
            self._chunk_ids = list(raw.get("chunk_ids", []))
            self._document_ids = list(raw.get("document_ids", []))
            self._collection_ids = list(raw.get("collection_ids", []))
            self._file_types = list(raw.get("file_types", []))

            n = len(self._chunk_ids)
            if not (
                len(self._document_ids) == n
                and len(self._collection_ids) == n
                and len(self._file_types) == n
            ):
                raise RetrievalError("Vector index metadata arrays have mismatched lengths.")
        except Exception:
            self._reset_in_memory()

    def _reset_in_memory(self) -> None:
        self._dimension = 0
        self._chunk_ids = []
        self._document_ids = []
        self._collection_ids = []
        self._file_types = []

    def _read_matrix(self, *, mmap: bool = True) -> npt.NDArray[np.float32]:
        if not self.npy_path.is_file() or not self._chunk_ids:
            dim = self._dimension
            return np.zeros((0, dim), dtype=np.float32)
        mode: Literal["r"] | None = "r" if mmap else None
        arr = np.load(str(self.npy_path), mmap_mode=mode, allow_pickle=False)
        return np.asarray(arr, dtype=np.float32)

    def _persist(self, matrix: npt.NDArray[np.float32]) -> None:
        normalized = l2_normalize_rows(matrix) if matrix.size else matrix.astype(np.float32)
        tmp_npy = self.vectors_dir / "embeddings.tmp.npy"
        tmp_meta = self.vectors_dir / "index_meta.tmp.json"

        with tmp_npy.open("wb") as fh:
            np.save(fh, normalized, allow_pickle=False)
            fh.flush()
            os.fsync(fh.fileno())

        meta_payload = {
            "dimension": self._dimension,
            "chunk_ids": self._chunk_ids,
            "document_ids": self._document_ids,
            "collection_ids": self._collection_ids,
            "file_types": self._file_types,
        }
        tmp_meta.write_text(json.dumps(meta_payload), encoding="utf-8")

        os.replace(tmp_npy, self.npy_path)
        os.replace(tmp_meta, self.meta_path)

    def upsert(
        self,
        *,
        chunk_ids: list[str],
        document_ids: list[str],
        collection_ids: list[str],
        file_types: list[str],
        vectors: npt.NDArray[np.float32],
    ) -> None:
        if not chunk_ids:
            return
        if not (
            len(chunk_ids)
            == len(document_ids)
            == len(collection_ids)
            == len(file_types)
            == vectors.shape[0]
        ):
            raise RetrievalError("Vector upsert inputs must have identical lengths.")

        normalized_new = l2_normalize_rows(vectors)
        new_dim = int(normalized_new.shape[1])

        with self._lock:
            if self._chunk_ids and self._dimension != new_dim:
                raise EmbeddingModelMismatchError(
                    f"Cannot append vectors of dim={new_dim} to existing index of dim={self._dimension}."
                )
            if not self._chunk_ids:
                self._dimension = new_dim

            replace_set = set(chunk_ids)
            if self._chunk_ids and any(cid in replace_set for cid in self._chunk_ids):
                existing = np.asarray(self._read_matrix(mmap=False), dtype=np.float32)
                keep_mask = [i for i, cid in enumerate(self._chunk_ids) if cid not in replace_set]
                if keep_mask:
                    existing_kept = existing[keep_mask]
                    self._chunk_ids = [self._chunk_ids[i] for i in keep_mask]
                    self._document_ids = [self._document_ids[i] for i in keep_mask]
                    self._collection_ids = [self._collection_ids[i] for i in keep_mask]
                    self._file_types = [self._file_types[i] for i in keep_mask]
                    combined = np.vstack([existing_kept, normalized_new])
                else:
                    self._chunk_ids = []
                    self._document_ids = []
                    self._collection_ids = []
                    self._file_types = []
                    combined = normalized_new
            elif self._chunk_ids:
                existing = np.asarray(self._read_matrix(mmap=False), dtype=np.float32)
                combined = np.vstack([existing, normalized_new])
            else:
                combined = normalized_new

            self._chunk_ids.extend(chunk_ids)
            self._document_ids.extend(document_ids)
            self._collection_ids.extend(collection_ids)
            self._file_types.extend(file_types)
            self._persist(combined)

    def delete_chunks(self, chunk_ids: list[str]) -> int:
        if not chunk_ids:
            return 0
        target = set(chunk_ids)
        with self._lock:
            if not self._chunk_ids:
                return 0
            keep_idx = [i for i, cid in enumerate(self._chunk_ids) if cid not in target]
            removed = len(self._chunk_ids) - len(keep_idx)
            if removed == 0:
                return 0
            if not keep_idx:
                self.clear()
                return removed

            existing = np.asarray(self._read_matrix(mmap=False), dtype=np.float32)
            kept = existing[keep_idx]
            self._chunk_ids = [self._chunk_ids[i] for i in keep_idx]
            self._document_ids = [self._document_ids[i] for i in keep_idx]
            self._collection_ids = [self._collection_ids[i] for i in keep_idx]
            self._file_types = [self._file_types[i] for i in keep_idx]
            self._persist(kept)
            return removed

    def delete_document(self, document_id: str) -> int:
        with self._lock:
            if not self._chunk_ids:
                return 0
            chunk_ids = [
                cid
                for cid, did in zip(self._chunk_ids, self._document_ids, strict=True)
                if did == document_id
            ]
        return self.delete_chunks(chunk_ids)

    def rebuild(
        self,
        *,
        chunk_ids: list[str],
        document_ids: list[str],
        collection_ids: list[str],
        file_types: list[str],
        vectors: npt.NDArray[np.float32],
    ) -> None:
        with self._lock:
            if not chunk_ids:
                self.clear()
                return
            if not (
                len(chunk_ids)
                == len(document_ids)
                == len(collection_ids)
                == len(file_types)
                == vectors.shape[0]
            ):
                raise RetrievalError("Vector rebuild inputs must have identical lengths.")
            normalized = l2_normalize_rows(vectors)
            self._dimension = int(normalized.shape[1])
            self._chunk_ids = list(chunk_ids)
            self._document_ids = list(document_ids)
            self._collection_ids = list(collection_ids)
            self._file_types = list(file_types)
            self._persist(normalized)

    def clear(self) -> None:
        with self._lock:
            self._reset_in_memory()
            self.npy_path.unlink(missing_ok=True)
            self.meta_path.unlink(missing_ok=True)

    def search(
        self,
        query_vector: npt.NDArray[np.float32],
        *,
        top_k: int,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        file_types: list[str] | None = None,
    ) -> tuple[list[VectorHit], dict[str, Any]]:
        t0 = time.perf_counter()
        if top_k <= 0:
            return [], {"latency_ms": 0.0, "scanned_vectors": 0, "total_vectors": self.count}

        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(q)):
            raise RetrievalError("Query vector contains NaN or Inf values.")
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 1e-12:
            return [], {"latency_ms": 0.0, "scanned_vectors": 0, "total_vectors": self.count}
        q = q / q_norm

        doc_filter = set(document_ids) if document_ids else None
        type_filter = set(file_types) if file_types else None

        with self._lock:
            total = len(self._chunk_ids)
            if total == 0:
                return [], {"latency_ms": 0.0, "scanned_vectors": 0, "total_vectors": 0}
            if q.shape[0] != self._dimension:
                raise EmbeddingModelMismatchError(
                    f"Query dimension ({q.shape[0]}) does not match vector index dimension ({self._dimension})."
                )

            candidate_indices: list[int] = []
            has_filter = bool(collection_id or doc_filter or type_filter)
            if has_filter:
                for idx in range(total):
                    if collection_id and self._collection_ids[idx] != collection_id:
                        continue
                    if doc_filter and self._document_ids[idx] not in doc_filter:
                        continue
                    if type_filter and self._file_types[idx] not in type_filter:
                        continue
                    candidate_indices.append(idx)
                if not candidate_indices:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return [], {
                        "latency_ms": round(elapsed_ms, 3),
                        "scanned_vectors": 0,
                        "total_vectors": total,
                    }

            matrix = self._read_matrix(mmap=True)
            scored_pairs: list[tuple[float, int]] = []

            if has_filter:
                for start in range(0, len(candidate_indices), self.scan_block_size):
                    idx_slice = candidate_indices[start : start + self.scan_block_size]
                    block = np.asarray(matrix[idx_slice], dtype=np.float32)
                    scores = block @ q
                    _append_block_topk(scored_pairs, idx_slice, scores, top_k=top_k)
                scanned = len(candidate_indices)
            else:
                for start in range(0, total, self.scan_block_size):
                    end = min(start + self.scan_block_size, total)
                    block = np.asarray(matrix[start:end], dtype=np.float32)
                    scores = block @ q
                    idx_slice = list(range(start, end))
                    _append_block_topk(scored_pairs, idx_slice, scores, top_k=top_k)
                scanned = total

            # Close mmap object explicitly before returning on Windows
            del matrix

            scored_pairs.sort(key=lambda item: (-item[0], self._chunk_ids[item[1]]))
            top_pairs = scored_pairs[:top_k]

            hits = [
                VectorHit(
                    chunk_id=self._chunk_ids[idx],
                    document_id=self._document_ids[idx],
                    collection_id=self._collection_ids[idx],
                    file_type=self._file_types[idx],
                    score=float(score),
                    rank=rank,
                )
                for rank, (score, idx) in enumerate(top_pairs, start=1)
            ]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return hits, {
            "latency_ms": round(elapsed_ms, 3),
            "scanned_vectors": scanned,
            "total_vectors": total,
        }


def _append_block_topk(
    accumulator: list[tuple[float, int]],
    indices: list[int],
    scores: npt.NDArray[np.float32],
    *,
    top_k: int,
) -> None:
    if len(indices) == 0:
        return
    clean_scores = np.nan_to_num(scores, nan=-1.0, posinf=1.0, neginf=-1.0)
    k = min(top_k, len(indices))
    if k == len(indices):
        top_local = np.argsort(-clean_scores)
    else:
        part = np.argpartition(-clean_scores, k - 1)[:k]
        top_local = part[np.argsort(-clean_scores[part])]

    for local_pos in top_local:
        accumulator.append((float(clean_scores[local_pos]), indices[int(local_pos)]))

    if len(accumulator) > top_k * 2:
        accumulator.sort(key=lambda x: -x[0])
        del accumulator[top_k:]
