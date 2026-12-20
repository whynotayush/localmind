# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Embedding provider interfaces and model catalog metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

Float32Matrix = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class EmbeddingModelSpec:
    """Metadata describing a supported local embedding model."""

    model_name: str
    dimension: int
    size_mb_approx: int
    multilingual: bool
    description: str
    hf_repo: str = ""
    onnx_filename: str = "onnx/model.onnx"


SUPPORTED_EMBEDDING_MODELS: dict[str, EmbeddingModelSpec] = {
    "BAAI/bge-small-en-v1.5": EmbeddingModelSpec(
        model_name="BAAI/bge-small-en-v1.5",
        dimension=384,
        size_mb_approx=67,
        multilingual=False,
        description="Recommended lightweight English CPU embedding model (fast, 384-dim).",
        hf_repo="Xenova/bge-small-en-v1.5",
        onnx_filename="onnx/model_quantized.onnx",
    ),
    "BAAI/bge-base-en-v1.5": EmbeddingModelSpec(
        model_name="BAAI/bge-base-en-v1.5",
        dimension=768,
        size_mb_approx=210,
        multilingual=False,
        description="Higher-capacity English embedding model (768-dim, higher RAM usage).",
        hf_repo="Xenova/bge-base-en-v1.5",
        onnx_filename="onnx/model_quantized.onnx",
    ),
    "sentence-transformers/all-MiniLM-L6-v2": EmbeddingModelSpec(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dimension=384,
        size_mb_approx=45,
        multilingual=False,
        description="Compact general-purpose English MiniLM model (384-dim).",
        hf_repo="Xenova/all-MiniLM-L6-v2",
        onnx_filename="onnx/model_quantized.onnx",
    ),
    "intfloat/multilingual-e5-small": EmbeddingModelSpec(
        model_name="intfloat/multilingual-e5-small",
        dimension=384,
        size_mb_approx=130,
        multilingual=True,
        description="CPU-friendly multilingual embedding model (100+ languages, 384-dim).",
        hf_repo="Xenova/multilingual-e5-small",
        onnx_filename="onnx/model_quantized.onnx",
    ),
    "BAAI/bge-m3": EmbeddingModelSpec(
        model_name="BAAI/bge-m3",
        dimension=1024,
        size_mb_approx=570,
        multilingual=True,
        description="Large multilingual dense model (1024-dim; heavy for 8 GB RAM).",
        hf_repo="BAAI/bge-m3",
        onnx_filename="onnx/model.onnx",
    ),
}


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol implemented by all local embedding backends."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    @property
    def is_loaded(self) -> bool: ...

    def is_model_available_locally(self) -> bool: ...

    def ensure_ready(self, *, allow_download: bool = False) -> None: ...

    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> Float32Matrix: ...

    def unload(self) -> None: ...


def l2_normalize_rows(matrix: npt.NDArray[Any]) -> Float32Matrix:
    """Return L2-normalized float32 vectors with safe handling of zero-norm rows."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        return arr
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normalized = arr / safe_norms
    return np.asarray(normalized, dtype=np.float32)
