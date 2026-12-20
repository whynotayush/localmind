# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Deterministic zero-download embedding provider for tests and offline fallback."""

from __future__ import annotations

import hashlib
import math
import re

import numpy as np

from localmind.embeddings.base import Float32Matrix, l2_normalize_rows

_WORD_RE = re.compile(r"[a-z0-9]+")


class HashEmbeddingProvider:
    """Deterministic CPU-light feature-hashing + character n-gram embedding provider.

    Produces reproducible L2-normalized float32 embeddings without external model downloads.
    """

    def __init__(self, *, model_name: str = "localmind-hash-v1", dimension: int = 384) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self._loaded = True

    @property
    def provider_name(self) -> str:
        return "hash"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def is_model_available_locally(self) -> bool:
        return True

    def ensure_ready(self, *, allow_download: bool = False) -> None:
        del allow_download
        self._loaded = True

    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> Float32Matrix:
        del is_query
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)

        matrix = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            vec = matrix[row_idx]
            tokens = _WORD_RE.findall(text.lower())
            if not tokens:
                continue

            counts: dict[str, float] = {}
            for tok in tokens:
                counts[f"w:{tok}"] = counts.get(f"w:{tok}", 0.0) + 2.0
                if len(tok) >= 4:
                    padded = f"<{tok}>"
                    for i in range(len(padded) - 2):
                        tri = f"g:{padded[i : i + 3]}"
                        counts[tri] = counts.get(tri, 0.0) + 0.6

            for feature, tf in counts.items():
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                raw_int = int.from_bytes(digest, "little")
                bucket = raw_int % self._dimension
                sign = 1.0 if ((raw_int >> 63) & 1) == 0 else -1.0
                weight = 1.0 + math.log1p(tf)
                vec[bucket] += sign * weight

        return l2_normalize_rows(matrix)

    def unload(self) -> None:
        self._loaded = False
