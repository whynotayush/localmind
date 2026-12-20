# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Local CPU embedding engine package."""

from localmind.embeddings.base import (
    SUPPORTED_EMBEDDING_MODELS,
    EmbeddingModelSpec,
    EmbeddingProvider,
    l2_normalize_rows,
)
from localmind.embeddings.fastembed_provider import FastEmbedProvider
from localmind.embeddings.mock_provider import HashEmbeddingProvider
from localmind.embeddings.service import EmbeddingService, build_embedding_provider

__all__ = [
    "SUPPORTED_EMBEDDING_MODELS",
    "EmbeddingModelSpec",
    "EmbeddingProvider",
    "EmbeddingService",
    "FastEmbedProvider",
    "HashEmbeddingProvider",
    "build_embedding_provider",
    "l2_normalize_rows",
]
