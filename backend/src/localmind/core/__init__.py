# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Core configuration, errors, and logging package."""

from localmind.core.config import Settings, default_data_dir
from localmind.core.errors import (
    ConflictError,
    EmbeddingError,
    EmbeddingModelMismatchError,
    ExtractionError,
    GenerationError,
    LocalMindError,
    NotFoundError,
    RetrievalError,
    SecurityViolationError,
    ValidationError,
)
from localmind.core.logging import configure_logging

__all__ = [
    "ConflictError",
    "EmbeddingError",
    "EmbeddingModelMismatchError",
    "ExtractionError",
    "GenerationError",
    "LocalMindError",
    "NotFoundError",
    "RetrievalError",
    "SecurityViolationError",
    "Settings",
    "ValidationError",
    "configure_logging",
    "default_data_dir",
]
