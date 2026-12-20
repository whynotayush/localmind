# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Domain exception types for LocalMind."""

from __future__ import annotations


class LocalMindError(Exception):
    """Base error for all LocalMind domain exceptions."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str, *, details: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ValidationError(LocalMindError):
    """Raised when input arguments, files, or parameters fail validation."""

    status_code = 400
    error_code = "validation_error"


class NotFoundError(LocalMindError):
    """Raised when a requested resource does not exist."""

    status_code = 404
    error_code = "not_found"


class ConflictError(LocalMindError):
    """Raised on duplicate or conflicting state transitions."""

    status_code = 409
    error_code = "conflict"


class SecurityViolationError(LocalMindError):
    """Raised when path traversal, invalid file magic, or oversized content is detected."""

    status_code = 400
    error_code = "security_violation"


class ExtractionError(LocalMindError):
    """Raised when a document cannot be extracted reliably."""

    status_code = 422
    error_code = "extraction_error"


class EmbeddingError(LocalMindError):
    """Raised when embedding generation fails or a model is not downloaded."""

    status_code = 503
    error_code = "embedding_error"


class EmbeddingModelMismatchError(ConflictError):
    """Raised when querying or appending vectors from an incompatible embedding model."""

    status_code = 409
    error_code = "embedding_model_mismatch"


class RetrievalError(LocalMindError):
    """Raised when vector or keyword retrieval encounters an invalid index state."""

    status_code = 500
    error_code = "retrieval_error"


class GenerationError(LocalMindError):
    """Raised when local LLM inference fails or times out."""

    status_code = 503
    error_code = "generation_error"
