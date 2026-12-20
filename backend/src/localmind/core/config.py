# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Application configuration and privacy-first path resolution."""

from __future__ import annotations

import os
from contextlib import suppress
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from localmind.security.validation import validate_ollama_url


def default_data_dir() -> Path:
    """Return default LocalMind storage directory outside any Git repository."""
    return Path.home() / ".localmind"


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="LOCALMIND_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server & Security (localhost-only by default)
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: str = Field(default="http://127.0.0.1:5173,http://localhost:5173")
    allowed_hosts: str = Field(default="127.0.0.1,localhost,[::1],::1,testserver")
    api_token: str | None = Field(default=None)
    allow_remote_ollama: bool = Field(default=False)
    allowed_import_roots: str = Field(default="")

    # Storage (strictly outside Git repository by default)
    data_dir: Path = Field(default_factory=default_data_dir)

    # Ingestion limits
    max_upload_size_mb: int = Field(default=50, ge=1, le=500)
    max_archive_uncompressed_mb: int = Field(default=150, ge=5, le=1000)
    max_chunks_per_batch: int = Field(default=64, ge=1, le=512)

    # Chunking
    chunk_size: int = Field(default=750, ge=150, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    min_chunk_chars: int = Field(default=40, ge=10, le=500)

    # Embeddings
    embedding_provider: str = Field(default="fastembed")
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_auto_download: bool = Field(default=False)
    embedding_batch_size: int = Field(default=16, ge=1, le=128)
    embedding_cache_dir: Path | None = Field(default=None)
    hash_embedding_dim: int = Field(default=384, ge=64, le=1536)

    # Hybrid Retrieval & Reranking
    semantic_candidates: int = Field(default=20, ge=1, le=200)
    keyword_candidates: int = Field(default=20, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1, le=500)
    final_top_k: int = Field(default=6, ge=1, le=50)
    reranker_enabled: bool = Field(default=False)
    reranker_provider: str = Field(default="lexical")
    reranker_candidates: int = Field(default=12, ge=1, le=100)

    # Local LLM Generation (Ollama)
    llm_provider: str = Field(default="ollama")
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="llama3.2:3b")
    llm_timeout_seconds: float = Field(default=120.0, ge=5.0, le=600.0)
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_context_chars: int = Field(default=12000, ge=1000, le=64000)

    # Logging & Privacy
    log_level: str = Field(default="INFO")
    log_content: bool = Field(default=False)

    @field_validator("data_dir", mode="before")
    @classmethod
    def _coerce_data_dir(cls, value: str | Path | None) -> Path:
        if value is None or (isinstance(value, str) and not value.strip()):
            return default_data_dir()
        return Path(value).expanduser().resolve()

    @field_validator("chunk_overlap")
    @classmethod
    def _validate_overlap(cls, value: int, info: object) -> int:
        # Cross-field check uses model_validator below; keep non-negative here
        if value < 0:
            raise ValueError("chunk_overlap must be >= 0")
        return value

    @field_validator("api_token", mode="before")
    @classmethod
    def _normalize_api_token(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = str(value).strip()
        return stripped or None

    @model_validator(mode="after")
    def _validate_security_and_chunking(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.ollama_base_url = validate_ollama_url(
            self.ollama_base_url,
            allow_remote=self.allow_remote_ollama,
        )
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [
            origin.strip().rstrip("/") for origin in self.cors_origins.split(",") if origin.strip()
        ]

    @property
    def allowed_host_list(self) -> list[str]:
        return [
            host.strip().lower().strip("[]")
            for host in self.allowed_hosts.split(",")
            if host.strip()
        ]

    @property
    def allowed_import_root_paths(self) -> list[Path]:
        return [
            Path(p.strip()).expanduser().resolve()
            for p in self.allowed_import_roots.split(os.pathsep)
            if p.strip()
        ]

    @property
    def db_path(self) -> Path:
        return self.data_dir / "localmind.db"

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def vectors_dir(self) -> Path:
        return self.data_dir / "vectors"

    @property
    def cache_dir(self) -> Path:
        if self.embedding_cache_dir is not None:
            return self.embedding_cache_dir.expanduser().resolve()
        return self.data_dir / "cache"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create required runtime directories under data_dir with restrictive permissions."""
        for path in (
            self.data_dir,
            self.documents_dir,
            self.vectors_dir,
            self.cache_dir,
            self.logs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
            if os.name == "posix":
                with suppress(OSError):
                    path.chmod(0o700)
