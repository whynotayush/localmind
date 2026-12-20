# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Application service container and FastAPI dependency helpers."""

from __future__ import annotations

from typing import Any

from fastapi import Request

from localmind.core.config import Settings
from localmind.core.errors import ValidationError
from localmind.core.logging import configure_logging
from localmind.database.connection import DatabaseManager
from localmind.database.migrations import recover_interrupted_jobs, run_migrations
from localmind.database.repositories import Repository
from localmind.embeddings.service import EmbeddingService
from localmind.generation.service import GenerationService
from localmind.ingestion.service import IngestionService
from localmind.retrieval.hybrid import RetrievalService
from localmind.retrieval.keyword_search import KeywordSearchEngine
from localmind.retrieval.vector_store import NumpyVectorStore
from localmind.security.validation import validate_ollama_url

_PERSISTABLE_KEYS = frozenset(
    {
        "chunk_size",
        "chunk_overlap",
        "min_chunk_chars",
        "embedding_provider",
        "embedding_model",
        "embedding_auto_download",
        "embedding_batch_size",
        "semantic_candidates",
        "keyword_candidates",
        "rrf_k",
        "final_top_k",
        "reranker_enabled",
        "reranker_provider",
        "llm_provider",
        "ollama_base_url",
        "ollama_model",
        "llm_temperature",
        "llm_timeout_seconds",
        "max_context_chars",
        "log_content",
    }
)


class AppContainer:
    """Owns all LocalMind stateful services for a given Settings instance."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()
        configure_logging(level=self.settings.log_level, logs_dir=self.settings.logs_dir)

        self.db = DatabaseManager(self.settings.db_path)
        self.migration_info = run_migrations(self.db)
        self.recovered_jobs = recover_interrupted_jobs(self.db)
        self.repo = Repository(self.db)

        # Apply persisted UI/API setting overrides stored in SQLite
        saved_overrides = self.repo.get_app_settings()
        if saved_overrides:
            filtered = {k: v for k, v in saved_overrides.items() if k in _PERSISTABLE_KEYS}
            if filtered:
                self.settings = self.settings.model_copy(update=filtered)

        self.embeddings = EmbeddingService(self.settings, self.repo)
        self.vector_store = NumpyVectorStore(self.settings.vectors_dir)
        self.keyword_engine = KeywordSearchEngine(self.db, self.repo)
        self.ingestion = IngestionService(
            settings=self.settings,
            repo=self.repo,
            embeddings=self.embeddings,
            vector_store=self.vector_store,
        )
        self.retrieval = RetrievalService(
            settings=self.settings,
            repo=self.repo,
            embeddings=self.embeddings,
            vector_store=self.vector_store,
            keyword_engine=self.keyword_engine,
        )
        self.generation = GenerationService(
            settings=self.settings,
            repo=self.repo,
            retrieval=self.retrieval,
        )

    def apply_settings_update(self, updates: dict[str, Any]) -> Settings:
        """Validate, persist, and propagate updated configuration across services."""
        clean_updates = {
            k: v for k, v in updates.items() if k in _PERSISTABLE_KEYS and v is not None
        }
        if not clean_updates:
            return self.settings

        candidate = self.settings.model_copy(update=clean_updates)
        if candidate.chunk_overlap >= candidate.chunk_size:
            raise ValidationError("chunk_overlap must be smaller than chunk_size.")
        if candidate.min_chunk_chars >= candidate.chunk_size:
            raise ValidationError("min_chunk_chars must be smaller than chunk_size.")
        if "ollama_base_url" in clean_updates:
            normalized_url = validate_ollama_url(
                candidate.ollama_base_url,
                allow_remote=candidate.allow_remote_ollama,
            )
            clean_updates["ollama_base_url"] = normalized_url
            candidate = candidate.model_copy(update={"ollama_base_url": normalized_url})

        self.repo.set_app_settings(clean_updates)
        self.settings = candidate
        self.embeddings.reconfigure(candidate)
        self.ingestion.reconfigure(candidate)
        self.retrieval.settings = candidate
        self.generation.reconfigure(candidate)
        return self.settings

    def close(self) -> None:
        self.embeddings.provider.unload()


def get_container(request: Request) -> AppContainer:
    """FastAPI dependency extracting AppContainer from app.state."""
    container: AppContainer = request.app.state.container
    return container
