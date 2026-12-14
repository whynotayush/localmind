"""Optional integration tests requiring locally cached FastEmbed ONNX model and/or running Ollama.

Run explicitly with:
    pytest -m integration
Skipped automatically during ordinary offline CI runs (`pytest -m "not integration"`).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from localmind.core.config import Settings
from localmind.database.connection import DatabaseManager
from localmind.database.migrations import run_migrations
from localmind.database.repositories import Repository
from localmind.embeddings.service import EmbeddingService
from localmind.generation.base import ChatMessage
from localmind.generation.ollama_provider import OllamaProvider


@pytest.mark.integration
def test_real_fastembed_local_cache(tmp_path: Path) -> None:
    default_cache = Path.home() / ".localmind" / "cache"
    cfg = Settings(
        data_dir=tmp_path / "int_data",
        embedding_provider="fastembed",
        embedding_cache_dir=default_cache if default_cache.exists() else None,
        embedding_auto_download=os.getenv("LOCALMIND_TEST_ALLOW_DOWNLOAD", "false").lower()
        == "true",
    )
    cfg.ensure_directories()
    db = DatabaseManager(cfg.db_path)
    run_migrations(db)
    emb = EmbeddingService(cfg, Repository(db))
    if not emb.provider.is_model_available_locally() and not cfg.embedding_auto_download:
        pytest.skip("Real FastEmbed ONNX model not downloaded locally.")
    vec = emb.embed_query("LocalMind privacy-first RAG architecture")
    assert vec.shape == (emb.provider.dimension,)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_ollama_connection_and_generation() -> None:
    base_url = os.getenv("LOCALMIND_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    model = os.getenv("LOCALMIND_OLLAMA_MODEL", "llama3.2:3b")
    provider = OllamaProvider(base_url=base_url, model_name=model)
    status = await provider.check_connection()
    if not status["available"]:
        pytest.skip(f"Ollama server not running at {base_url}")
    if not status["selected_model_installed"]:
        pytest.skip(f"Model {model} not installed in Ollama")
    answer = await provider.generate(
        [ChatMessage(role="user", content="Reply with one word: ready")],
        timeout=30.0,
    )
    assert len(answer) > 0
