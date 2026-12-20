# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Health, dashboard stats, and system diagnostics routes."""

from __future__ import annotations

import os
import platform
import shutil
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends

from localmind import __version__
from localmind.api.deps import AppContainer, get_container
from localmind.api.schemas import serialize_dataclass

router = APIRouter(tags=["system"])


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _process_memory_mb() -> float | None:
    status_file = Path("/proc/self/status")
    if status_file.is_file():
        for line in status_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / 1024.0, 2)
    return None


@router.get("/api/health")
async def health(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "host_binding": container.settings.host,
        "fts5_available": container.db.check_fts5_available(),
        "recovered_interrupted_jobs": container.recovered_jobs,
        "token_auth_enabled": bool(container.settings.api_token),
    }


@router.get("/api/stats")
async def stats(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    db_stats = container.repo.get_stats()
    embedding_status = container.embeddings.get_status(vector_count=container.vector_store.count)
    llm_status = await container.generation.provider.check_connection()
    jobs = [serialize_dataclass(j) for j in container.repo.list_jobs(limit=10)]
    collections = [serialize_dataclass(c) for c in container.repo.list_collections()]
    return {
        "counts": db_stats,
        "vector_index": {
            "count": container.vector_store.count,
            "dimension": container.vector_store.dimension,
        },
        "embedding": embedding_status,
        "llm": llm_status,
        "recent_jobs": jobs,
        "collections": collections,
    }


@router.get("/api/diagnostics")
async def diagnostics(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    disk = shutil.disk_usage(container.settings.data_dir)
    llm_status = await container.generation.provider.check_connection()
    embedding_status = container.embeddings.get_status(vector_count=container.vector_store.count)
    return {
        "app": {
            "version": __version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "pid": os.getpid(),
            "process_rss_mb": _process_memory_mb(),
        },
        "privacy": {
            "localhost_only_default": container.settings.host in {"127.0.0.1", "localhost", "::1"},
            "host_binding": container.settings.host,
            "log_content": container.settings.log_content,
            "telemetry_enabled": False,
            "auto_download_models": container.settings.embedding_auto_download,
            "token_auth_enabled": bool(container.settings.api_token),
            "ollama_ssrf_guard": not container.settings.allow_remote_ollama,
            "security_headers_enabled": True,
        },
        "storage": {
            "data_dir": str(container.settings.data_dir),
            "db_size_bytes": container.settings.db_path.stat().st_size
            if container.settings.db_path.exists()
            else 0,
            "documents_size_bytes": _dir_size_bytes(container.settings.documents_dir),
            "vectors_size_bytes": _dir_size_bytes(container.settings.vectors_dir),
            "cache_size_bytes": _dir_size_bytes(container.settings.cache_dir),
            "disk_free_gb": round(disk.free / (1024**3), 2),
        },
        "database": {
            "sqlite_version": sqlite3.sqlite_version,
            "fts5_available": container.db.check_fts5_available(),
            "schema_version": container.migration_info["schema_version"],
            "recovered_interrupted_jobs": container.recovered_jobs,
        },
        "vector_index": {
            "count": container.vector_store.count,
            "dimension": container.vector_store.dimension,
            "scan_block_size": container.vector_store.scan_block_size,
        },
        "embedding": embedding_status,
        "llm": llm_status,
    }
