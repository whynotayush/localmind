"""LocalMind FastAPI application entrypoint."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from localmind import __version__
from localmind.api.deps import AppContainer
from localmind.api.routes import chat, collections, documents, health, search
from localmind.api.routes import settings as settings_routes
from localmind.core.config import Settings
from localmind.core.errors import LocalMindError


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Create and configure the LocalMind FastAPI application."""
    cfg = custom_settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container = AppContainer(cfg)
        app.state.container = container
        try:
            yield
        finally:
            container.close()

    app = FastAPI(
        title="LocalMind — Private AI Knowledge Engine",
        version=__version__,
        description="Local-first, privacy-first RAG engine built from scratch.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.exception_handler(LocalMindError)
    async def handle_domain_error(request: Request, exc: LocalMindError) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.error_code,
                "message": exc.message,
                "details": exc.details,
            },
        )

    app.include_router(health.router)
    app.include_router(collections.router)
    app.include_router(documents.router)
    app.include_router(search.router)
    app.include_router(chat.router)
    app.include_router(settings_routes.router)

    # Optionally serve built frontend bundle when running as single-server production app
    repo_root = Path(__file__).resolve().parents[3]
    frontend_dist = repo_root / "frontend" / "dist"
    if frontend_dist.is_dir():
        assets_dir = frontend_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise LocalMindError("API endpoint not found.")
            candidate = (frontend_dist / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and candidate.is_relative_to(frontend_dist.resolve())
            ):
                return FileResponse(str(candidate))
            return FileResponse(str(frontend_dist / "index.html"))

    return app


app = create_app()


def run() -> None:
    """Start LocalMind API bound safely to localhost by default."""
    cfg = Settings()
    uvicorn.run(
        "localmind.main:app",
        host=cfg.host,
        port=cfg.port,
        reload=False,
    )


if __name__ == "__main__":
    run()
