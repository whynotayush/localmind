# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""LocalMind FastAPI application entrypoint."""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from localmind import __version__
from localmind.api.deps import AppContainer
from localmind.api.routes import chat, collections, documents, health, search
from localmind.api.routes import settings as settings_routes
from localmind.core.config import Settings
from localmind.core.errors import LocalMindError

_API_CSP = "default-src 'none'; frame-ancestors 'none'"
_UI_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)


def _extract_hostname(raw_host: str) -> str:
    host = raw_host.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        return host[1:end] if end != -1 else host.strip("[]")
    return host.split(":", 1)[0]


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
        allow_headers=["Content-Type", "Accept", "Authorization"],
    )

    loopback_bound = cfg.host.strip().lower() in {"127.0.0.1", "localhost", "::1"}
    allowed_hosts = set(cfg.allowed_host_list)
    allowed_origins = {o.lower() for o in cfg.cors_origin_list}

    def _with_security_headers(response: Response, path: str) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
        )
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        if path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store, max-age=0")
            response.headers.setdefault("Pragma", "no-cache")
            response.headers.setdefault("Content-Security-Policy", _API_CSP)
        elif path not in {"/docs", "/docs/oauth2-redirect", "/redoc"} and not path.startswith(
            "/openapi"
        ):
            response.headers.setdefault("Content-Security-Policy", _UI_CSP)
        return response

    @app.middleware("http")
    async def security_hardening_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        path = request.url.path
        host_header = request.headers.get("host", "")
        if loopback_bound and host_header:
            req_hostname = _extract_hostname(host_header)
            if req_hostname not in allowed_hosts:
                resp = JSONResponse(
                    status_code=403,
                    content={
                        "error": "security_violation",
                        "message": "Blocked disallowed Host header.",
                        "details": {},
                    },
                )
                return _with_security_headers(resp, path)

        if (
            path.startswith("/api/")
            and path != "/api/health"
            and request.method in {"POST", "PUT", "PATCH", "DELETE"}
        ):
            fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
            if fetch_site == "cross-site":
                resp = JSONResponse(
                    status_code=403,
                    content={
                        "error": "security_violation",
                        "message": "Cross-site state-changing API requests are blocked.",
                        "details": {},
                    },
                )
                return _with_security_headers(resp, path)

            origin = request.headers.get("origin", "").strip().rstrip("/").lower()
            if origin:
                same_origin_http = f"http://{host_header.strip().lower()}" if host_header else ""
                same_origin_https = f"https://{host_header.strip().lower()}" if host_header else ""
                if origin not in allowed_origins and origin not in {
                    same_origin_http,
                    same_origin_https,
                }:
                    resp = JSONResponse(
                        status_code=403,
                        content={
                            "error": "security_violation",
                            "message": "Blocked disallowed request Origin.",
                            "details": {},
                        },
                    )
                    return _with_security_headers(resp, path)

        if (
            cfg.api_token
            and path.startswith("/api/")
            and path != "/api/health"
            and request.method != "OPTIONS"
        ):
            auth_header = request.headers.get("authorization", "")
            scheme, _, token = auth_header.partition(" ")
            if scheme.lower() != "bearer" or not hmac.compare_digest(token.strip(), cfg.api_token):
                resp = JSONResponse(
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                    content={
                        "error": "unauthorized",
                        "message": "Valid Bearer API token required.",
                        "details": {},
                    },
                )
                return _with_security_headers(resp, path)

        response = await call_next(request)
        return _with_security_headers(response, path)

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
    main_file = Path(__file__).resolve()
    frontend_dist = next(
        (
            candidate
            for candidate in (
                main_file.parents[1] / "frontend" / "dist",
                main_file.parents[3] / "frontend" / "dist",
            )
            if candidate.is_dir()
        ),
        main_file.parents[3] / "frontend" / "dist",
    )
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
