# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Build a compiled, stripped binary distribution of LocalMind (Cython + hardened frontend).

Source `.py` files under `backend/src/` stay intact for development/CI/CodeQL, while
`backend/dist-protected/` receives native compiled `.so`/`.pyd` modules with implementation
`.py` sources removed and `frontend/dist/` verified free of source maps.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
FRONTEND_DIR = REPO_ROOT / "frontend"
DIST_PROTECTED_DIR = BACKEND_DIR / "dist-protected"
STAGING_DIR = BACKEND_DIR / "build" / "protected_staging"
PRESERVED_SHIMS = {"__init__.py", "main.py"}
PRESERVED_RELPATHS = {"core/config.py"}


def _run(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> None:
    print(f"+ ({cwd.name}) {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, env=env, check=True)  # noqa: S603


def build_hardened_frontend() -> Path:
    """Build production frontend bundle and verify no .map sourcemaps exist."""
    pnpm_bin = shutil.which("pnpm") or "pnpm"
    _run([pnpm_bin, "build"], cwd=FRONTEND_DIR)

    dist_dir = FRONTEND_DIR / "dist"
    maps = list(dist_dir.rglob("*.map"))
    if maps:
        raise RuntimeError(f"Sourcemap files leaked into hardened frontend build: {maps}")
    return dist_dir


def build_compiled_backend(*, python_exe: str) -> Path:
    """Compile core LocalMind modules into native binaries inside isolated staging."""
    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)
    if DIST_PROTECTED_DIR.exists():
        shutil.rmtree(DIST_PROTECTED_DIR)

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    DIST_PROTECTED_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copytree(BACKEND_DIR / "src", STAGING_DIR / "src")
    shutil.copy2(BACKEND_DIR / "setup_protected.py", STAGING_DIR / "setup_protected.py")

    env = dict(os.environ)
    env.setdefault("CFLAGS", "-O2")
    _run(
        [python_exe, "setup_protected.py", "build_ext", "--inplace"],
        cwd=STAGING_DIR,
        env=env,
    )

    staged_pkg = STAGING_DIR / "src" / "localmind"
    out_pkg = DIST_PROTECTED_DIR / "localmind"
    copied_binaries = 0

    for item in sorted(staged_pkg.rglob("*")):
        if "__pycache__" in item.parts or not item.is_file():
            continue
        rel = item.relative_to(staged_pkg)
        dest = out_pkg / rel

        if item.suffix in {".so", ".pyd"}:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dest)
            copied_binaries += 1
        elif item.name in PRESERVED_SHIMS or rel.as_posix() in PRESERVED_RELPATHS:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dest)

    # Include hardened frontend dist for single-server production startup
    frontend_dist = FRONTEND_DIR / "dist"
    if frontend_dist.is_dir():
        shutil.copytree(frontend_dist, DIST_PROTECTED_DIR / "frontend" / "dist")

    # Verify zero compiled implementation .py files remain
    leaked_py = [
        p.relative_to(out_pkg).as_posix()
        for p in out_pkg.rglob("*.py")
        if p.name not in PRESERVED_SHIMS
        and p.relative_to(out_pkg).as_posix() not in PRESERVED_RELPATHS
    ]
    if leaked_py:
        raise RuntimeError(f"Uncompiled .py files remained in protected output: {leaked_py}")
    if copied_binaries == 0:
        raise RuntimeError("No native compiled binary modules (.so/.pyd) were produced.")

    shutil.rmtree(STAGING_DIR, ignore_errors=True)
    print(f"Protected backend ready at {DIST_PROTECTED_DIR} ({copied_binaries} native binaries).")
    return DIST_PROTECTED_DIR


def verify_protected_runtime(*, python_exe: str, protected_dir: Path) -> None:
    """Smoke-test the compiled binary package strictly without backend/src on PYTHONPATH."""
    probe = r"""
import tempfile
from pathlib import Path
from fastapi.testclient import TestClient
import localmind.core.config as cfg_mod
import localmind.ingestion.service as ing_mod
import localmind.retrieval.hybrid as hyb_mod
import localmind.security.validation as val_mod
import localmind.main as main_mod

# Confirm core proprietary modules load as native compiled binaries (.so/.pyd, not .py)
for mod in (ing_mod, hyb_mod, val_mod):
    assert not str(mod.__file__).endswith(".py"), f"Expected native binary for {mod.__name__}, got {mod.__file__}"

with tempfile.TemporaryDirectory() as td:
    cfg = cfg_mod.Settings(
        data_dir=Path(td),
        embedding_provider="hash",
        llm_provider="mock",
    )
    app = main_mod.create_app(cfg)
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200 and r.json()["status"] == "ok", r.text
        assert r.headers.get("x-content-type-options") == "nosniff"
        up = client.post(
            "/api/documents/upload",
            data={"collection_id": "default", "background": "false"},
            files=[("files", ("sec.txt", b"LocalMind compiled binary runtime verification text.", "text/plain"))],
        )
        assert up.status_code == 200 and up.json()["results"][0]["status"] == "indexed", up.text
        ask = client.post("/api/chat/ask", json={"question": "What does LocalMind verify?"})
        assert ask.status_code == 200 and len(ask.json()["citations"]) >= 1, ask.text

print("PROTECTED BINARY RUNTIME VERIFIED:", ing_mod.__file__)
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(protected_dir)
    _run([python_exe, "-c", probe], cwd=protected_dir, env=env)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build compiled/protected LocalMind artifacts")
    parser.add_argument(
        "--skip-frontend",
        action="store_true",
        help="Skip building frontend/dist before packaging protected backend",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run runtime import and FastAPI API verification on compiled binaries",
    )
    args = parser.parse_args()

    python_exe = str(BACKEND_DIR / ".venv" / "bin" / "python")
    if not Path(python_exe).is_file():
        python_exe = sys.executable

    if not args.skip_frontend:
        build_hardened_frontend()

    protected_dir = build_compiled_backend(python_exe=python_exe)
    if args.verify:
        verify_protected_runtime(python_exe=python_exe, protected_dir=protected_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
