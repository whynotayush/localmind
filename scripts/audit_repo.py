# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Repository security, privacy, copyright, and GitHub publication-readiness audit script."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS Access Key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "API / GitHub / Slack / Stripe Secret Token",
        re.compile(
            r"\b(sk-[A-Za-z0-9_-]{20,}|sk_live_[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})\b"
        ),
    ),
    (
        "Private Key Header",
        re.compile(r"-----BEGIN (RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"),
    ),
)

FORBIDDEN_FILENAMES = {
    ".env",
    "localmind.db",
    "embeddings.npy",
    "index_meta.json",
}

FORBIDDEN_EXTENSIONS = {
    ".db",
    ".sqlite",
    ".sqlite3",
    ".onnx",
    ".gguf",
    ".safetensors",
    ".npy",
    ".npz",
    ".pem",
    ".key",
    ".p12",
}

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
}


def iter_repo_files(root: Path) -> list[Path]:
    """Return tracked files when inside Git, otherwise non-ignored workspace files."""
    if (root / ".git").exists():
        git_exe = shutil.which("git")
        if git_exe is not None:
            try:
                proc = subprocess.run(  # noqa: S603
                    [git_exe, "ls-files", "-z"],
                    cwd=root,
                    capture_output=True,
                    check=True,
                )
                paths = []
                for entry in proc.stdout.split(b"\x00"):
                    if entry:
                        p = root / entry.decode("utf-8", errors="replace")
                        if p.is_file():
                            paths.append(p)
                return paths
            except subprocess.SubprocessError:
                pass

    files: list[Path] = []
    for path in root.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def audit_repository(root: Path, *, max_file_mb: float = 2.0) -> list[str]:
    issues: list[str] = []
    max_bytes = int(max_file_mb * 1024 * 1024)

    for path in iter_repo_files(root):
        rel = path.relative_to(root).as_posix()

        if path.name in FORBIDDEN_FILENAMES:
            issues.append(f"Forbidden runtime/secret file present in repo scope: {rel}")
        if path.suffix.lower() in FORBIDDEN_EXTENSIONS:
            issues.append(f"Forbidden binary/database/key extension in repo scope: {rel}")

        if path.suffix.lower() in {
            ".pdf",
            ".docx",
            ".xlsx",
            ".pptx",
        } and not rel.startswith("backend/tests/fixtures/"):
            issues.append(f"Document binary outside tests/fixtures/: {rel}")

        size = path.stat().st_size
        if size > max_bytes and rel != "frontend/pnpm-lock.yaml":
            issues.append(
                f"Oversized file ({size / (1024 * 1024):.2f} MB > {max_file_mb} MB): {rel}"
            )

        # Skip binary files for text scans
        if path.suffix.lower() in {
            ".png",
            ".jpg",
            ".jpeg",
            ".ico",
            ".woff2",
            ".pdf",
            ".docx",
            ".xlsx",
            ".pptx",
        }:
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        if rel != "scripts/audit_repo.py":
            for label, pattern in SECRET_PATTERNS:
                if pattern.search(text):
                    issues.append(f"Potential secret ({label}) detected in {rel}")

        # Ensure default API binding never accidentally defaults to 0.0.0.0 in source/config
        if rel.startswith("backend/src/") or rel == ".env.example":
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                if "0.0.0.0" in stripped:  # noqa: S104
                    issues.append(f"Unsafe 0.0.0.0 host binding found in {rel}")
                    break

        # Enforce Copyright notices across tracked application source files
        if (rel.startswith("backend/src/localmind/") and path.suffix == ".py") or (
            rel.startswith("frontend/src/") and path.suffix in {".ts", ".tsx", ".css"}
        ):
            header_slice = "\n".join(text.splitlines()[:3])
            if "Copyright (c) 2026 whynotayush" not in header_slice:
                issues.append(f"Missing All-Rights-Reserved copyright header in {rel}")

        # Ensure Vite production configuration never enables source maps
        if rel == "frontend/vite.config.ts" and re.search(
            r"sourcemap\s*:\s*(true|['\"]inline['\"])", text
        ):
            issues.append("frontend/vite.config.ts must keep sourcemap disabled (false)")

    return issues


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit LocalMind repository for security and hygiene"
    )
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any issue is found")
    args = parser.parse_args()

    issues = audit_repository(REPO_ROOT)
    if not issues:
        print("Repository audit passed: 0 security, privacy, or hygiene issues found.")
        return 0

    print("Repository audit found issues:")
    for issue in issues:
        print(f"  - {issue}")
    return 1 if args.strict or issues else 0


if __name__ == "__main__":
    sys.exit(main())
