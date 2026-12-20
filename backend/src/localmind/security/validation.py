# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Security validation for uploaded filenames, paths, URLs, and file contents."""

from __future__ import annotations

import io
import ipaddress
import json
import re
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from localmind.core.errors import SecurityViolationError, ValidationError

SUPPORTED_EXTENSION_MAP: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
    ".md": "markdown",
    ".markdown": "markdown",
    ".html": "html",
    ".htm": "html",
    ".csv": "csv",
    ".xlsx": "xlsx",
    ".pptx": "pptx",
    ".json": "json",
}

_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

_OFFICE_REQUIRED_ENTRIES: dict[str, str] = {
    "docx": "word/document.xml",
    "xlsx": "xl/workbook.xml",
    "pptx": "ppt/presentation.xml",
}

_SAFE_CHAR_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_SENSITIVE_DIR_PARTS = frozenset({".ssh", ".gnupg", ".aws", ".kube", ".git", ".antigem"})
_FORBIDDEN_SYSTEM_PREFIXES = ("/etc", "/proc", "/sys", "/dev")
_LOCALHOST_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_ZIP_ENTRIES = 5000


def validate_ollama_url(raw_url: str, *, allow_remote: bool = False) -> str:
    """Validate Ollama endpoint URL against schemes, embedded credentials, and SSRF targets."""
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        raise ValidationError("Ollama base URL cannot be empty.")

    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise SecurityViolationError("Ollama URL must use http or https scheme.")
    if parsed.username is not None or parsed.password is not None:
        raise SecurityViolationError("Ollama URL must not embed credentials.")
    if parsed.query or parsed.fragment:
        raise SecurityViolationError("Ollama URL must not contain query strings or fragments.")
    if not parsed.hostname:
        raise ValidationError("Ollama URL is missing a valid hostname.")

    host = parsed.hostname.strip().lower()

    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified:
            raise SecurityViolationError(
                f"Blocked link-local or non-routable IP target '{host}' in Ollama URL."
            )
        if not allow_remote and not ip_obj.is_loopback:
            raise SecurityViolationError(
                f"Remote Ollama IP '{host}' blocked unless allow_remote_ollama is enabled."
            )
    elif not allow_remote and host not in _LOCALHOST_HOSTNAMES:
        raise SecurityViolationError(
            f"Remote Ollama host '{host}' blocked unless allow_remote_ollama is enabled."
        )

    return cleaned


def validate_import_directory(
    directory_path: str | Path,
    *,
    allowed_roots: list[Path] | None = None,
) -> Path:
    """Validate a directory import target against traversal, sensitive dirs, and roots."""
    raw = str(directory_path)
    if not raw.strip() or "\x00" in raw:
        raise SecurityViolationError("Invalid directory path.")

    target_dir = Path(directory_path).expanduser().resolve()
    if not target_dir.is_dir():
        raise ValidationError(f"Directory does not exist: {directory_path}")

    posix_str = target_dir.as_posix()
    for prefix in _FORBIDDEN_SYSTEM_PREFIXES:
        if posix_str == prefix or posix_str.startswith(f"{prefix}/"):
            raise SecurityViolationError("Importing from system directories is not permitted.")

    if any(part.lower() in _SENSITIVE_DIR_PARTS for part in target_dir.parts):
        raise SecurityViolationError(
            "Importing from sensitive configuration or key directories is not permitted."
        )

    if allowed_roots:
        resolved_roots = [root.expanduser().resolve() for root in allowed_roots]
        if not any(target_dir.is_relative_to(root) for root in resolved_roots):
            raise SecurityViolationError("Directory lies outside permitted import roots.")

    return target_dir


async def read_upload_bounded(
    upload: Any,
    *,
    max_bytes: int,
    chunk_size: int = 1024 * 1024,
) -> bytes:
    """Stream an UploadFile in bounded chunks and abort early if max_bytes is exceeded."""
    chunks: list[bytes] = []
    total = 0
    while True:
        piece = await upload.read(chunk_size)
        if not piece:
            break
        total += len(piece)
        if total > max_bytes:
            raise SecurityViolationError(
                f"File exceeds maximum allowed size of {max(1, max_bytes // (1024 * 1024))} MB."
            )
        chunks.append(piece)
    return b"".join(chunks)


def sanitize_filename(raw_filename: str) -> str:
    """Validate and sanitize an uploaded filename, blocking traversal and reserved names."""
    if not raw_filename or "\x00" in raw_filename:
        raise SecurityViolationError("Invalid filename.")

    normalized_slashes = raw_filename.replace("\\", "/")
    parts = [part for part in normalized_slashes.split("/") if part]
    if not parts or ".." in parts:
        raise SecurityViolationError("Path traversal detected in filename.")

    leaf = parts[-1].strip()
    if leaf in {"", ".", ".."}:
        raise SecurityViolationError("Invalid filename.")

    stem = Path(leaf).stem
    suffix = Path(leaf).suffix.lower()

    if stem.upper() in _WINDOWS_RESERVED_NAMES:
        raise SecurityViolationError(f"Reserved filename is not allowed: {leaf}")

    if suffix not in SUPPORTED_EXTENSION_MAP:
        raise ValidationError(
            f"Unsupported file type '{suffix or '(none)'}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSION_MAP))}"
        )

    safe_stem = _SAFE_CHAR_RE.sub("_", stem).strip(" ._") or "document"
    return f"{safe_stem[:160]}{suffix}"


def resolve_safe_path(base_dir: Path, candidate: str | Path) -> Path:
    """Resolve a path and enforce containment within base_dir."""
    if "\x00" in str(candidate):
        raise SecurityViolationError("Null byte detected in path.")
    base_resolved = base_dir.expanduser().resolve()
    candidate_path = Path(candidate)
    if not candidate_path.is_absolute():
        target = (base_resolved / candidate_path).resolve()
    else:
        target = candidate_path.expanduser().resolve()

    if not target.is_relative_to(base_resolved):
        raise SecurityViolationError(
            "Access denied: path escapes permitted directory.",
            details={"base_dir": str(base_resolved)},
        )
    return target


def validate_upload_content(
    filename: str,
    content: bytes,
    *,
    max_bytes: int,
    max_uncompressed_bytes: int = 150 * 1024 * 1024,
) -> str:
    """Verify file size, extension, magic bytes, and structural integrity.

    Returns the canonical normalized file type string.
    """
    safe_name = sanitize_filename(filename)
    suffix = Path(safe_name).suffix.lower()
    file_type = SUPPORTED_EXTENSION_MAP[suffix]

    if not content:
        raise ValidationError("Uploaded file is empty.")
    if len(content) > max_bytes:
        raise SecurityViolationError(
            f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
        )

    if file_type == "pdf":
        _validate_pdf_bytes(content)
    elif file_type in _OFFICE_REQUIRED_ENTRIES:
        _validate_ooxml_zip(
            content,
            required_member=_OFFICE_REQUIRED_ENTRIES[file_type],
            max_uncompressed_bytes=max_uncompressed_bytes,
            file_type=file_type,
        )
    elif file_type == "json":
        _validate_json_bytes(content)
    else:
        _validate_text_bytes(content)

    return file_type


def _validate_pdf_bytes(content: bytes) -> None:
    if b"%PDF-" not in content[:1024]:
        raise SecurityViolationError("Invalid PDF signature: missing %PDF- header.")


def _validate_ooxml_zip(
    content: bytes,
    *,
    required_member: str,
    max_uncompressed_bytes: int,
    file_type: str,
) -> None:
    if not content.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        raise SecurityViolationError(f"Invalid {file_type.upper()} archive header.")
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            infos = archive.infolist()
            if len(infos) > _MAX_ZIP_ENTRIES:
                raise SecurityViolationError(
                    f"{file_type.upper()} archive entry count exceeds safety threshold."
                )
            names: set[str] = set()
            total_uncompressed = 0
            for info in infos:
                if info.file_size < 0 or info.compress_size < 0:
                    raise SecurityViolationError(f"Invalid entry sizes in {file_type.upper()}.")
                entry_norm = info.filename.replace("\\", "/")
                if entry_norm.startswith("/") or ".." in entry_norm.split("/") or ":" in entry_norm:
                    raise SecurityViolationError(
                        f"Path traversal entry detected inside {file_type.upper()} archive."
                    )
                names.add(info.filename)
                total_uncompressed += info.file_size
            if total_uncompressed > max_uncompressed_bytes:
                raise SecurityViolationError(
                    f"{file_type.upper()} archive uncompressed size exceeds safety limit."
                )
            if len(content) > 0 and total_uncompressed / max(len(content), 1) > 100:
                raise SecurityViolationError(
                    f"{file_type.upper()} archive compression ratio exceeds safety threshold."
                )
            if required_member not in names:
                raise SecurityViolationError(
                    f"Invalid {file_type.upper()} document: missing '{required_member}'."
                )
    except zipfile.BadZipFile as exc:
        raise SecurityViolationError(f"Corrupted {file_type.upper()} archive.") from exc


def _validate_json_bytes(content: bytes) -> None:
    if b"\x00" in content:
        raise SecurityViolationError("Binary null bytes found in JSON file.")
    try:
        text = content.decode("utf-8-sig")
        json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Invalid JSON document: {exc}") from exc


def _validate_text_bytes(content: bytes) -> None:
    if b"\x00" in content:
        raise SecurityViolationError("Binary null bytes found in text-based upload.")
    try:
        content.decode("utf-8")
    except UnicodeDecodeError:
        try:
            content.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise ValidationError("Text document could not be decoded safely.") from exc
