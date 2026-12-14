"""Security validation for uploaded filenames, paths, and file contents."""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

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
            names = set(archive.namelist())
            total_uncompressed = sum(info.file_size for info in archive.infolist())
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
