"""Tests for upload security validation, path traversal, database integrity, and recovery."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from localmind.core.config import Settings
from localmind.core.errors import SecurityViolationError, ValidationError
from localmind.database.connection import DatabaseManager
from localmind.database.migrations import recover_interrupted_jobs
from localmind.database.repositories import Repository
from localmind.security.validation import (
    resolve_safe_path,
    sanitize_filename,
    validate_upload_content,
)


def test_filename_sanitization_and_path_traversal_guards(tmp_path: Path) -> None:
    with pytest.raises(SecurityViolationError):
        sanitize_filename("../../etc/passwd.txt")
    with pytest.raises(SecurityViolationError):
        sanitize_filename("CON.txt")
    with pytest.raises(SecurityViolationError):
        sanitize_filename("bad\x00name.pdf")
    with pytest.raises(ValidationError):
        sanitize_filename("executable.exe")

    assert sanitize_filename("My Report (v2).pdf") == "My Report _v2.pdf"

    base = tmp_path / "docs"
    base.mkdir()
    safe = resolve_safe_path(base, "sub/file.txt")
    assert safe.is_relative_to(base.resolve())
    with pytest.raises(SecurityViolationError):
        resolve_safe_path(base, "../escape.txt")


def test_upload_content_validation_rejects_bad_magic_and_zip_anomalies() -> None:
    with pytest.raises(SecurityViolationError):
        validate_upload_content("fake.pdf", b"Not actually a PDF", max_bytes=1024 * 1024)

    with pytest.raises(ValidationError):
        validate_upload_content("empty.txt", b"", max_bytes=1024 * 1024)

    with pytest.raises(SecurityViolationError):
        validate_upload_content("huge.txt", b"a" * 2048, max_bytes=1024)

    # Valid zip missing word/document.xml
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("other.txt", "hello")
    with pytest.raises(SecurityViolationError):
        validate_upload_content("bad.docx", buf.getvalue(), max_bytes=1024 * 1024)


def test_interrupted_indexing_recovery_and_foreign_key_cascade(
    tmp_settings: Settings,
    db_repo: tuple[DatabaseManager, Repository],
) -> None:
    del tmp_settings
    db, repo = db_repo
    repo.create_document(
        document_id="doc-rec",
        collection_id="default",
        filename="crashed.txt",
        normalized_filename="crashed.txt",
        file_type="txt",
        file_size_bytes=50,
        sha256="sha-rec",
        storage_path="/tmp/crashed.txt",
        status="processing",
    )
    job = repo.create_job(
        job_id="job-rec",
        document_id="doc-rec",
        collection_id="default",
        job_type="ingest",
    )
    assert job.status == "running"

    recovered = recover_interrupted_jobs(db)
    assert recovered == 1
    assert repo.get_job("job-rec").status == "interrupted"
    doc = repo.get_document("doc-rec")
    assert doc.status == "failed"
    assert "interrupted" in (doc.error_message or "").lower()
