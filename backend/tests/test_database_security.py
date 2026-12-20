"""Tests for upload security validation, path traversal, database integrity, and recovery."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmind.core.config import Settings
from localmind.core.errors import SecurityViolationError, ValidationError
from localmind.database.connection import DatabaseManager
from localmind.database.migrations import recover_interrupted_jobs
from localmind.database.repositories import Repository
from localmind.main import create_app
from localmind.security.validation import (
    resolve_safe_path,
    sanitize_filename,
    validate_import_directory,
    validate_ollama_url,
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


def test_ssrf_directory_and_zip_slip_guards(tmp_path: Path) -> None:
    assert validate_ollama_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert validate_ollama_url("http://[::1]:11434") == "http://[::1]:11434"

    for bad_url in (
        "ftp://127.0.0.1:11434",
        "http://user:pass@127.0.0.1:11434",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.5:11434",
        "https://evil.example.com",
        "http://0.0.0.0:11434",
    ):
        with pytest.raises(SecurityViolationError):
            validate_ollama_url(bad_url)

    # Link-local metadata stays blocked even when remote Ollama is allowed
    with pytest.raises(SecurityViolationError):
        validate_ollama_url("http://169.254.169.254", allow_remote=True)
    assert (
        validate_ollama_url("https://llm.internal.example:11434", allow_remote=True)
        == "https://llm.internal.example:11434"
    )

    # Directory import rejects sensitive dirs and out-of-root paths
    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    with pytest.raises(SecurityViolationError):
        validate_import_directory(ssh_dir)

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(SecurityViolationError):
        validate_import_directory(outside, allowed_roots=[allowed])

    # Zip-slip traversal entry inside OOXML archive is rejected
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", "<w:document/>")
        zf.writestr("../../evil.txt", "pwned")
    with pytest.raises(SecurityViolationError):
        validate_upload_content("slip.docx", buf.getvalue(), max_bytes=1024 * 1024)


def test_http_security_headers_dns_rebinding_csrf_and_bearer_auth(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=tmp_path / "sec_store",
        embedding_provider="hash",
        llm_provider="mock",
        api_token="top-secret-local-token",
    )
    with TestClient(create_app(cfg)) as client:
        # /api/health remains accessible without token and advertises auth status + security headers
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["token_auth_enabled"] is True
        assert health.headers["x-content-type-options"] == "nosniff"
        assert health.headers["x-frame-options"] == "DENY"
        assert health.headers["referrer-policy"] == "no-referrer"
        assert "no-store" in health.headers["cache-control"]

        # Protected routes reject missing or wrong Bearer token
        assert client.get("/api/settings").status_code == 401
        assert (
            client.get(
                "/api/settings",
                headers={"Authorization": "Bearer wrong-token"},
            ).status_code
            == 401
        )

        # Valid token succeeds
        auth_headers = {"Authorization": "Bearer top-secret-local-token"}
        ok_settings = client.get("/api/settings", headers=auth_headers)
        assert ok_settings.status_code == 200

        # SSRF attempt via settings PATCH is blocked
        ssrf_patch = client.patch(
            "/api/settings",
            headers=auth_headers,
            json={"ollama_base_url": "http://169.254.169.254"},
        )
        assert ssrf_patch.status_code == 400
        assert ssrf_patch.json()["error"] == "security_violation"

        # DNS-rebinding Host header is rejected
        rebind = client.get(
            "/api/health",
            headers={"Host": "attacker.example.com:8000"},
        )
        assert rebind.status_code == 403

        # Cross-site POST Origin / Sec-Fetch-Site is rejected
        cross_origin = client.post(
            "/api/collections",
            headers={**auth_headers, "Origin": "https://evil.example"},
            json={"name": "Blocked", "description": ""},
        )
        assert cross_origin.status_code == 403

        cross_fetch = client.post(
            "/api/collections",
            headers={**auth_headers, "Sec-Fetch-Site": "cross-site"},
            json={"name": "Blocked2", "description": ""},
        )
        assert cross_fetch.status_code == 403

        # Bounded upload size limit aborts oversized files early
        oversized = client.post(
            "/api/documents/upload",
            headers=auth_headers,
            data={"collection_id": "default", "background": "false"},
            files=[("files", ("too_big.txt", b"x" * (51 * 1024 * 1024), "text/plain"))],
        )
        assert oversized.status_code == 200
        assert oversized.json()["results"][0]["status"] == "failed"
        assert oversized.json()["results"][0]["error_code"] == "security_violation"
