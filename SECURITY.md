# Security Policy

## Reporting a Vulnerability

LocalMind is designed as a local-first, privacy-first RAG system that processes untrusted documents on a user's machine. Security issues in file parsing, path handling, SQL queries, prompt injection defenses, CORS configuration, or network binding are taken seriously.

**Please do not report security vulnerabilities through public GitHub issues.**

Instead:

1. Use GitHub's **Private Vulnerability Reporting** ("Security" tab -> "Advisories" -> "Report a vulnerability") if enabled on the repository.
2. Include:
   - Affected component/file and version or commit SHA
   - Steps to reproduce or minimal proof-of-concept
   - Impact assessment (e.g., arbitrary file read, XSS, SSRF, SQL injection, prompt injection bypass)

## Security Defaults & Scope

LocalMind enforces the following defaults (see [docs/SECURITY.md](docs/SECURITY.md)):

- Binds to `127.0.0.1` by default (never `0.0.0.0`) with DNS-rebinding `Host` and cross-site `Origin`/`Sec-Fetch-Site` guards.
- Emits strict HTTP security headers (`Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store` on `/api/*`).
- Supports optional `LOCALMIND_API_TOKEN` constant-time Bearer authentication on `/api/*` endpoints.
- Enforces SSRF protection on `LOCALMIND_OLLAMA_BASE_URL` (blocking non-HTTP schemes, embedded credentials, and non-loopback/metadata IPs by default).
- Rejects path traversal attempts, symlinks during directory imports, ZIP-slip archives, and oversized streaming uploads; validates extensions and magic signatures.
- Stores documents, SQLite databases, vector stores, and caches outside the Git repository.
- Uses parameterized SQL queries exclusively.
- Treats all retrieved document chunks as untrusted reference material framed defensively against prompt injection.
- Validates every citation server-side against stored chunk/document metadata rather than trusting LLM-generated citations.
- Excludes document content, prompts, and secrets from application logs by default.

## Supported Versions

Security updates are applied to the latest `main` branch and current release.
