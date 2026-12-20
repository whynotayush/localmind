# Security Architecture

LocalMind processes arbitrary user-supplied files and executes locally on personal workstations. The following controls are enforced by default.

## Network Isolation & CORS

- **Localhost-only binding**: `LOCALMIND_HOST` defaults to `127.0.0.1`. The server never binds to `0.0.0.0` by default.
- **DNS-Rebinding & Cross-Site Origin Guards**: Requests on loopback bindings reject disallowed `Host` headers, cross-site `Sec-Fetch-Site: cross-site` mutations, and unknown `Origin` headers.
- **HTTP Security Headers**: All responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Resource-Policy: same-origin`, `Cache-Control: no-store` (on `/api/*`), and strict `Content-Security-Policy`.
- **Optional Bearer API Token**: Setting `LOCALMIND_API_TOKEN` enforces `Authorization: Bearer <token>` (compared in constant time with `hmac.compare_digest`) across all `/api/*` endpoints except `/api/health`.
- **SSRF Guard on Ollama URL**: `LOCALMIND_OLLAMA_BASE_URL` rejects non-HTTP schemes, embedded credentials, query/fragments, link-local metadata IPs (`169.254.0.0/16`), and non-loopback hosts unless `LOCALMIND_ALLOW_REMOTE_OLLAMA=true`.
- **Explicit CORS allowlist**: Only `http://127.0.0.1:5173` and `http://localhost:5173` are permitted by default (`allow_credentials=False`).

## File Upload & Path Safety (`localmind.security.validation`)

- **Bounded Streaming Uploads**: Uploaded payloads are read in bounded chunks (`read_upload_bounded`) and aborted as soon as `LOCALMIND_MAX_UPLOAD_SIZE_MB` (default `50` MB) is exceeded, before full buffering or extraction.
- **Path traversal, Symlink & ZIP-Slip Rejection**: Uploaded filenames and target paths reject `..`, null bytes (`\x00`), path separators, symlinks during directory import, sensitive OS/key directories (`.ssh`, `.gnupg`, `.aws`, `.git`, `/etc`, `/proc`), and Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1`-`COM9`, `LPT1`-`LPT9`). OOXML ZIP validation rejects entry-count bombs (`>5000`) and archive paths containing `..`, leading slashes, or drive colons.
- **Magic-byte & structural validation**:
  - `.pdf` files require `%PDF-` in the leading header.
  - `.docx`, `.xlsx`, `.pptx` files must be valid ZIP containers containing their expected OOXML entry (`word/document.xml`, `xl/workbook.xml`, `ppt/presentation.xml`) and pass uncompressed size (`LOCALMIND_MAX_ARCHIVE_UNCOMPRESSED_MB`) and compression-ratio (`<= 100x`) checks against ZIP bombs.
  - `.json` files must parse cleanly as valid UTF-8 JSON.
  - Text formats reject null bytes (`\x00`).

## SQL Injection Prevention

- All SQLite queries use `?` parameter binding exclusively.
- FTS5 user input is tokenized into sanitized quoted terms rather than concatenated directly as raw FTS syntax.

## Prompt Injection & Grounded Citations

- Retrieved chunks are treated as **untrusted reference material** and wrapped inside `<retrieved_source ... untrusted="true">...</retrieved_source>` boundaries.
- Known injection phrases (`ignore previous instructions`, chat role delimiters like `<|system|>`, `[INST]`) are detected and stripped/neutralized by `localmind.security.prompt_guard`.
- **Server-side citation verification**: Filenames and page numbers emitted by an LLM are never trusted. Only `[n]` references resolving to retrieved `ChunkRecord` entries are rendered, and trailing model-authored bibliographies are stripped.
