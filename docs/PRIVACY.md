# Privacy Model & Storage Behavior

LocalMind is strictly **local-first** and **privacy-first**.

## Storage Location

By default, all runtime state is stored **outside the Git repository** under:

- **Windows 11**: `%USERPROFILE%\.localmind\` (e.g., `C:\Users\<user>\.localmind\`)
- **Linux / macOS**: `~/.localmind/`

You may override this location with `LOCALMIND_DATA_DIR`.

Directory layout inside `LOCALMIND_DATA_DIR`:

| Path | Contents |
| --- | --- |
| `localmind.db` | SQLite database (collections, document metadata, chunks, FTS5 index, conversations, settings) |
| `documents/` | Uploaded source files stored by UUID + sanitized filename |
| `vectors/` | `embeddings.npy` and `index_meta.json` vector store |
| `cache/` | Cached local embedding models (only if downloaded explicitly) |
| `logs/` | Operational logs (`localmind.log`) |

## Zero Telemetry & External Requests

- LocalMind sends **no telemetry, analytics, crash reports, or usage tracking**.
- When `LOCALMIND_EMBEDDING_AUTO_DOWNLOAD=false` (the default), LocalMind makes **no external network requests** at startup or during search/indexing.
- Explicit external network calls happen **only** when the user explicitly requests downloading an embedding model (`POST /api/models/embedding/download`) or configures a remote Ollama endpoint (`LOCALMIND_OLLAMA_BASE_URL` defaults to local `http://127.0.0.1:11434`).

## Sensitive-Data-Safe Logging

- `LOCALMIND_LOG_CONTENT=false` by default: document text, user queries, and LLM answers are not written to log files.
- `PrivacyFilter` automatically redacts secret-like `key=value` / `token=...` patterns from logs.

## Complete Deletion

Deleting a document (`DELETE /api/documents/{id}` or the Delete button in Knowledge Library) permanently removes:

1. The document row and metadata in SQLite `documents`
2. All chunk rows in `chunks`
3. All FTS5 index entries in `chunks_fts`
4. All dense vectors in `vectors/embeddings.npy` and `vectors/index_meta.json`
5. The original uploaded file under `documents/`
