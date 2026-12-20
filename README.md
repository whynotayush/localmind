# LocalMind — Private AI Knowledge Engine

LocalMind is a local-first, privacy-first Retrieval-Augmented Generation (RAG) engine built from scratch in Python and TypeScript for CPU-only hardware (8 GB RAM target). It indexes local documents into SQLite (with FTS5 BM25 keyword search) and a memory-mapped NumPy cosine vector store, fuses rankings via Reciprocal Rank Fusion (RRF), optionally reranks results, and generates citation-verified answers through a local Ollama LLM.

> **License Status**: Proprietary / All Rights Reserved (`Copyright (c) 2026 whynotayush`, see [LICENSE](LICENSE)). Public repository visibility does not grant permission to copy, modify, reverse-engineer, or distribute this codebase until an explicit license is chosen by the repository owner.

---

## Key Features

- **Built From Scratch**: Core chunking, vector storage, keyword search, RRF fusion, context construction, prompt-injection fencing, citation verification, and IR evaluation are implemented directly without LangChain or LlamaIndex.
- **9 Document Formats**: Supports **PDF**, **DOCX**, **TXT**, **Markdown**, **HTML**, **CSV**, **XLSX**, **PPTX**, and **JSON**, preserving page numbers, slide numbers, sheet names, and section headings.
- **Scanned PDF Detection**: Detects image-only PDFs with insufficient selectable text and rejects silent indexing with an explicit OCR explanation.
- **Hybrid Retrieval + RRF**: Runs independent dense NumPy cosine search and SQLite FTS5 BM25 keyword search (with a tested pure-Python Okapi BM25 fallback), fusing ranks via Reciprocal Rank Fusion ($k=60$).
- **Optional CPU Reranking**: Supports configurable lexical overlap/bigram reranking and optional local cross-encoder reranking with automatic fallback.
- **LLM-Optional Architecture**: Document upload, extraction, indexing, semantic search, keyword search, and hybrid retrieval work completely without an LLM installed.
- **Server-Side Citation Verification**: Maps `[n]` answer markers strictly against retrieved SQLite chunk metadata; fabricated references and model-authored source lists are stripped.
- **Privacy & Security by Default**: Binds to `127.0.0.1`, stores user documents/databases/vectors outside the Git repository (`~/.localmind`), avoids automatic large-model downloads, disables telemetry, and omits document content from logs.

---

## Architecture

```mermaid
flowchart LR
    Docs[Documents<br/>PDF, DOCX, XLSX, PPTX, MD, HTML, CSV, JSON, TXT] --> Val[Security Validation<br/>Magic Bytes, ZIP Guard, Path Safety]
    Val --> Ext[Text & Structure Extraction]
    Ext --> Chk[Boundary-Aware Chunking]
    Chk --> Emb[Embedding Engine<br/>FastEmbed ONNX / Hash Fallback]
    Chk --> FTS[SQLite FTS5 BM25 Index]
    Emb --> Vec[NumPy mmap Vector Store]
    Vec --> RRF[Reciprocal Rank Fusion]
    FTS --> RRF
    RRF --> Rerank[Optional Reranker]
    Rerank --> Ctx[Untrusted Context Builder]
    Ctx --> LLM[Local Ollama LLM]
    LLM --> Cite[Server-Side Citation Validator]
    Cite --> UI[React + TypeScript Web UI]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/RETRIEVAL.md](docs/RETRIEVAL.md) for deep architectural details.

---

## Technology Stack

- **Backend**: Python 3.12+ (3.11+ supported), FastAPI, Pydantic, Pydantic Settings, SQLite (WAL + FTS5), NumPy, Uvicorn, HTTPX
- **Document Extraction**: `pypdf`, `pdfplumber`, `python-docx`, `openpyxl`, `python-pptx`, `beautifulsoup4`, `lxml`
- **Embeddings**: FastEmbed / ONNX Runtime CPU (`BAAI/bge-small-en-v1.5` default) + deterministic `hash` offline mode
- **Generation**: Local Ollama REST API (`/api/chat`, `/api/tags`, NDJSON streaming)
- **Frontend**: React 18, TypeScript, Vite, Lucide Icons, custom CSS

---

## Installation & Startup

### Windows 11 (PowerShell)

```powershell
git clone https://github.com/<your-username>/localmind.git
cd localmind
.\scripts\setup.ps1
.\scripts\dev.ps1
```

### Linux / macOS

```bash
git clone https://github.com/<your-username>/localmind.git
cd localmind
chmod +x scripts/setup.sh scripts/dev.sh
./scripts/setup.sh
./scripts/dev.sh
```

### Manual Localhost Startup

**Backend (`127.0.0.1:8000`):**

```bash
cd backend
python -m venv .venv
# Activate virtual environment, then:
pip install -e ".[embeddings,dev]"
uvicorn localmind.main:app --host 127.0.0.1 --port 8000
```

**Frontend (`127.0.0.1:5173`):**

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

Or build the frontend once (`pnpm build`) and serve both UI and API from `uvicorn localmind.main:app --host 127.0.0.1 --port 8000` at `http://127.0.0.1:8000`.

---

## Local Model Configuration

Copy `.env.example` to `.env` to customize settings:

1. **Embeddings (CPU-First)**:
   - Default model: `BAAI/bge-small-en-v1.5` (384 dimensions, ~67 MB ONNX).
   - Automatic downloads are **disabled by default** (`LOCALMIND_EMBEDDING_AUTO_DOWNLOAD=false`). Download explicitly via **Settings -> Download Model** or `POST /api/models/embedding/download`.
   - For zero-download offline testing or environments without model weights, set `LOCALMIND_EMBEDDING_PROVIDER=hash`.
   - Supported multilingual alternatives include `intfloat/multilingual-e5-small` and `BAAI/bge-m3`. Switching models requires running **Reindex All** so incompatible dimensions are never mixed.
2. **Local LLM (Ollama)**:
   - Install [Ollama](https://ollama.com/) locally and pull a lightweight model suited for 8 GB RAM, such as:
     ```bash
     ollama pull llama3.2:3b
     ```
   - Ensure Ollama is listening on `http://127.0.0.1:11434`.
   - Set `LOCALMIND_LLM_PROVIDER=none` to run strictly in retrieval-only mode.

---

## API Overview

Interactive OpenAPI documentation is available locally at `http://127.0.0.1:8000/docs` when the backend is running.

| Method & Path | Purpose |
| --- | --- |
| `GET /api/health` | Service health, host binding, FTS5 status, recovered jobs count |
| `GET /api/stats` | Indexed documents, collections, chunks, embedding & LLM status |
| `GET /api/diagnostics` | Runtime memory, SQLite/vector storage sizes, privacy flags |
| `GET/POST/DELETE /api/collections` | Manage document collections |
| `POST /api/documents/upload` | Multi-file upload (`collection_id`, optional `background=true`) |
| `POST /api/documents/import-directory` | Import supported documents from a local folder |
| `GET /api/documents/{id}/preview` | View document metadata and extracted chunks |
| `POST /api/documents/{id}/reindex` | Re-extract, re-chunk, and re-embed a document |
| `POST /api/documents/reindex-all` | Rebuild all chunks, FTS5 rows, and vectors |
| `DELETE /api/documents/{id}` | Permanently delete document from SQLite, FTS5, vectors, and disk |
| `POST /api/search` | Search in `hybrid`, `semantic`, or `keyword` mode with diagnostics |
| `POST /api/chat/ask` & `POST /api/chat/stream` | Grounded RAG answers & SSE streaming with verified citations |
| `GET/PATCH /api/settings` | Inspect and persist runtime settings |
| `GET/POST /api/models/embedding*` | Inspect embedding status, download model explicitly, clear cache |
| `GET /api/models/llm` | Detect Ollama connection and list installed models |

---

## Privacy & Storage Behavior

- All uploaded files, SQLite databases (`localmind.db`), NumPy vector indexes (`embeddings.npy`), model caches, and logs are stored **outside the Git repository** in `LOCALMIND_DATA_DIR` (defaults to `~/.localmind` / `%USERPROFILE%\.localmind`).
- Zero analytics, crash telemetry, or hidden cloud calls.
- Document text and user queries are omitted from logs (`LOCALMIND_LOG_CONTENT=false`).
- Full details: [docs/PRIVACY.md](docs/PRIVACY.md) and [docs/SECURITY.md](docs/SECURITY.md).

---

## Testing & Verification

### Offline Automated Test Suite

```bash
cd backend
ruff check src tests
ruff format --check src tests
mypy src
pytest -m "not integration" --cov=localmind --cov-report=term-missing
```

```bash
cd frontend
pnpm lint
pnpm exec tsc --noEmit
pnpm test
pnpm build
```

```bash
python scripts/audit_repo.py --strict
```

### Measured Retrieval Benchmark (10 Queries, K=3, ARM CPU)

Run `python scripts/evaluate_retrieval.py --k 3 --provider hash` (offline) or `--provider fastembed` (cached `BAAI/bge-small-en-v1.5` quantized ONNX) to reproduce locally:

**Offline `hash` Provider (`hash-384`):**

| Mode | Recall@3 | Precision@3 | MRR | nDCG@3 | Mean Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `keyword` (SQLite FTS5 BM25) | 1.0000 | 0.5833 | 1.0000 | 0.9920 | 7.392 |
| `semantic` (NumPy cosine, hash-384) | 0.9500 | 0.3333 | 1.0000 | 0.9613 | 3.471 |
| `hybrid` (RRF k=60) | 0.9500 | 0.3333 | 1.0000 | 0.9613 | 7.294 |
| `hybrid+rerank` (Lexical overlap) | 0.9500 | 0.3333 | 1.0000 | 0.9613 | 7.605 |

**Neural `BAAI/bge-small-en-v1.5` ONNX Provider (`384d`):**

| Mode | Recall@3 | Precision@3 | MRR | nDCG@3 | Mean Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `keyword` (SQLite FTS5 BM25) | 1.0000 | 0.5833 | 1.0000 | 0.9920 | 5.688 |
| `semantic` (`BAAI/bge-small-en-v1.5` ONNX) | 1.0000 | 0.3667 | 1.0000 | 1.0000 | 16.979 |
| `hybrid` (RRF k=60) | 1.0000 | 0.3667 | 1.0000 | 1.0000 | 14.976 |
| `hybrid+rerank` (Lexical overlap) | 0.9500 | 0.3333 | 1.0000 | 0.9613 | 15.001 |

Notice how neural embeddings raised semantic & hybrid `Recall@3` and `nDCG@3` to `1.0000`, while enabling lexical reranking slightly lowered multi-document semantic recall (`0.9500`), confirming why reranking stays disabled by default unless evaluated for a specific corpus.

Synthetic NumPy mmap vector search benchmark (`5,000` vectors × `384` dims, `float32`, ARM CPU): `59.63 ms`–`62.18 ms` upsert, `2.505 ms`–`2.776 ms` mean query latency (`3.456 ms`–`5.097 ms` P95). Live FastAPI server RSS measured at `24 MB`–`111 MB` during localhost acceptance testing.

*Note: Live Ollama natural-language generation integration tests require a running local Ollama instance (`pytest -m integration`).*

---

## Known Limitations

- **Scanned / Image-Only PDFs**: LocalMind intentionally rejects scanned PDFs lacking selectable text and explains that OCR preprocessing (e.g., Tesseract / OCRmyPDF) is required.
- **Exact Vector Scan**: Vector search prioritizes exact cosine similarity over mmap `float32` blocks rather than approximate nearest neighbors (HNSW/IVF); suitable for tens of thousands of chunks on 8 GB RAM, while larger corpora will benefit from implementing an ANN backend behind `VectorIndex`.
- **No Built-In Multi-User Auth**: Designed strictly for single-user localhost (`127.0.0.1`) execution, not multi-tenant public internet hosting.
- **Optional External Models**: Grounded natural-language synthesis requires a separately installed local Ollama service; without Ollama, LocalMind operates in retrieval/search mode (or deterministic `mock` mode for tests).

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).
