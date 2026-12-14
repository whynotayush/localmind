# LocalMind Architecture

LocalMind is a local-first, privacy-first Retrieval-Augmented Generation (RAG) engine built from scratch in Python and TypeScript without delegating the core retrieval pipeline to frameworks such as LangChain or LlamaIndex.

## End-to-End Pipeline

```mermaid
flowchart TD
    D[User Documents<br/>PDF, DOCX, TXT, MD, HTML, CSV, XLSX, PPTX, JSON] --> V[Security Validation<br/>Extension, Magic Bytes, ZIP-Bomb Guard, Size Limit]
    V --> I[Ingestion Service<br/>SHA-256 Deduplication & Job Tracking]
    I --> E[Text Extraction<br/>Page, Slide, Sheet & Heading Preservation]
    E --> C[Cleaning & Structure-Aware Chunking<br/>Deterministic IDs, Overlap, Content Hash Dedup]
    C --> EM[CPU Embedding Service<br/>Lazy FastEmbed ONNX / Hash Fallback + SQLite Cache]
    C --> FTS[SQLite FTS5 Keyword Index<br/>BM25 Ranking + Python BM25 Fallback]
    EM --> VS[Custom NumPy Vector Store<br/>L2-Normalized float32 mmap Cosine Search]
    VS --> RRF[Reciprocal Rank Fusion<br/>k=60 + Duplicate Removal]
    FTS --> RRF
    RRF --> RR[Optional Reranker<br/>Lexical Overlap / Local Cross-Encoder]
    RR --> CB[Context Builder<br/>Budgeting & Untrusted Passage Fencing]
    CB --> LLM[Local LLM Provider<br/>Ollama Streaming / Retrieval-Only / Mock]
    LLM --> CV[Server-Side Citation Validator<br/>Verified Mapping to SQLite Chunk Metadata]
    CV --> UI[React + TypeScript UI / FastAPI API]
```

## Design Goals

1. **8 GB RAM / CPU-First Execution**:
   - Vectors are stored as `float32` on disk (`embeddings.npy`) and scanned in fixed-size memory-mapped blocks (`4096` rows per slice by default).
   - Embedding inference runs in small configurable batches (`16` chunks per batch) and caches vectors by `(provider, model_name, content_hash)` in SQLite.
   - Embedding models load lazily on first inference and are never downloaded silently without explicit user consent.
2. **LLM-Optional Architecture**:
   - Document upload, extraction, chunking, embedding, vector search, keyword search, and RRF hybrid search operate independently without an LLM installed.
3. **Failure Isolation & Recovery**:
   - Interrupted indexing jobs and `processing` documents are automatically transitioned to `interrupted` / `failed` on startup so partial indexes are never presented as ready.
   - Deleting a document purges rows from SQLite (`documents`, `chunks`, `chunks_fts`), vectors from `embeddings.npy`, and the stored source file on disk.

## Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `localmind.core` | Settings (`LOCALMIND_*`), outside-repo storage paths, domain exceptions, privacy-safe logging |
| `localmind.security` | Filename sanitization, path traversal containment, magic-byte/ZIP validation, prompt-injection fencing |
| `localmind.database` | SQLite WAL + `PRAGMA foreign_keys=ON`, idempotent schema migrations, FTS5 probe, parameterized repositories |
| `localmind.extraction` | Multi-format text & metadata extraction, scanned PDF OCR detection, deterministic cleaning |
| `localmind.chunking` | Boundary-preserving paragraph/sentence/word chunking with overlap and SHA-256 dedup |
| `localmind.embeddings` | Lazy FastEmbed / ONNX Runtime CPU inference, SQLite cache, dimension & model compatibility checks |
| `localmind.retrieval` | Custom NumPy cosine vector store, SQLite FTS5 BM25 + Python fallback, hybrid RRF orchestrator |
| `localmind.ranking` | Reciprocal Rank Fusion (`k=60`) and replaceable reranker (`lexical` / optional `cross_encoder`) |
| `localmind.generation` | Ollama async streaming/chat integration, context budgeting, insufficient-evidence refusal |
| `localmind.citations` | Server-side `[n]` citation verification bound strictly to database chunk metadata |
| `localmind.ingestion` | Upload lifecycle, SHA-256 dedup, directory import, background job tracking, deletion, reindexing |
| `localmind.evaluation` | IR metrics (`Recall@K`, `Precision@K`, `MRR`, `nDCG@K`) and curated retrieval benchmark suite |
| `localmind.api` | FastAPI REST + SSE endpoints serving the React + TypeScript interface |
