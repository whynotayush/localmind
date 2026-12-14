# Changelog

All notable changes to LocalMind will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-14

### Added
- Complete local-first RAG engine built from scratch without LangChain or LlamaIndex.
- Multi-format document ingestion & extraction (PDF, DOCX, TXT, Markdown, HTML, CSV, XLSX, PPTX, JSON) with scanned PDF detection, page/slide/sheet preservation, SHA-256 deduplication, background indexing jobs, and failure recovery.
- Structure-aware deterministic chunking engine with paragraph/sentence/heading awareness, configurable size and overlap, page/slide boundary preservation, and content-hash deduplication.
- CPU-compatible embedding service with lazy loading, batching, content-hash caching, model-change detection, dimension validation, explicit download gating, FastEmbed ONNX support, and deterministic offline test fallback.
- Custom NumPy vector search engine with L2 normalization, exact cosine similarity, memory-efficient chunked search, metadata filtering, persistent `.npy` + index storage, incremental updates, and rebuild support.
- SQLite FTS5 BM25 keyword search with query normalization, phrase/exact/identifier matching, metadata filtering, and tested non-FTS5 fallback.
- Hybrid retrieval via Reciprocal Rank Fusion (RRF) with retrieval diagnostics and optional replaceable CPU reranker.
- Ollama local LLM provider integration with streaming responses, model detection, context-window budgeting, prompt-injection framing, and retrieval-only operation without an LLM installed.
- Server-side citation verification mapping every `[n]` reference strictly to verified indexed chunk/document metadata.
- SQLite persistence with foreign keys, WAL mode, idempotent migrations, and cascade/transactional cleanup across SQLite, FTS5, vectors, and stored files.
- React + TypeScript + Vite web interface with Dashboard, Knowledge Library, Ask AI, Search, and Settings screens.
- Comprehensive unit, E2E API, security, evaluation (Recall@K, Precision@K, MRR, nDCG@K), and frontend test suites, plus GitHub Actions CI, security, and CodeQL workflows.
