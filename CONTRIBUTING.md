# Contributing to LocalMind

Thank you for your interest in contributing to **LocalMind**.

> **Licensing Notice**: Please check [LICENSE](LICENSE) before submitting or reusing code. Until an explicit open-source license is chosen by the repository owner, all rights remain reserved.

## Engineering Principles

1. **Privacy-First & Local-First**: Never add telemetry, analytics, or unrequested external network calls. Keep user documents, databases, and vectors outside the repository.
2. **No Core RAG Shortcuts**: LocalMind implements its own chunking, NumPy vector search, FTS5 BM25 keyword search, Reciprocal Rank Fusion, context construction, and citation verification without delegating the pipeline to LangChain or LlamaIndex.
3. **CPU-First (8 GB RAM Target)**: Design for low memory footprint. Stream or batch embeddings, avoid loading entire corpora into RAM, and never auto-download large models silently.
4. **Deterministic Testing**: Ordinary unit and integration tests must run offline without requiring downloaded ONNX models or a running Ollama instance. Put real-model tests under `backend/tests/integration/`.

## Local Development Setup

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for Windows 11, Linux, and macOS setup instructions.

Quick checklist before opening a pull request:

### Backend Checks

```bash
cd backend
ruff check src tests
ruff format --check src tests
mypy src
pytest --cov=localmind -m "not integration"
```

### Frontend Checks

```bash
cd frontend
pnpm lint
pnpm exec tsc --noEmit
pnpm test
pnpm build
```

### Repository Security & Hygiene Audit

```bash
python scripts/audit_repo.py
```

## Pull Request Process

1. Create a focused branch from `main` (`feat/...`, `fix/...`, `docs/...`).
2. Add or update unit tests covering any new behavior or bug fix.
3. Update documentation if configuration, API endpoints, or architecture changed.
4. Ensure all CI checks (lint, type-check, tests, build, security checks) pass locally.
5. Complete the pull request checklist.
