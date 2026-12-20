# Development Guide

## Prerequisites

- **Python**: 3.12 or 3.13 (3.11+ supported)
- **Node.js**: 20+ (tested on 22 and 26)
- **pnpm**: 10+ (or Corepack enabled)
- **Git**
- *(Optional)* **Ollama** running locally on `http://127.0.0.1:11434` for local LLM answers

## Windows 11 Setup

Run PowerShell from the repository root:

```powershell
.\scripts\setup.ps1
.\scripts\dev.ps1
```

Open `http://127.0.0.1:5173` in your browser.

## Linux / macOS Setup

```bash
chmod +x scripts/setup.sh scripts/dev.sh
./scripts/setup.sh
./scripts/dev.sh
```

## Manual Commands

### Backend

```bash
cd backend
python -m venv .venv
# Activate venv, then:
pip install -e ".[embeddings,dev]"
uvicorn localmind.main:app --host 127.0.0.1 --port 8000
```

### Frontend

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

## Running Tests & Quality Checks

### Offline CI Test Suite (No model downloads or Ollama required)

```bash
cd backend
ruff check src tests
ruff format --check src tests
mypy src
pytest -m "not integration" --cov=localmind --cov-report=term-missing
```

### Optional Real-Model Integration Tests

```bash
cd backend
# Requires local FastEmbed model or running Ollama server
pytest -m integration
```

### Frontend Tests & Build

```bash
cd frontend
pnpm lint
pnpm exec tsc --noEmit
pnpm test
pnpm build
```

### Repository Security, Hygiene & Protected Build

```bash
python scripts/audit_repo.py --strict
gitleaks detect --source . --no-banner
pre-commit install
python scripts/build_protected.py --verify
```
