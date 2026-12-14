# LocalMind — Windows 11 PowerShell Setup Script
# Run from the repository root: .\scripts\setup.ps1

$ErrorActionPreference = "Stop"

Write-Host "==> Checking prerequisites..." -ForegroundColor Cyan
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python 3.12+ is required. Install from https://www.python.org/downloads/windows/"
}
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    throw "Node.js 20+ is required. Install from https://nodejs.org/"
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example (edit LOCALMIND_LLM_PROVIDER if needed)." -ForegroundColor Green
}

Write-Host "==> Setting up Python virtual environment in backend\.venv..." -ForegroundColor Cyan
Set-Location (Join-Path $RepoRoot "backend")
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

$VenvPython = Join-Path $RepoRoot "backend\.venv\Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -e ".[embeddings,dev]"

Write-Host "==> Initializing SQLite storage outside the repository..." -ForegroundColor Cyan
& $VenvPython -c "from localmind.core.config import Settings; from localmind.database.connection import DatabaseManager; from localmind.database.migrations import run_migrations; s = Settings(); s.ensure_directories(); db = DatabaseManager(s.db_path); print(run_migrations(db)); print('Data dir:', s.data_dir)"

Write-Host "==> Setting up frontend dependencies..." -ForegroundColor Cyan
Set-Location (Join-Path $RepoRoot "frontend")
if (Get-Command pnpm -ErrorAction SilentlyContinue) {
    pnpm install --frozen-lockfile
} else {
    Write-Host "pnpm not found; enabling corepack or falling back to npm..." -ForegroundColor Yellow
    if (Get-Command corepack -ErrorAction SilentlyContinue) {
        corepack enable
        pnpm install --frozen-lockfile
    } else {
        npm install
    }
}

Set-Location $RepoRoot
Write-Host ""
Write-Host "Setup complete!" -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  1. Start LocalMind: .\scripts\dev.ps1"
Write-Host "  2. (Optional) Start Ollama and pull a small CPU model: ollama pull llama3.2:3b"
Write-Host "  3. (Optional) Download BAAI/bge-small-en-v1.5 (~67 MB) inside Settings -> Embedding Configuration"
