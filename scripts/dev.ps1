# LocalMind — Windows 11 PowerShell Development Startup Script
# Run from the repository root: .\scripts\dev.ps1

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvPython = Join-Path $RepoRoot "backend\.venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    throw "Backend virtual environment not found. Run .\scripts\setup.ps1 first."
}

Write-Host "Starting LocalMind backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$BackendJob = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "uvicorn", "localmind.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory (Join-Path $RepoRoot "backend") `
    -PassThru `
    -NoNewWindow

Write-Host "Starting LocalMind frontend on http://127.0.0.1:5173 ..." -ForegroundColor Cyan
try {
    Set-Location (Join-Path $RepoRoot "frontend")
    if (Get-Command pnpm -ErrorAction SilentlyContinue) {
        pnpm dev
    } else {
        npm run dev
    }
} finally {
    if ($BackendJob -and -not $BackendJob.HasExited) {
        Write-Host "Stopping LocalMind backend..." -ForegroundColor Yellow
        Stop-Process -Id $BackendJob.Id -Force -ErrorAction SilentlyContinue
    }
}
