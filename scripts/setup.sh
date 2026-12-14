#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Created .env from .env.example"
fi

echo "==> Setting up Python virtual environment in backend/.venv"
cd "$REPO_ROOT/backend"
if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[embeddings,dev]"

echo "==> Initializing SQLite storage outside repository"
.venv/bin/python -c "
from localmind.core.config import Settings
from localmind.database.connection import DatabaseManager
from localmind.database.migrations import run_migrations
s = Settings()
s.ensure_directories()
db = DatabaseManager(s.db_path)
print(run_migrations(db))
print('Data dir:', s.data_dir)
"

echo "==> Installing frontend dependencies"
cd "$REPO_ROOT/frontend"
pnpm install --frozen-lockfile

echo ""
echo "Setup complete! Start development servers with: ./scripts/dev.sh"
