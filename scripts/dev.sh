#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="$REPO_ROOT/backend/.venv/bin/python"

if [[ ! -x "$VENV_PY" ]]; then
  echo "Backend venv missing. Run ./scripts/setup.sh first." >&2
  exit 1
fi

cleanup() {
  if [[ -n "${BACKEND_PID:-}" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Starting LocalMind backend on http://127.0.0.1:8000 ..."
(
  cd "$REPO_ROOT/backend"
  "$VENV_PY" -m uvicorn localmind.main:app --host 127.0.0.1 --port 8000
) &
BACKEND_PID=$!

echo "Starting LocalMind frontend on http://127.0.0.1:5173 ..."
cd "$REPO_ROOT/frontend"
pnpm dev
