#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEB_PORT="${PORT:-3106}"
API_PORT="${API_PORT:-8765}"

cleanup() {
  if [[ -n "${API_PID:-}" ]]; then
    kill "$API_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "[world-lens] Starting FastAPI server on http://127.0.0.1:${API_PORT}"
cd "$ROOT_DIR"
.venv/bin/uvicorn server.app:app --host 127.0.0.1 --port "$API_PORT" &
API_PID=$!

echo "[world-lens] Starting Vite workbench on http://localhost:${WEB_PORT}"
cd "$ROOT_DIR/web"
VITE_API_TARGET="http://127.0.0.1:${API_PORT}" npm run dev -- --port "$WEB_PORT" --strictPort
