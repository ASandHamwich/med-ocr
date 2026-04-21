#!/usr/bin/env bash
set -euo pipefail

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
APP_MODULE="${APP_MODULE:-src.api.main:app}"

exec uv run uvicorn "${APP_MODULE}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --reload \
  --reload-dir src \
  --reload-dir config \
  --reload-include "*.py" \
  --reload-include "*.yaml" \
  "$@"
