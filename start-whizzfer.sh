#!/usr/bin/env bash
# Lightweight macOS / Unix launcher for Whizzfer using a local .venv (uv or python3 -m venv).
# Installs requirements.txt and (on Apple Silicon macOS) requirements-mlx.txt automatically on first run.
#
# Usage:
#   ./start-whizzfer.sh [--port 8093] [--endpoint-port 8092] [--no-load] [--open]
set -euo pipefail
cd "$(dirname "$0")"

VENV_DIR="${WHIZZFER_VENV:-.venv}"
PY_BIN="$VENV_DIR/bin/python3"

if [[ ! -x "$PY_BIN" ]]; then
  echo "[whizzfer] creating Python virtual environment in $VENV_DIR..."
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR"
  else
    python3 -m venv "$VENV_DIR"
  fi
fi

MARKER="$VENV_DIR/.whizzfer_deps_stamp"
NEED_INSTALL=0
if [[ ! -f "$MARKER" ]] || [[ requirements.txt -nt "$MARKER" ]]; then
  NEED_INSTALL=1
fi
if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" && -f requirements-mlx.txt ]]; then
  if [[ ! -f "$MARKER" ]] || [[ requirements-mlx.txt -nt "$MARKER" ]]; then
    NEED_INSTALL=1
  fi
fi

if [[ "$NEED_INSTALL" == "1" ]]; then
  REQ_ARGS=(-r requirements.txt)
  if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" && -f requirements-mlx.txt ]]; then
    REQ_ARGS+=(-r requirements-mlx.txt)
  fi
  echo "[whizzfer] installing Python dependencies (${REQ_ARGS[*]})..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PY_BIN" "${REQ_ARGS[@]}"
  else
    "$PY_BIN" -m pip install --upgrade pip
    "$PY_BIN" -m pip install "${REQ_ARGS[@]}"
  fi
  touch "$MARKER"
fi

exec "$PY_BIN" -s -u server/ui_server.py "$@"
