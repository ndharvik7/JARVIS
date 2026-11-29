#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$HOME/jetson_companion"
VENV_PY="$HOME/translator_venv/bin/python"
PORT=8780
URL="http://127.0.0.1:${PORT}"

# Ensure PipeWire / Display env
export DISPLAY="${DISPLAY:-:1}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

# Start backend server if not already running
if ! curl -sf --max-time 2 "${URL}/api/health" >/dev/null 2>&1; then
  nohup "$VENV_PY" "${APP_DIR}/companion_server.py" >"${APP_DIR}/server.log" 2>&1 </dev/null &
  for _ in $(seq 1 30); do
    if curl -sf --max-time 1 "${URL}/api/health" >/dev/null 2>&1; then
      break
    fi
    sleep 0.25
  done
fi

# Open in a clean standalone Firefox window with WebGL2 GPU acceleration
exec firefox --new-window "${URL}" >/dev/null 2>&1 &
