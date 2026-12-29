#!/usr/bin/env bash
set -euo pipefail

# One-click Mac launcher for the 2048 Streaming-Video Agent Test Client
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv"
SERVER_URL="${EMBODIED_SERVER_URL:-http://1.94.0.106:31234}"
LOCAL_PORT="${LOCAL_PORT:-8765}"

if [ ! -d "${VENV_DIR}" ]; then
  echo "[mac-2048] Creating lightweight Python venv in ${VENV_DIR}..."
  python3 -m venv "${VENV_DIR}"
fi

if ! "${VENV_DIR}/bin/python" -c "import aiohttp" 2>/dev/null; then
  echo "[mac-2048] Installing aiohttp..."
  "${VENV_DIR}/bin/pip" install --quiet -r "${SCRIPT_DIR}/requirements.txt"
fi

echo "[mac-2048] Starting UI at http://127.0.0.1:${LOCAL_PORT} -> ${SERVER_URL}"
if [[ "$(uname)" == "Darwin" ]]; then
  (sleep 1.2 && open "http://127.0.0.1:${LOCAL_PORT}") &
fi

exec "${VENV_DIR}/bin/python" "${SCRIPT_DIR}/app.py" \
  --server "${SERVER_URL}" \
  --port "${LOCAL_PORT}" \
  "$@"
