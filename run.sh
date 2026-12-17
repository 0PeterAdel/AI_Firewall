#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Refuse to start over services already using the demo ports.
if command -v ss >/dev/null && [[ -n "$(ss -H -ltn 'sport = :8000 or sport = :8888')" ]]; then
    echo "Port 8000 or 8888 is already in use. Stop the existing service first." >&2
    exit 1
fi

uv sync --locked
uv run --locked train
uv run --locked register
uv run --locked export

api_pid=""
jupyter_pid=""
cleanup() {
    for pid in "$api_pid" "$jupyter_pid"; do
        [[ -z "$pid" ]] || kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

host="${HOST:-0.0.0.0}"
uv run --locked fastapi dev src/ai_firewall/api.py --host "$host" --port 8000 &
api_pid=$!
uv run --locked jupyter lab --ip="$host" --port=8888 --no-browser --ServerApp.port_retries=0 &
jupyter_pid=$!

echo "AI Firewall: http://127.0.0.1:8000/"
echo "Jupyter Lab: http://127.0.0.1:8888/lab"
echo "Press Ctrl+C to stop both services."
wait -n "$api_pid" "$jupyter_pid"
