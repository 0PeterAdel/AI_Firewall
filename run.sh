#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

tunnel=false
case "${1:-}" in
    '') ;;
    --tunnel) tunnel=true ;;
    *) echo "Usage: $0 [--tunnel]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    echo "Usage: $0 [--tunnel]" >&2; exit 2
fi
if "$tunnel"; then
    for cmd in cloudflared curl; do
        command -v "$cmd" >/dev/null || { echo "Install $cmd first." >&2; exit 1; }
    done
fi

# Refuse to start over services already using the demo ports.
if command -v ss >/dev/null && [[ -n "$(ss -H -ltn 'sport = :8000 or sport = :8888')" ]]; then
    echo "Port 8000 or 8888 is already in use. Stop the existing service first." >&2
    exit 1
fi

uv sync --locked
uv run --locked train
uv run --locked register
uv run --locked export

pids=()
cleanup() {
    for pid in "${pids[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

host="${HOST:-0.0.0.0}"
if "$tunnel"; then host=127.0.0.1; fi
uv run --locked fastapi dev src/ai_firewall/api.py --host "$host" --port 8000 &
api_pid=$!
pids+=("$api_pid")
uv run --locked jupyter lab --ip="$host" --port=8888 --no-browser --ServerApp.port_retries=0 &
pids+=("$!")

echo "AI Firewall: http://127.0.0.1:8000/"
echo "Jupyter Lab: http://127.0.0.1:8888/lab"
if "$tunnel"; then
    echo "Waiting for the API before opening the public demo tunnel..."
    ready=false
    for ((i=0; i<60; i++)); do
        if curl --fail --silent --max-time 1 http://127.0.0.1:8000/health >/dev/null; then
            ready=true
            break
        fi
        kill -0 "$api_pid" 2>/dev/null || break
        sleep 1
    done
    if ! "$ready"; then echo "API did not become ready." >&2; exit 1; fi
    echo "Share the HTTPS URL printed by cloudflared. Jupyter is not tunneled."
    cloudflared tunnel --url http://127.0.0.1:8000 &
    pids+=("$!")
fi
echo "Press Ctrl+C to stop all services."
wait -n "${pids[@]}"
