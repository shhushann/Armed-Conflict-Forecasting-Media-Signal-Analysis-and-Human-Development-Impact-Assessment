#!/bin/sh
set -eu

PORT="${PORT:-8000}"

printf '\nDashboard is running.\n'
printf 'Container port: %s\n' "$PORT"
printf 'If started with ./scripts/run_dashboard.sh, the helper opens the correct host URL.\n'
printf 'If started with docker compose directly, run:\n'
printf '  docker compose port dashboard %s\n\n' "$PORT"

exec python -m http.server "$PORT" --bind 0.0.0.0
