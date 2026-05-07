#!/bin/sh
set -eu

PROJECT_ROOT="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

docker compose up -d --build dashboard

HOST_PORT="$(docker compose port dashboard 8000 | awk -F: 'END {print $NF}')"
if [ -z "$HOST_PORT" ]; then
  printf 'Could not determine the published dashboard port.\n'
  printf 'Run: docker compose port dashboard 8000\n'
  exit 1
fi

URL="http://localhost:${HOST_PORT}"
printf 'Opening %s\n' "$URL"

if command -v open >/dev/null 2>&1; then
  open "$URL"
elif command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$URL"
else
  printf 'Browser auto-open is not available on this host.\nOpen manually: %s\n' "$URL"
fi
