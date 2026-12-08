#!/usr/bin/env bash
# Runs the benchmark, then reads the embedder's own RAM from the host.
set -euo pipefail
docker compose up -d embedder
docker compose run --rm demo python bench.py "$@"
echo
echo "TEI container RAM (docker stats):"
docker stats --no-stream --format '  {{.Name}}  {{.MemUsage}}  CPU {{.CPUPerc}}' \
  "$(docker compose ps -q embedder)"
