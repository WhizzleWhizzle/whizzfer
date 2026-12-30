#!/usr/bin/env bash
set -euo pipefail
export UV_CACHE_DIR=/mnt/d/Repos/modelator_bench/uv_cache
export UV_TOOL_DIR=/mnt/d/Repos/modelator_bench/uv_tools
export PATH="$HOME/.local/bin:$PATH"

uv tool install --force datacurve-pier
echo "=== HARBOR VERSION ==="
harbor --version
echo "=== PIER VERSION ==="
pier --version || true

echo "=== HARBOR AGENTS ==="
ls /mnt/d/Repos/modelator_bench/uv_tools/harbor/lib/python*/site-packages/harbor/agents/installed/ 2>/dev/null || true
ls /mnt/d/Repos/modelator_bench/uv_tools/harbor/lib/python*/site-packages/harbor/agents/terminus_2/ 2>/dev/null || true

echo "=== PIER AGENTS ==="
ls /mnt/d/Repos/modelator_bench/uv_tools/datacurve-pier/lib/python*/site-packages/harbor/agents/installed/ 2>/dev/null || ls /mnt/d/Repos/modelator_bench/uv_tools/datacurve-pier/lib/python*/site-packages/pier/agents/installed/ 2>/dev/null || true

echo "=== HARBOR RUN --HELP (Agent + Task + Env) ==="
harbor run --help > /mnt/d/Repos/modelator_bench/harbor_help.txt
pier run --help > /mnt/d/Repos/modelator_bench/pier_help.txt
echo "HELP_LINES: harbor=$(wc -l < /mnt/d/Repos/modelator_bench/harbor_help.txt) pier=$(wc -l < /mnt/d/Repos/modelator_bench/pier_help.txt)"
