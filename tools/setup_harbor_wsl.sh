#!/usr/bin/env bash
set -euo pipefail

BENCH=/mnt/d/Repos/modelator_bench
mkdir -p "$BENCH/uv_cache" "$BENCH/uv_tools" "$BENCH/runs"

export UV_CACHE_DIR="$BENCH/uv_cache"
export UV_TOOL_DIR="$BENCH/uv_tools"
export PATH="$HOME/.local/bin:$PATH"

# Snapshot user's pre-existing Docker image IDs so cleanup NEVER touches them!
if [ ! -f "$BENCH/base_docker_images.txt" ]; then
    docker images -q | sort -u > "$BENCH/base_docker_images.txt"
fi
echo "BASE_IMAGES=$(wc -l < "$BENCH/base_docker_images.txt")"

echo "=== Installing harbor (and datacurve-pier for DeepSWE v1.1) onto D: ==="
uv tool install --force --with datacurve-pier harbor
harbor --version

echo "=== Checking Harbor agents & options ==="
harbor run --help | head -n 60

cd "$BENCH"
if [ ! -d terminal-bench ]; then
    echo "=== Cloning harbor-framework/terminal-bench v4.1.0 ==="
    git clone --depth 1 --branch v4.1.0 https://github.com/harbor-framework/terminal-bench.git
fi
if [ ! -d deep-swe ]; then
    echo "=== Cloning datacurve-ai/deep-swe ==="
    git clone --depth 1 https://github.com/datacurve-ai/deep-swe.git
fi

echo "=== Terminal-Bench 4.1 tasks ==="
ls -d terminal-bench/tasks/* 2>/dev/null | wc -l || true
ls terminal-bench/tasks 2>/dev/null | head -n 15 || ls terminal-bench

echo "=== DeepSWE layout ==="
ls -la deep-swe
ls -d deep-swe/tasks/* 2>/dev/null | wc -l || true
ls deep-swe/tasks 2>/dev/null | head -n 15 || true
