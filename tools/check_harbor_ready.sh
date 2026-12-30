#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

echo "=== 1. Test WSL2 -> Bridge -> Windows mg2.dll server ==="
curl -sS http://127.0.0.1:8094/health; echo ""
curl -sS -X POST http://127.0.0.1:8094/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-30b-s2s-opsd","messages":[{"role":"user","content":"Reply with exactly: BRIDGE_OK"}],"max_tokens":64,"reasoning_effort":"low","temperature":0.0}' | head -c 500
echo ""

echo "=== 2. Clone TB 4.1 & DeepSWE onto D: ==="
cd /mnt/d/Repos/modelator_bench
[ -d terminal-bench ] || git clone --depth 1 --branch v4.1.0 https://github.com/harbor-framework/terminal-bench.git
[ -d deep-swe ] || git clone --depth 1 https://github.com/datacurve-ai/deep-swe.git
echo "TB41_TASKS=$(ls -d terminal-bench/tasks/* 2>/dev/null | wc -l)"
ls terminal-bench/tasks 2>/dev/null | head -n 15 || true
echo "DEEPSWE_DIR:"
ls deep-swe
echo "DEEPSWE_TASKS=$(ls -d deep-swe/tasks/* 2>/dev/null | wc -l || echo 0)"
ls deep-swe/tasks 2>/dev/null | head -n 15 || true

echo "=== 3. Harbor CLI full options (Agent / Dataset / Env) ==="
harbor run --help > /mnt/d/Repos/modelator_bench/harbor_help.txt
grep -n -E "^╭─|agent|model|dataset|path|task|env|delete" /mnt/d/Repos/modelator_bench/harbor_help.txt | head -n 65
