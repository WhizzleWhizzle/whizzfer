#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export OPENAI_API_KEY=local-mg2

echo "=== 1. Dry-run TB 4.1 (1 task) with harbor + terminus-2 ==="
harbor run --dry-run \
  -p /mnt/d/Repos/modelator_bench/terminal-bench/tasks \
  -i data-anonymization \
  -a terminus-2 \
  -m openai/muse-glimmer-1.5-30b-s2s-opsd \
  --base-url http://127.0.0.1:8094/v1 \
  --api-format openai_chat_completions \
  --effort xhigh \
  -n 1 -o /mnt/d/Repos/modelator_bench/runs \
  --job-name dry_tb41 2>&1 || true

echo "=== 2. Dry-run DeepSWE v1.1 (1 task) with harbor + terminus-2 ==="
harbor run --dry-run \
  -p /mnt/d/Repos/modelator_bench/deep-swe/tasks \
  -i abs-module-cache-flags \
  -a terminus-2 \
  -m openai/muse-glimmer-1.5-30b-s2s-opsd \
  --base-url http://127.0.0.1:8094/v1 \
  --api-format openai_chat_completions \
  --effort xhigh \
  -n 1 -o /mnt/d/Repos/modelator_bench/runs \
  --job-name dry_deepswe 2>&1 || true

echo "=== 3. Check if pier supports terminus-2 via --agent-import-path ==="
pier run --help | grep -E "agent-import-path|base-url" || true
