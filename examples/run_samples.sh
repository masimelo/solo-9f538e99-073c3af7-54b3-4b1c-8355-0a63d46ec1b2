#!/usr/bin/env bash
# 依次把 examples/ 下的样例提交给预检服务并打印结果。
# 用法: ./examples/run_samples.sh [BASE_URL]   （默认 http://localhost:8000）
set -euo pipefail

BASE="${1:-http://localhost:8000}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for f in "$HERE"/*.json; do
  echo "=== $(basename "$f") ==="
  curl -sS -X POST "$BASE/precheck" \
    -H 'Content-Type: application/json' \
    --data @"$f" | python3 -m json.tool --no-ensure-ascii
  echo
done
