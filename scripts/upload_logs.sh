#!/usr/bin/env bash
# Upload a local logs folder to the HF dataset (MLAT/existential-scaling-logs) from the eval container.
# Layout is kept: <root>/<benchmark>/<model>/<prompt>/ -> <path-in-repo>/<benchmark>/<model>/<prompt>/
#
# Usage:
#   bash scripts/upload_logs.sh --benchmarks gpqa,aime25 --model qwen3-8b
#   bash scripts/upload_logs.sh --root logs_new --benchmarks gpqa --path-in-repo legacy/logs_new
#
# --root          local folder under the project root (default: logs)
# --env-file      env file with HF_TOKEN (default: .env)
# anything else is passed to src/upload_logs.py: --benchmarks, --model, --path-in-repo, --repo, -m

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="logs"
ENV_FILE="$PROJECT_ROOT/.env"
PASS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root)     ROOT="$2";     shift 2 ;;
    --env-file) ENV_FILE="$2"; shift 2 ;;
    *)          PASS+=("$1");  shift   ;;
  esac
done

[[ -d "$PROJECT_ROOT/$ROOT" ]] || { echo "ERROR: folder not found: $ROOT"; exit 1; }
[[ -f "$ENV_FILE" ]] || { echo "ERROR: env file not found: $ENV_FILE"; exit 1; }

cd "$PROJECT_ROOT"
docker compose --env-file "$ENV_FILE" run --rm -T --no-deps \
  -v "$PROJECT_ROOT/$ROOT:/app/upload:ro" \
  eval \
  bash -c "pip install -q -r /app/requirements.txt && python upload_logs.py --root /app/upload $(printf '%q ' "${PASS[@]+"${PASS[@]}"}")"
