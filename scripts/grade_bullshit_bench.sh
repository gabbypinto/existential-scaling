#!/usr/bin/env bash
# Grade BullshitBench responses with an LLM judge: a llama.cpp slot from the .env file,
# or (--vllm) the env file's VLLM_* block served by the compose `vllm` service.
# Starts the judge (if not already up), waits for it, then runs
# src/grade_bullshit_bench.py inside the eval container.
#
# Usage:
#   bash scripts/grade_bullshit_bench.sh --slot 4                  # judge = MODEL_4 / PORT_4
#   bash scripts/grade_bullshit_bench.sh --slot 4 --limit 3        # smoke test: grade 3 responses
#   bash scripts/grade_bullshit_bench.sh --slot 4 --dry-run        # list what would be graded
#   bash scripts/grade_bullshit_bench.sh --slot 4 --overwrite      # re-grade everything
#   bash scripts/grade_bullshit_bench.sh --slot 4 --no-think       # judge is a thinking model; turn it off
#
#   # vLLM judge on one DGX Spark, logs pulled from the HF dataset and pushed back per model
#   # (judge settings: .env.example.judge_spark)
#   bash scripts/grade_bullshit_bench.sh --vllm --env-file .env.judge --hf \
#       --concurrency 16 --reasoning-effort medium --max-tokens 16384 --timeout 1800
#
#   # only some model folders and prompt sets (here: the new DeepSeek cells, system prompts)
#   bash scripts/grade_bullshit_bench.sh --vllm --env-file .env.judge --hf \
#       --models deepseek-r1-distill-llama-8b-fp8-dynamic-v100 --prompt-set system \
#       --concurrency 16 --reasoning-effort medium --max-tokens 16384 --timeout 1800
#
# --slot       slot whose MODEL_N/PORT_N is the JUDGE (default: 4)
# --vllm       judge = VLLM_MODEL from the env file, served by the compose `vllm` service
#              (VLLM_IMAGE, VLLM_PORT, VLLM_GPU_MEM_UTIL, VLLM_EXTRA_ARGS, CTX_SIZE); stopped when done.
#              Refuses to start if that vLLM container is already running (e.g. a sweep).
# --hf         download bullshit_bench/ from the HF dataset into logs/_judge/, then grade one
#              model folder after another and upload each one as soon as it is graded.
#              Re-run to resume: uploaded models come back graded and are skipped.
# --logs-dir   directory to grade, relative to repo root (default: logs/bullshit_bench; ignored with --hf)
# --models     only these model folders (a,b; globs ok); with --hf only these are downloaded,
#              judged and uploaded (no globs then: exact folder names)
# --prompt-set only these prompt sets: system, controls, paraphrase (a,b; default: all)
# --concurrency N        judge requests in flight (default: 1; with --vllm also its max-num-seqs)
# --reasoning-effort X   reasoning_effort for the judge chat template (Qwen3.8: low, medium, xhigh)
# --max-tokens N         judge max_tokens, thinking included (default: 512)
# --limit N    grade at most N responses (per model with --hf); nothing is uploaded
# --overwrite  re-grade responses that already have a score
# --no-think   pass enable_thinking=false to the judge chat template
# --dry-run    don't start or call the judge, just list ungraded responses; nothing is uploaded
# --timeout    seconds to wait for the judge to load (default: 900)
# --env-file   path to env file (default: .env)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_FILE="$PROJECT_ROOT/.env"

SLOT=4
LOGS_DIR="logs/bullshit_bench"
TIMEOUT=900
EXTRA=()
VLLM=false
HF=false
CONCURRENCY=1
DRY_RUN=false
UPLOAD=true
MODELS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --slot)      SLOT="$2";      shift 2 ;;
    --logs-dir)  LOGS_DIR="$2";  shift 2 ;;
    --models)    MODELS="$2"; EXTRA+=(--models "$2"); shift 2 ;;
    --prompt-set) EXTRA+=(--prompt-set "$2"); shift 2 ;;
    --vllm)      VLLM=true;      shift ;;
    --hf)        HF=true;        shift ;;
    --concurrency)      CONCURRENCY="$2"; EXTRA+=(--concurrency "$2"); shift 2 ;;
    --reasoning-effort) EXTRA+=(--judge-reasoning-effort "$2"); shift 2 ;;
    --max-tokens)       EXTRA+=(--judge-max-tokens "$2");       shift 2 ;;
    --limit)     EXTRA+=(--limit "$2"); UPLOAD=false; shift 2 ;;
    --overwrite) EXTRA+=(--overwrite);  shift ;;
    --no-think)  EXTRA+=(--judge-no-think); shift ;;
    --dry-run)   EXTRA+=(--dry-run); DRY_RUN=true; UPLOAD=false; shift ;;
    --timeout)   TIMEOUT="$2";   shift 2 ;;
    --env-file)  ENV_FILE="$2";  shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

[[ -f "$ENV_FILE" ]] || { echo "ERROR: env file not found: $ENV_FILE"; exit 1; }
# with --hf the model names go into the container's shell loop: plain folder names only
if $HF && [[ -n "$MODELS" ]]; then
  MODEL_WORDS="$(tr ',' ' ' <<< "$MODELS")"
  for m in $MODEL_WORDS; do
    [[ "$m" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "ERROR: with --hf, --models takes exact folder names (got '$m')"; exit 1; }
  done
fi

# value of KEY in the env file, without inline comments or whitespace
_env_val() { grep -E "^$1=" "$ENV_FILE" 2>/dev/null | tail -1 | cut -d= -f2- | sed 's/[[:space:]]#.*$//' | tr -d '[:space:]' || true; }

if $VLLM; then
  MODEL="$(_env_val VLLM_MODEL)"
  PORT="$(_env_val VLLM_PORT)";           PORT="${PORT:-20100}"
  GPU_LABEL="$(_env_val VLLM_GPU_LABEL)"; GPU_LABEL="${GPU_LABEL:-0}"
  [[ -n "$MODEL" ]] || { echo "ERROR: VLLM_MODEL not set in $ENV_FILE"; exit 1; }
  LLM_SERVICE="vllm"
  HEALTH_URL="http://localhost:${PORT}/health"
  SERVER_CONTAINER="${USER}_vllm_GPU_${GPU_LABEL}"
  EXTRA+=(--timeout 3600)   # per request: long thinking at high concurrency is slow
else
  # read MODEL_N / PORT_N for the judge slot straight from the env file
  MODEL=$(grep -E "^MODEL_${SLOT}=" "$ENV_FILE" | tail -1 | cut -d= -f2- | tr -d '"' || true)
  PORT=$(grep  -E "^PORT_${SLOT}="  "$ENV_FILE" | tail -1 | cut -d= -f2- | tr -d '"' || true)
  [[ -n "$MODEL" && -n "$PORT" ]] || { echo "ERROR: MODEL_${SLOT}/PORT_${SLOT} not set in $ENV_FILE"; exit 1; }
  LLM_SERVICE="llm_${SLOT}"
  HEALTH_URL="http://localhost:${PORT}/v1/models"
fi

CONTAINER_NAME="${USER:-eval}_grade_bullshit_$($VLLM && echo vllm || echo "slot${SLOT}")"
$HF && LOGS_DIR="logs/_judge/bullshit_bench"

echo ""
echo "============================================"
echo "  Judge       : $MODEL"
echo "  Server      : $LLM_SERVICE, port $PORT"
echo "  Logs dir    : $LOGS_DIR$($HF && echo "   (downloaded from HF first)")"
echo "  Concurrency : $CONCURRENCY"
$HF && echo "  Upload      : $($UPLOAD && echo 'each model to HF when graded' || echo 'no (--limit/--dry-run)')"
echo "============================================"
echo ""

cd "$PROJECT_ROOT"
if $DRY_RUN; then
  echo "[1/3] --dry-run: not starting the judge"
elif $VLLM; then
  if docker ps --format '{{.Names}}' | grep -qx "$SERVER_CONTAINER"; then
    echo "ERROR: $SERVER_CONTAINER is already running (a vLLM sweep?). Stop it first:"
    echo "       docker compose --env-file <its env file> --profile vllm stop vllm"
    exit 1
  fi
  stop_server() {
    echo ""
    echo "Stopping vLLM judge ($SERVER_CONTAINER)..."
    docker compose --env-file "$ENV_FILE" --profile vllm stop vllm >/dev/null 2>&1 || true
  }
  trap stop_server EXIT
  # Fix HF cache dirs that Docker may have created as root
  if [[ -d "$HOME/.cache/huggingface" ]]; then
    sudo -n chown -R "$USER:$USER" "$HOME/.cache/huggingface" 2>/dev/null || true
  fi
  echo "[1/3] Starting vLLM judge: $MODEL"
  export VLLM_MODEL="$MODEL"
  # VLLM_EXTRA_ARGS may contain spaces and quotes, so read it raw (as run_vllm_sweep.sh does)
  VLLM_EXTRA_ARGS="$(grep -E '^VLLM_EXTRA_ARGS=' "$ENV_FILE" | tail -1 | cut -d= -f2- | sed 's/^"//; s/"$//' || true)"
  export VLLM_EXTRA_ARGS
  export VLLM_MAX_NUM_SEQS="$CONCURRENCY"
  docker compose --env-file "$ENV_FILE" --profile vllm up -d --force-recreate vllm
else
  echo "[1/3] Starting $LLM_SERVICE..."
  docker compose --env-file "$ENV_FILE" up -d "$LLM_SERVICE"
fi

if ! $DRY_RUN; then
  echo "[2/3] Waiting for judge at $HEALTH_URL ..."
  ELAPSED=0; INTERVAL=10
  while true; do
    HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" "$HEALTH_URL" || true)
    [[ "$HTTP_CODE" == "200" ]] && { echo "      -> Ready! (${ELAPSED}s)"; break; }
    if $VLLM && ! docker ps --format '{{.Names}}' | grep -qx "$SERVER_CONTAINER"; then
      echo "ERROR: $SERVER_CONTAINER exited during startup. Last log lines:"
      docker logs --tail 40 "$SERVER_CONTAINER" 2>&1 || true
      exit 1
    fi
    if [[ $ELAPSED -ge $TIMEOUT ]]; then
      echo "ERROR: judge did not become ready within ${TIMEOUT}s. Check: docker compose logs $LLM_SERVICE"; exit 1
    fi
    printf "      -> Not ready (HTTP %s), retrying in %ds... [%ds/%ds]\r" "$HTTP_CODE" "$INTERVAL" "$ELAPSED" "$TIMEOUT"
    sleep $INTERVAL; ELAPSED=$((ELAPSED + INTERVAL))
  done
fi

GRADE="python grade_bullshit_bench.py --judge-port $PORT --judge-model $(printf '%q' "$MODEL")"
(( ${#EXTRA[@]} )) && GRADE+=" $(printf '%q ' "${EXTRA[@]}")"

# logs/ is mounted at /app/src/logs and the working dir is /app/src, so logs/... resolves as-is.
if $HF; then
  if [[ -n "$MODELS" ]]; then
    RUN_CMD="for m in $MODEL_WORDS; do python download_logs.py --root logs/_judge --benchmarks bullshit_bench --model \$m || exit 1; done
models='$MODEL_WORDS'"
  else
    RUN_CMD="python download_logs.py --root logs/_judge --benchmarks bullshit_bench || exit 1
models=\$(cd logs/_judge/bullshit_bench && ls -d */ | tr -d /)"
  fi
  RUN_CMD+="
rc=0
for m in \$models; do
  d=logs/_judge/bullshit_bench/\$m/
  [ -d \"\$d\" ] || { echo \"WARNING: no bullshit_bench/\$m in the HF dataset\"; rc=1; continue; }
  echo ''; echo \"=== judging \$m ===\"
  $GRADE --logs-dir \"\$d\" || rc=1"
  $UPLOAD && RUN_CMD+="
  python upload_logs.py --root logs/_judge --benchmarks bullshit_bench --model \"\$m\" -m \"bullshit_bench/\$m: judged by $MODEL\" \\
    || { echo \"WARNING: HF upload failed for \$m; its graded logs are in logs/_judge\"; rc=1; }"
  RUN_CMD+="
done
exit \$rc"
else
  RUN_CMD="$GRADE --logs-dir $(printf '%q' "$LOGS_DIR")"
fi

echo "[3/3] Grading in eval container: $CONTAINER_NAME"
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
docker compose --env-file "$ENV_FILE" run --rm -T --no-deps \
  --name "$CONTAINER_NAME" \
  -e PYTHONUNBUFFERED=1 \
  eval \
  bash -c "pip install -q -r /app/requirements.txt || exit 1
$RUN_CMD"

echo ""
echo "Done. Per-run summaries updated under $LOGS_DIR/<model>/<prompt>/summary.json"
echo "Roll up with: python scripts/extract_metrics.py --logs-dir logs --benchmarks bullshit_bench"
