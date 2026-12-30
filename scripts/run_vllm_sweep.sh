#!/usr/bin/env bash
# Run benchmarks x system prompts for one model on vLLM, many requests in flight.
#
# The model and server settings come from the env file (VLLM_* block), like the
# llama.cpp slots; flags choose what to run. Starts the `vllm` compose service,
# waits for it, runs src/run_sweep.py in the eval container (one shared request
# pool across every benchmark/prompt/round/question), then stops the server.
# Runs in a detached screen session; output is also saved under logs/vllm_sweep/.
#
# Usage:
#   bash scripts/run_vllm_sweep.sh --benchmarks aime24,aime25,gpqa
#   bash scripts/run_vllm_sweep.sh --benchmarks aime25 --prompts Baseline --limit 2 --num-rounds 1
#   bash scripts/run_vllm_sweep.sh --models Qwen/Qwen3.5-4B,Qwen/Qwen3.5-9B --benchmarks gpqa
#   bash scripts/run_vllm_sweep.sh --benchmarks gpqa,aime25 --prompt-set controls
#   bash scripts/run_vllm_sweep.sh --gpus 2,3 --benchmarks aime24 --prompt-set controls   # TP=2 on GPUs 2,3, port 20102
#   bash scripts/run_vllm_sweep.sh --gpus 2,3,4,5,6,7 --dp 6 --benchmarks gpqa            # 6 copies, TP=1 each
#
# --benchmarks   comma-separated benchmarks under configs/benchmarks/   (required)
# --gpus         GPU ids for this server, e.g. 2,3 (default: VLLM_GPU_IDS). Also names the server
#                after them (container <user>_vllm_GPU_23, compose project <COMPOSE_PROJECT_NAME>_23)
#                and sets its port to 20100 + the first id, so servers on different GPUs can run
#                side by side from one env file
# --tp           tensor-parallel size (default with --gpus: how many GPUs it lists, divided by --dp);
#                replaces any --tensor-parallel-size / --data-parallel-size in VLLM_EXTRA_ARGS
# --dp           data-parallel copies of the model behind one server (default 1); with --gpus,
#                TP x DP must equal the number of GPUs
# --port         host port of the server (default: VLLM_PORT, or 20100 + the first GPU id with --gpus)
# --models       comma-separated HF model ids, run one after another (default: VLLM_MODEL)
# --prompt-set   prompt set: configs/prompts/<set>/*.txt, e.g. system, controls, paraphrase
#                (default: system)
# --prompts      comma-separated prompt keys       (default: every prompt in the set)
# --model-cfg    model yaml stem under configs/ (default: model)
# --concurrency  requests in flight                (default: VLLM_CONCURRENCY, else 32)
# --quantization quantize on load, e.g. fp8, for models with no pre-quantized repo
#                (default: VLLM_QUANTIZATION); logs go to <repo>-otf-<quant>/
# --limit        only the first N problems per benchmark
# --num-rounds   override each benchmark's num_rounds
# --overwrite    re-run benchmark/prompt pairs that already have a summary.json
# --no-upload    don't upload logs to the HF dataset when done (skipped anyway with --limit)
# --timeout      seconds to wait for vLLM to become healthy (default: 1800)
# --env-file     env file with the VLLM_* settings  (default: .env)
# --force        don't ask when llama.cpp containers are running
# --foreground   run in this terminal instead of a screen session
#
# Env file (VLLM_* block):
#   VLLM_MODEL             HF model id, safetensors (required)
#   VLLM_PORT              host port               (default 20100)
#   VLLM_GPU_IDS           CUDA_VISIBLE_DEVICES    (default 0)
#   VLLM_GPU_LABEL         container name suffix   (default 0)
#   VLLM_GPU_MEM_UTIL      share of GPU memory     (default 0.8)
#   VLLM_REASONING_PARSER  auto | none | <parser>  (default auto, picked from the model name)
#   VLLM_CONCURRENCY       requests in flight      (default 32)
#   VLLM_IMAGE             server image            (default vllm/vllm-openai:v0.31.0)
#   VLLM_EXTRA_ARGS        extra `vllm serve` flags
#   VLLM_QUANTIZATION      fallback only: quantize a bf16 checkpoint on load (e.g. fp8).
#                          Prefer a pre-quantized repo (Qwen/...-FP8, RedHatAI/...-FP8-dynamic).
#                          Logs then go to logs/<benchmark>/<repo>-otf-<quant>/ so they never
#                          mix with runs of the unquantized repo.
#   VLLM_LOG_SUFFIX        appended to the log folder, e.g. -v100 for runs on other hardware
#                          (its own folder, so its own run_id in configs/v1_manifest.yaml)
#
# Logs: logs/<benchmark>/<repo name, lowercased>/<prompt>/ for the system set and
# logs/<benchmark>/<repo name, lowercased>/<set>/<prompt>/ for the others. With --limit
# (smoke tests) they go to logs/_smoke/... instead, so a later full run doesn't skip those prompts.
# The config block of every log records QUANTIZATION (from the repo name or
# VLLM_QUANTIZATION), the vLLM version and a chat-template fingerprint.
# When the sweep ends (not with --limit), its raw logs (this prompt set only) are checked with
# verify_traces.py before the upload: report in logs/vllm_sweep/verify/<model>/[<set>/]verify_report.md.
# A FAIL still uploads, but the run exits non-zero (listed as FAILED in a --models queue).
# The upload holds only the files this run wrote (list: logs/vllm_sweep/upload/), never the whole
# model folder, which would push older local copies of other prompt folders over newer files on HF
# (in 2026-12 it wiped judge scores that way). Prompt folders skipped as already done are not
# uploaded again; if their own run never got to its upload, push them with upload_logs.py --files-from.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ORIG_ARGS=("$@")

BENCHMARKS=""
PROMPT_SET="system"
PROMPTS=""
MODELS=""
MODEL_CFG="model"
CONCURRENCY=""
QUANTIZATION=""
GPUS=""
TP=""
DP=""
PORT=""
LIMIT=""
NUM_ROUNDS=""
OVERWRITE=false
UPLOAD=true
TIMEOUT=1800
ENV_FILE="$PROJECT_ROOT/.env"
FORCE=false
FOREGROUND=false
INNER=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --benchmarks)  BENCHMARKS="$2";  shift 2 ;;
    --prompt-set)  PROMPT_SET="$2";  shift 2 ;;
    --prompts)     PROMPTS="$2";     shift 2 ;;
    --models)      MODELS="$2";      shift 2 ;;
    --model-cfg)   MODEL_CFG="$2";   shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --quantization) QUANTIZATION="$2"; shift 2 ;;
    --gpus)        GPUS="$2";        shift 2 ;;
    --tp)          TP="$2";          shift 2 ;;
    --dp)          DP="$2";          shift 2 ;;
    --port)        PORT="$2";        shift 2 ;;
    --limit)      LIMIT="$2";       shift 2 ;;
    --num-rounds)  NUM_ROUNDS="$2";  shift 2 ;;
    --overwrite)   OVERWRITE=true;   shift   ;;
    --no-upload)   UPLOAD=false;     shift   ;;
    --timeout)     TIMEOUT="$2";     shift 2 ;;
    --env-file)    ENV_FILE="$2";    shift 2 ;;
    --force)       FORCE=true;       shift   ;;
    --foreground)  FOREGROUND=true;  shift   ;;
    --_inner)      INNER=true;       shift   ;;   # internal: running inside screen
    -h|--help)     sed -n '2,73p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

[[ -n "$BENCHMARKS" ]] || { echo "ERROR: --benchmarks is required (e.g. --benchmarks aime24,gpqa)"; exit 1; }
[[ -f "$ENV_FILE" ]] || { echo "ERROR: env file not found: $ENV_FILE"; exit 1; }
[[ -f "$PROJECT_ROOT/configs/${MODEL_CFG}.yaml" ]] || { echo "ERROR: model config not found: configs/${MODEL_CFG}.yaml"; exit 1; }
compgen -G "$PROJECT_ROOT/configs/prompts/$PROMPT_SET/*.txt" >/dev/null || {
  echo "ERROR: no prompt set '$PROMPT_SET' (no .txt files in configs/prompts/$PROMPT_SET/)"; exit 1; }
# where a prompt's logs go below <benchmark>/<model>/: <prompt>/ for the system set, <set>/<prompt>/ otherwise
SET_DIR=""; [[ "$PROMPT_SET" != "system" ]] && SET_DIR="$PROMPT_SET/"

# value of KEY in the env file, without inline comments or whitespace
_env_val() { grep -E "^$1=" "$ENV_FILE" 2>/dev/null | tail -1 | cut -d= -f2- | sed 's/[[:space:]]#.*$//' | tr -d '[:space:]' || true; }

IFS=',' read -ra MODEL_LIST <<< "$MODELS"
QUEUE=false; (( ${#MODEL_LIST[@]} > 1 )) && QUEUE=true
VLLM_MODEL="${MODEL_LIST[0]:-$(_env_val VLLM_MODEL)}"
VLLM_PORT="$(_env_val VLLM_PORT)";                   VLLM_PORT="${VLLM_PORT:-20100}"
VLLM_GPU_LABEL="$(_env_val VLLM_GPU_LABEL)";         VLLM_GPU_LABEL="${VLLM_GPU_LABEL:-0}"
VLLM_REASONING_PARSER="$(_env_val VLLM_REASONING_PARSER)"
VLLM_REASONING_PARSER="${VLLM_REASONING_PARSER:-auto}"
# VLLM_EXTRA_ARGS may contain spaces, so read it without stripping them
ENV_EXTRA_ARGS="$(grep -E '^VLLM_EXTRA_ARGS=' "$ENV_FILE" 2>/dev/null | tail -1 | cut -d= -f2- | sed 's/^"//; s/"$//' || true)"
CONCURRENCY="${CONCURRENCY:-$(_env_val VLLM_CONCURRENCY)}"
CONCURRENCY="${CONCURRENCY:-32}"

# --gpus / --tp / --port override the env file (docker compose takes exported variables over
# --env-file values); each GPU set gets its own container, compose project and port
VLLM_GPU_IDS="$(_env_val VLLM_GPU_IDS)";             VLLM_GPU_IDS="${VLLM_GPU_IDS:-0}"
if [[ -n "$GPUS" ]]; then
  [[ "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "ERROR: --gpus takes comma-separated GPU ids, e.g. 2,3"; exit 1; }
  IFS=',' read -ra GPU_LIST <<< "$GPUS"
  VLLM_GPU_IDS="$GPUS"
  VLLM_GPU_LABEL="${GPUS//,/}"
  VLLM_PORT=$(( 20100 + GPU_LIST[0] ))
  PROJECT_BASE="$(_env_val COMPOSE_PROJECT_NAME)"
  export COMPOSE_PROJECT_NAME="${PROJECT_BASE:-$USER}_${VLLM_GPU_LABEL}"
  TP="${TP:-$(( ${#GPU_LIST[@]} / ${DP:-1} ))}"
  (( TP * ${DP:-1} == ${#GPU_LIST[@]} )) || {
    echo "ERROR: --tp $TP x --dp ${DP:-1} must equal the ${#GPU_LIST[@]} GPUs in --gpus $GPUS"; exit 1; }
fi
[[ -n "$PORT" ]] && VLLM_PORT="$PORT"
export VLLM_GPU_IDS VLLM_GPU_LABEL VLLM_PORT
if [[ -n "$TP$DP" ]]; then
  ENV_EXTRA_ARGS="$(sed -E 's/--(tensor|data)-parallel-size[ =][0-9]+//g; s/  +/ /g; s/^ //; s/ $//' <<< "$ENV_EXTRA_ARGS")"
  ENV_EXTRA_ARGS="${ENV_EXTRA_ARGS:+$ENV_EXTRA_ARGS }--tensor-parallel-size ${TP:-1}"
  if (( ${DP:-1} > 1 )); then ENV_EXTRA_ARGS+=" --data-parallel-size $DP"; fi
fi

[[ -n "$VLLM_MODEL" ]] || { echo "ERROR: VLLM_MODEL is not set in $ENV_FILE (or pass --models)"; exit 1; }

# Reasoning parser: lets vLLM separate thinking from the answer and enforce thinking_token_budget
if [[ "$VLLM_REASONING_PARSER" == "auto" ]]; then
  lower="$(echo "$VLLM_MODEL" | tr '[:upper:]' '[:lower:]')"
  case "$lower" in
    *deepseek-r1*|*r1-distill*|*qwq*) PARSER="deepseek_r1" ;;
    # Instruct models (e.g. Qwen3-4B-Instruct-2507) never think; the qwen3 parser
    # would label their whole reply as reasoning and leave the answer empty
    *qwen3*instruct*)                 PARSER="" ;;
    *qwen3*)                          PARSER="qwen3" ;;
    *gemma-4*|*gemma4*)               PARSER="gemma4" ;;
    # Ministral 3 Reasoning thinks inside [THINK] ... [/THINK]. mistral_turn is vLLM's
    # mistral parser fixed to ignore the [THINK]...[/THINK] example in Mistral's system
    # prompt (src/vllm_plugins/mistral_turn_parser.py, loaded below). Use with
    # --model-cfg model_ministral_reasoning (forces [/THINK]) and --tokenizer-mode hf
    # in VLLM_EXTRA_ARGS. Ministral Instruct never thinks and gets no parser.
    *ministral*reasoning*)            PARSER="mistral_turn" ;;
    *)                                PARSER="" ;;
  esac
elif [[ "$VLLM_REASONING_PARSER" == "none" ]]; then
  PARSER=""
else
  PARSER="$VLLM_REASONING_PARSER"
fi

MAX_NUM_SEQS=$(( CONCURRENCY > 32 ? CONCURRENCY : 32 ))
EXTRA_ARGS="$ENV_EXTRA_ARGS${PARSER:+ --reasoning-parser $PARSER}"
# a parser from src/vllm_plugins (mounted at /vllm_plugins) must be loaded first
[[ "$PARSER" == "mistral_turn" ]] && EXTRA_ARGS+=" --reasoning-parser-plugin /vllm_plugins/mistral_turn_parser.py"

# Sampling semantics and forced end-of-thinking string from the model config.
# llamacpp: load the logits processor that reproduces llama.cpp's sampler (the phase-1
# runs), and tell the eval it is loaded. forced_think_end becomes vLLM's
# reasoning_end_str (the YAML double-quoted string is valid JSON as is).
MODEL_CFG_FILE="$PROJECT_ROOT/configs/${MODEL_CFG}.yaml"
SAMPLER_SEMANTICS="$(sed -nE 's/^sampler_semantics:[[:space:]]*([a-z]+).*/\1/p' "$MODEL_CFG_FILE" | tail -1)"
SAMPLER_SEMANTICS="${SAMPLER_SEMANTICS:-llamacpp}"
THINK_END_JSON="$(sed -nE 's/^forced_think_end:[[:space:]]*("([^"\\]|\\.)*").*/\1/p' "$MODEL_CFG_FILE" | tail -1)"
THINK_END_JSON="${THINK_END_JSON:-\"\\n</think>\\n\\n\"}"
LLAMACPP_SAMPLING=0
if [[ "$SAMPLER_SEMANTICS" == "llamacpp" ]]; then
  EXTRA_ARGS+=" --logits-processors llamacpp_sampling:LlamaCppSampling"
  LLAMACPP_SAMPLING=1
fi
[[ -n "$PARSER" ]] && EXTRA_ARGS+=" --reasoning-config '{\"reasoning_end_str\": ${THINK_END_JSON}}'"
CONTAINER="${USER}_vllm_GPU_${VLLM_GPU_LABEL}"
MODEL_SHORT="$(basename "$VLLM_MODEL" | tr '[:upper:]' '[:lower:]')"

# Quantization label for the logs (vLLM can't report it). Pre-quantized repos carry it
# in their name; VLLM_QUANTIZATION quantizes on load and gets its own log folder.
VLLM_QUANTIZATION="${QUANTIZATION:-$(_env_val VLLM_QUANTIZATION)}"
if [[ -n "$VLLM_QUANTIZATION" ]]; then
  EXTRA_ARGS+=" --quantization $VLLM_QUANTIZATION"
  MODEL_SHORT="${MODEL_SHORT}-otf-${VLLM_QUANTIZATION}"
  QUANT_LABEL="${VLLM_QUANTIZATION}-otf"
else
  case "$MODEL_SHORT" in
    *fp8-dynamic*) QUANT_LABEL="FP8-dynamic" ;;
    *fp8*)         QUANT_LABEL="FP8" ;;
    *awq*)         QUANT_LABEL="AWQ" ;;
    *gptq*)        QUANT_LABEL="GPTQ" ;;
    *)             QUANT_LABEL="bf16" ;;
  esac
fi
MODEL_SHORT="${MODEL_SHORT}$(_env_val VLLM_LOG_SUFFIX)"
LOG_ROOT="logs"
[[ -n "$LIMIT" ]] && LOG_ROOT="logs/_smoke"
SCREEN_NAME="$(echo "$MODEL_SHORT" | tr '.-' '__')_vllm"
$QUEUE && SCREEN_NAME="vllm_queue"

# ---------- outer: pre-flight, then hand off to a screen session ----------
if ! $INNER; then
  echo ""
  echo "============================================"
  echo "  vLLM sweep — $(date)"
  echo "  Model       : ${MODELS:-$VLLM_MODEL}"
  $QUEUE || echo "  Parser      : ${PARSER:-none}"
  echo "  Sampling    : $SAMPLER_SEMANTICS semantics (configs/${MODEL_CFG}.yaml), forced end ${THINK_END_JSON}"
  $QUEUE || echo "  Quantization: $QUANT_LABEL   (logs: $LOG_ROOT/<benchmark>/$MODEL_SHORT/)"
  echo "  Benchmarks  : $BENCHMARKS"
  echo "  Prompts     : ${PROMPTS:-all} (set: $PROMPT_SET, configs/prompts/$PROMPT_SET/)"
  echo "  GPUs        : $VLLM_GPU_IDS${TP:+ (TP $TP${DP:+ x DP $DP})}   (container ${USER}_vllm_GPU_${VLLM_GPU_LABEL})"
  echo "  Concurrency : $CONCURRENCY   (port $VLLM_PORT)"
  [[ -n "$LIMIT" ]] && echo "  Limit       : $LIMIT"
  echo "============================================"
  echo ""

  OTHERS=$(docker ps --format '{{.Names}}' | grep -E "^${USER}_(llm|bench)_" || true)
  if [[ -n "$OTHERS" ]] && ! $FORCE; then
    echo "WARNING: other model containers are running and share GPU memory/bandwidth:"
    echo "$OTHERS" | sed 's/^/    /'
    echo "  vLLM may fail to start with --gpu-memory-utilization set. Stop them first, e.g.:"
    echo "    docker compose stop llm_1 llm_2 llm_3"
    read -rp "  Continue anyway? [y/N] " ans
    [[ "$ans" == [yY]* ]] || exit 1
  fi

  if ! $FOREGROUND; then
    command -v screen >/dev/null 2>&1 || { echo "ERROR: screen not found — install it or use --foreground"; exit 1; }
    mkdir -p "$PROJECT_ROOT/logs/vllm_sweep"
    LOG_FILE="$PROJECT_ROOT/logs/vllm_sweep/$($QUEUE && echo queue || echo "$MODEL_SHORT")_$(date +%Y%m%d_%H%M%S).log"
    if screen -ls 2>/dev/null | grep -qF ".$SCREEN_NAME"; then
      echo "ERROR: screen '$SCREEN_NAME' already exists (a sweep for this model is running?)."
      echo "       Attach: screen -r $SCREEN_NAME    or kill it: screen -S $SCREEN_NAME -X quit"
      exit 1
    fi
    ARGS_Q="$(printf '%q ' "${ORIG_ARGS[@]}")"
    screen -dmS "$SCREEN_NAME" bash -c \
      "bash '$SCRIPT_DIR/$(basename "$0")' $ARGS_Q --force --_inner 2>&1 | tee -a '$LOG_FILE'; echo ''; echo '=== Done: $SCREEN_NAME — press Enter to close ==='; read"
    echo "  Launched in screen '$SCREEN_NAME'"
    echo "    Attach:  screen -r $SCREEN_NAME     (detach: Ctrl-A D)"
    echo "    Log:     ${LOG_FILE#$PROJECT_ROOT/}"
    echo "    Results: $LOG_ROOT/<benchmark>/$($QUEUE && echo '<model>' || echo "$MODEL_SHORT")/${SET_DIR}<prompt>/"
    exit 0
  fi
fi

# ---------- queue: run this script once per model, one after another ----------
if $QUEUE; then
  CHILD_ARGS=(); skip=false
  for a in "${ORIG_ARGS[@]}"; do
    if $skip; then skip=false; continue; fi
    case "$a" in
      --models) skip=true ;;
      --foreground|--_inner|--force) ;;
      *) CHILD_ARGS+=("$a") ;;
    esac
  done
  PASSED=(); FAILED=()
  for i in "${!MODEL_LIST[@]}"; do
    m="${MODEL_LIST[$i]}"
    echo ""
    echo "==================== [$((i + 1))/${#MODEL_LIST[@]}] $m ===================="
    if bash "$SCRIPT_DIR/$(basename "$0")" "${CHILD_ARGS[@]}" --models "$m" --force --_inner; then
      PASSED+=("$m")
    else
      FAILED+=("$m")
    fi
  done
  echo ""
  echo "Queue finished: ${#PASSED[@]} passed, ${#FAILED[@]} failed"
  for m in "${FAILED[@]+"${FAILED[@]}"}"; do echo "  FAILED: $m"; done
  [[ ${#FAILED[@]} -eq 0 ]]
  exit
fi

# ---------- inner (or --foreground): start vLLM, run the sweep, stop vLLM ----------
cd "$PROJECT_ROOT"

stop_server() {
  echo ""
  echo "Stopping vLLM ($CONTAINER)..."
  docker compose --env-file "$ENV_FILE" --profile vllm stop vllm >/dev/null 2>&1 || true
}
trap stop_server EXIT

# Fix HF cache dirs that Docker may have created as root
if [[ -d "$HOME/.cache/huggingface" ]]; then
  sudo -n chown -R "$USER:$USER" "$HOME/.cache/huggingface" 2>/dev/null || true
fi

echo "[1/3] Starting vLLM: $VLLM_MODEL"
export VLLM_MODEL
export VLLM_MAX_NUM_SEQS="$MAX_NUM_SEQS"
export VLLM_EXTRA_ARGS="$EXTRA_ARGS"
docker compose --env-file "$ENV_FILE" --profile vllm up -d --force-recreate vllm

echo "[2/3] Waiting for http://localhost:$VLLM_PORT/health (first load can take 10-15 min)..."
ELAPSED=0
while true; do
  CODE=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:$VLLM_PORT/health" || true)
  [[ "$CODE" == "200" ]] && { echo "      -> Ready (${ELAPSED}s)"; break; }
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "ERROR: $CONTAINER exited during startup. Last log lines:"
    docker logs --tail 40 "$CONTAINER" 2>&1 || true
    exit 1
  fi
  if (( ELAPSED >= TIMEOUT )); then
    echo "ERROR: vLLM not healthy after ${TIMEOUT}s. Last log lines:"
    docker logs --tail 40 "$CONTAINER" 2>&1 || true
    exit 1
  fi
  sleep 10
  ELAPSED=$((ELAPSED + 10))
done

SWEEP_CMD="python run_sweep.py --model ../configs/${MODEL_CFG}.yaml --benchmarks $BENCHMARKS --prompt-set $PROMPT_SET --concurrency $CONCURRENCY --log-root $LOG_ROOT"
[[ -n "$PROMPTS" ]]    && SWEEP_CMD+=" --prompts $PROMPTS"
[[ -n "$LIMIT" ]]      && SWEEP_CMD+=" --limit $LIMIT"
[[ -n "$NUM_ROUNDS" ]] && SWEEP_CMD+=" --num-rounds $NUM_ROUNDS"
$OVERWRITE             && SWEEP_CMD+=" --overwrite"
UPLOAD_LIST="logs/vllm_sweep/upload/${MODEL_SHORT}_${PROMPT_SET}_port${VLLM_PORT}.txt"   # one per server
[[ -z "$LIMIT" ]] && $UPLOAD && SWEEP_CMD+=" --upload-list $UPLOAD_LIST"

RUN_CMD="$SWEEP_CMD"
if [[ -z "$LIMIT" ]]; then
  # Check this run's own logs (counts, missing fields, model in the manifest), then upload either way
  RUN_CMD+="; rc=\$?"
  RUN_CMD+="; python ../scripts/verify_traces.py --logs-dir logs --models $MODEL_SHORT --benchmarks $BENCHMARKS --prompt-set $PROMPT_SET --out-dir logs/vllm_sweep/verify/$MODEL_SHORT/$SET_DIR; vrc=\$?"
  $UPLOAD && RUN_CMD+="; python upload_logs.py --root $LOG_ROOT --files-from $UPLOAD_LIST -m '$MODEL_SHORT: $BENCHMARKS ($PROMPT_SET prompts) from $(hostname)' || echo 'WARNING: HF upload failed, logs are still local'"
  RUN_CMD+="; exit \$(( rc ? rc : vrc ))"
fi

echo "[3/3] Running sweep: $SWEEP_CMD"
docker compose --env-file "$ENV_FILE" run --rm -T --no-deps \
  -e MODEL="$VLLM_MODEL" \
  -e PORT="$VLLM_PORT" \
  -e ENGINE=vllm \
  -e MODEL_DIR="$MODEL_SHORT" \
  -e QUANTIZATION="$QUANT_LABEL" \
  -e VLLM_LLAMACPP_SAMPLING="$LLAMACPP_SAMPLING" \
  -e PYTHONUNBUFFERED=1 \
  eval \
  bash -c "pip install -q -r /app/requirements.txt && $RUN_CMD"

echo ""
echo "Sweep finished. Results: $LOG_ROOT/<benchmark>/$MODEL_SHORT/${SET_DIR}<prompt>/"
