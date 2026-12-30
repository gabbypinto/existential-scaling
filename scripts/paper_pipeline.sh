#!/usr/bin/env bash
# Latest raw logs on HF -> verify -> data/v1/*_clean.jsonl -> check -> paper tables and stats in the
# Overleaf clone's data/ -> Overleaf. The Overleaf project is the one .overleaf/ is a clone of; to
# switch projects see guides/usage.md (sync_overleaf.sh).
#
# Usage:
#   bash scripts/paper_pipeline.sh                 # the whole chain on the latest HF revision
#   bash scripts/paper_pipeline.sh --dry-run       # leave the new files in .overleaf/data/, don't push
#   bash scripts/paper_pipeline.sh --publish       # the whole chain, then upload data/v1 to HF (v1/ in the logs repo) last
#   bash scripts/paper_pipeline.sh --publish-only  # only upload the local data/v1
#
# The manifest's hf.revision ("main" = the latest; a sha pins it) is resolved to one sha first, and
# verify_traces.py and normalize_traces.py both read that sha, so new uploads during a run are not
# mixed in. The sha ends up in data/v1/v1_build_info.json and in the header of data/logs/stats.txt.
# verify_traces.py stops the chain on hard issues (report in data/verify/). The upload (2.2 GB) needs
# HF_TOKEN with write access. PYTHON overrides the interpreter (default python3).

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"
PY="${PYTHON:-python3}"
BUILD=1
PUBLISH=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --publish)      PUBLISH=1; shift ;;
    --publish-only) BUILD=0; PUBLISH=1; shift ;;
    --dry-run)      DRY_RUN=1; shift ;;
    *) echo "ERROR: unknown argument: $1"; exit 1 ;;
  esac
done

read -r REPO REPO_TYPE REVISION < <("$PY" -c 'import yaml; h = yaml.safe_load(open("configs/v1_manifest.yaml"))["hf"]; print(h["repo"], h["repo_type"], h["revision"])')

publish() {
  local built
  built="$("$PY" -c 'import json; print(json.load(open("data/v1/v1_build_info.json"))["hf_revision"])')"
  "$PY" src/upload_logs.py --root data/v1 --path-in-repo v1 -m "data/v1 built from $built"
}

# --publish-only: upload the v1 already in data/v1, nothing else
if [[ $BUILD -eq 0 ]]; then
  [[ -f data/v1/v1_clean.jsonl && -f data/v1/v1_build_info.json ]] || { echo "ERROR: no data/v1 to publish; run the pipeline first"; exit 1; }
  echo "== 1/2 check_v1.py"
  "$PY" scripts/check_v1.py
  echo "== 2/2 upload data/v1 -> $REPO v1/"
  publish
  exit 0
fi

echo "== 1/6 Overleaf clone (.overleaf/)"
bash scripts/sync_overleaf.sh --pull

SHA="$("$PY" -c 'import sys; from huggingface_hub import HfApi
print(HfApi().repo_info(sys.argv[1], repo_type=sys.argv[2], revision=sys.argv[3]).sha)' "$REPO" "$REPO_TYPE" "$REVISION")"

echo "== 2/6 verify_traces.py ($REPO@$SHA, manifest revision: $REVISION)"
"$PY" scripts/verify_traces.py --revision "$SHA"

echo "== 3/6 normalize_traces.py -> data/v1/"
"$PY" scripts/normalize_traces.py --revision "$SHA"

echo "== 4/6 check_v1.py"
"$PY" scripts/check_v1.py

echo "== 5/6 build_paper_tables.py -> .overleaf/data/"
"$PY" scripts/build_paper_tables.py

echo "== 6/6 sync_overleaf.sh"
if [[ $DRY_RUN -eq 1 ]]; then
  bash scripts/sync_overleaf.sh --dry-run
else
  bash scripts/sync_overleaf.sh
fi

if [[ $PUBLISH -eq 1 ]]; then
  echo "== upload data/v1 -> $REPO v1/ (tables and Overleaf are already done)"
  publish
fi
