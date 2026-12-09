#!/usr/bin/env bash
# Commit and push the generated paper files in the local Overleaf clone (.overleaf/) over Overleaf Git.
# The scripts write straight into the clone's data/ folder:
#   data/tables/, data/plots/, data/logs/   scripts/build_paper_tables.py
#   data/appendix/                          scripts/backend_parity.py
# Only <dest> is committed; the prose (template.tex etc.) is left alone.
#
# Usage:
#   bash scripts/sync_overleaf.sh --pull       # clone the project into .overleaf/, or update it (before generating)
#   bash scripts/sync_overleaf.sh --dry-run    # list what changed under data/, commit nothing
#   bash scripts/sync_overleaf.sh              # commit data/ and push (rebased onto Overleaf's latest version)
#
# --dest       folder inside the Overleaf project to commit (default: data); never edit it in Overleaf
# --url        Overleaf Git URL, https://git.overleaf.com/<project-id> (default: $OVERLEAF_GIT_URL);
#              needed only for the first --pull
# --clone-dir  local clone of the Overleaf project (default: .overleaf, gitignored)
#
# Auth: on the first clone git asks for a username ("git") and password (your Overleaf Git token,
# from Overleaf Account Settings -> Git Integration); the macOS keychain remembers it.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="data"
URL="${OVERLEAF_GIT_URL:-}"
CLONE="$PROJECT_ROOT/.overleaf"
DRY_RUN=0
PULL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest)      DEST="$2";  shift 2 ;;
    --url)       URL="$2";   shift 2 ;;
    --clone-dir) CLONE="$2"; shift 2 ;;
    --dry-run)   DRY_RUN=1;  shift   ;;
    --pull)      PULL=1;     shift   ;;
    *) echo "ERROR: unknown argument: $1"; exit 1 ;;
  esac
done

DEST="${DEST%/}"
case "$DEST" in
  ""|"."|/*|*..*) echo "ERROR: --dest must be a subfolder of the Overleaf project, got '$DEST'"; exit 1 ;;
esac

if [[ -d "$CLONE/.git" ]]; then
  ORIGIN="$(git -C "$CLONE" remote get-url origin)"
  [[ -z "$URL" || "$URL" == "$ORIGIN" ]] || { echo "ERROR: $CLONE is a clone of $ORIGIN, not $URL"; exit 1; }
elif [[ $PULL -eq 1 ]]; then
  [[ ! -e "$CLONE" ]] || { echo "ERROR: $CLONE exists but is not a git clone; move it away and rerun --pull"; exit 1; }
  [[ -n "$URL" ]] || { echo "ERROR: no Overleaf Git URL; pass --url or set OVERLEAF_GIT_URL"; exit 1; }
  git clone --quiet "$URL" "$CLONE"
  echo "Cloned Overleaf into $CLONE"
  exit 0
else
  echo "ERROR: no Overleaf clone at $CLONE; run: bash scripts/sync_overleaf.sh --pull"
  exit 1
fi

if [[ $PULL -eq 1 ]]; then
  git -C "$CLONE" pull --quiet --rebase --autostash
  echo "Updated $CLONE to Overleaf's latest version"
  exit 0
fi

git -C "$CLONE" add -A -- "$DEST"
CHANGES="$(git -C "$CLONE" status --short -- "$DEST")"
if [[ -z "$CHANGES" ]]; then
  echo "Nothing to sync: no changes under $DEST/ in $CLONE"
  exit 0
fi
echo "Changes to $DEST/:"
echo "$CHANGES"

if [[ $DRY_RUN -eq 1 ]]; then
  git -C "$CLONE" reset --quiet -- "$DEST"   # unstage; the files stay in the clone
  echo "Dry run: nothing committed or pushed."
  exit 0
fi

SHA="$(git -C "$PROJECT_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
[[ -z "$(git -C "$PROJECT_ROOT" status --porcelain -- scripts src 2>/dev/null)" ]] || SHA="$SHA-dirty"
git -C "$CLONE" commit --quiet -m "Update $DEST/ from $(basename "$PROJECT_ROOT") $SHA"
git -C "$CLONE" pull --quiet --rebase --autostash
git -C "$CLONE" push --quiet
echo "Pushed to Overleaf: $DEST/ ($(basename "$PROJECT_ROOT") $SHA)"
