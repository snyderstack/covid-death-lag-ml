#!/usr/bin/env bash
# Replay the frozen Stage 2 record (notebook 02) with the code it was run with,
# and check that it reproduces results/lag_targets_stage2_frozen.csv byte for byte.
#
# Nothing in this working copy is modified: the replay runs in a temporary git
# worktree at commit 6969d63 (the source notebook 02 imported) with notebook 02
# taken from commit 5457076 (where it was saved), and the CSV it writes stays in
# that temporary directory. Takes about 3 minutes.
#
# Usage (from the repository root, with the project virtualenv set up):
#   bash scripts/replay_stage2_frozen.sh
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
CODE_COMMIT=6969d63
NOTEBOOK_COMMIT=5457076
FROZEN="$ROOT/results/lag_targets_stage2_frozen.csv"
WORK="$(mktemp -d)/stage2-replay"

cleanup() { git -C "$ROOT" worktree remove --force "$WORK" >/dev/null 2>&1 || true; }
trap cleanup EXIT

git -C "$ROOT" cat-file -e "${CODE_COMMIT}^{commit}"     # needs full history (not a shallow clone)
git -C "$ROOT" cat-file -e "eda7860^{commit}"            # notebook section 4c reads this commit
git -C "$ROOT" worktree add --detach "$WORK" "$CODE_COMMIT" >/dev/null
git -C "$ROOT" show "$NOTEBOOK_COMMIT:notebooks/02_lag_targets_all.ipynb" > "$WORK/notebooks/02_lag_targets_all.ipynb"
rm -f "$WORK/results/lag_targets.csv"   # the temporary worktree's older copy; only a fresh write can pass

echo "Running notebook 02 at $CODE_COMMIT in $WORK ..."
(cd "$WORK/notebooks" && "$PY" -m jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=1800 --output replayed.ipynb 02_lag_targets_all.ipynb 2>&1 \
    | grep -v "WARNING" || true)

if [ ! -f "$WORK/results/lag_targets.csv" ]; then
  echo "FAILED: notebook 02 did not write a CSV (see $WORK/notebooks/replayed.ipynb)" >&2
  exit 1
fi
if cmp -s "$WORK/results/lag_targets.csv" "$FROZEN"; then
  echo "OK: replay reproduces results/lag_targets_stage2_frozen.csv byte for byte."
else
  echo "MISMATCH: replayed CSV differs from results/lag_targets_stage2_frozen.csv" >&2
  exit 1
fi
