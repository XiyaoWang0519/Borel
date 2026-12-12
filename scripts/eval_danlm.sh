#!/usr/bin/env bash
# Duplicate strength of one history checkpoint against DanLM v1 with greedy
# play. Tribute follows the checkpoint: the fixed rule for every model trained
# so far, learned tribute only if the checkpoint is marked as having it.
# Keep seed 2026111001 and tribute fraction 0.5 fixed: results are comparable
# only on the same deal set (4,000 or 20,000 deals). Runs the batched
# evaluator on the Mac GPU; it matched the scalar CPU evaluator deal for deal
# where the two were compared.
# Checkpoints trained before the Nov 29, 2026 legal-play change were measured
# under earlier rules; those measurements are not directly comparable.
# Usage: scripts/eval_danlm.sh CHECKPOINT OUTPUT [--deals N]
set -euo pipefail
if [[ $# -ne 2 && $# -ne 4 ]]; then
  echo "Usage: $0 CHECKPOINT OUTPUT [--deals N]" >&2
  exit 2
fi
checkpoint="$1"; output="$2"; deals=4000
if [[ $# -eq 4 ]]; then
  [[ "$3" == --deals && "$4" =~ ^[1-9][0-9]*$ ]] || { echo "Expected --deals N" >&2; exit 2; }
  deals="$4"
fi
# Resolve paths relative to the caller before entering the checkout. A bare
# interpreter name such as "python3" is left for PATH lookup.
[[ "$checkpoint" == /* ]] || checkpoint="$PWD/$checkpoint"
[[ "$output" == /* ]] || output="$PWD/$output"
if [[ -n "${PY:-}" && "$PY" == */* && "$PY" != /* ]]; then PY="$PWD/$PY"; fi
if [[ -n "${DANLM_ROOT:-}" && "$DANLM_ROOT" != /* ]]; then DANLM_ROOT="$PWD/$DANLM_ROOT"; fi
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
if [ "${PY+x}" = x ]; then
  :
elif [ -n "${VIRTUAL_ENV:-}" ]; then
  PY="$VIRTUAL_ENV/bin/python"
elif [ -x .venv/bin/python ]; then
  PY=.venv/bin/python
elif [ -x .work/external/danlm-venv/bin/python ]; then
  PY=.work/external/danlm-venv/bin/python
else
  echo "Set PY, activate VIRTUAL_ENV, or provide .venv/bin/python or .work/external/danlm-venv/bin/python" >&2
  exit 1
fi
echo "Python: $PY"
export DANLM_ROOT="${DANLM_ROOT:-$ROOT/.work/external/DanLM}"
export PYTHONPATH="$ROOT/python:$ROOT/oracle:$ROOT"
if [[ -e "$output" || -L "$output" ]]; then
  echo "Refusing to replace $output" >&2
  exit 1
fi
# A checkpoint trained on another version of the rules engine may never have
# seen plays this engine offers (legal plays changed on 2026-11-29). Its score
# is then not comparable with numbers measured on the engine it trained with.
"$PY" - "$checkpoint" <<'PYEOF'
import sys
from pathlib import Path

from eval.history_policy import read_policy_payload
from infra.history_artifacts import engine_compatible

payload = read_policy_payload(Path(sys.argv[1]))
identity = payload.get("run_identity") if isinstance(payload, dict) else None
if not identity or not engine_compatible(identity):
    print("WARNING: this checkpoint was trained on a different version of the rules engine "
          "than the one evaluating it.\n         If legal plays changed in between (they did on "
          "2026-11-29), this result is not comparable\n         with scores measured under the "
          "rules it was trained with.", file=sys.stderr)
PYEOF
# Stage in the output directory and publish with an atomic no-overwrite link.
mkdir -p "$(dirname "$output")"
tmp=$(mktemp "$(dirname "$output")/.danlm-result.XXXXXX")
trap 'rm -f "$tmp"' EXIT
"$PY" -m eval.danlm.batched_arena duplicate --checkpoint "$checkpoint" \
  --deals "$deals" --seed 2026111001 --tribute-fraction 0.5 \
  --output "$tmp"
ln "$tmp" "$output"
echo "written $output"
