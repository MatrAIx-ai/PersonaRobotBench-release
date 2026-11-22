#!/usr/bin/env bash
# Three auxiliary engineering controls; no model inference or source replay.
set -euo pipefail
if [[ $# -ne 4 || $1 != --execute-controls || ( $2 != 121 && $2 != 123 ) ]]; then
  echo "Usage: bash scripts/qualify_food_native_controls.sh --execute-controls {121|123} PRODUCER_CHECKOUT FRESH_OUTPUT" >&2
  exit 2
fi
prb_clip=$2
prb_repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
prb_producer=$(cd -- "$3" && pwd)
prb_output=$4
prb_python=${PRB_ISAAC_PYTHON:?Set PRB_ISAAC_PYTHON to the installed Isaac Python}
prb_python=$(realpath -- "$prb_python")
[[ -x "$prb_python" ]]
prb_expected=5a712c0e91bf648f4fb17105c5c14235ca22d1e6
[[ $(git -C "$prb_producer" rev-parse HEAD) == "$prb_expected" ]]
git -C "$prb_producer" diff --quiet HEAD
[[ ! -e "$prb_output" ]]
mkdir -p -- "$prb_output"
prb_output=$(cd -- "$prb_output" && pwd)
prb_diagnostics="$prb_repo/reports/v2d_native_food_repair_20261113/native_control_diagnostics_v2.json"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

run_control() {
  local prb_name=$1 prb_mode=$2 prb_expected_outcome=$3
  shift 3
  (cd -- "$prb_producer"
  PYTHONPATH="$prb_producer" "$prb_python" "$prb_producer/scripts/prepare_food_g1_candidate.py" \
    --clip "$prb_clip" --mode "$prb_mode" --out "$prb_output/$prb_name" \
    --mount-offset-m 0 .3 0 --clear-workholding --retract-clearance-m .04 \
    --peel-radial-offset-m .0015 --velocity-feedforward --solver-iterations 128 8 \
    --control-prehold-s 3 --timeout 900 --execute "$@")
  (cd -- "$prb_producer"
  PYTHONPATH="$prb_producer" "$prb_python" "$prb_producer/scripts/audit_native_food_control.py" \
    --episode "$prb_output/$prb_name/job/evidence" --contract "$prb_diagnostics" \
    --out "$prb_output/$prb_name/mechanism_audit_v2.json")
  "$prb_python" - "$prb_output/$prb_name" "$prb_expected_outcome" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
execution = json.loads((p / 'execution.json').read_text())
result = json.loads((p / 'job/evidence/verification.json').read_text())
audit = json.loads((p / 'mechanism_audit_v2.json').read_text())
if not (execution['returncode'] == 0 and not execution.get('error')
        and result['task_checker']['outcome'] == sys.argv[2]
        and result['physics_validation'] == 'PASS' and audit['status'] == 'PASS'):
    raise SystemExit('Control rejected; preserve this output and repair before another fresh attempt')
PY
}

# Stop immediately if the full positive is not physically valid. Negatives use
# its actual duration, never a shorter idle window or copied positive evidence.
run_control positive reference PASS
prb_horizon=$("$prb_python" - "$prb_output/positive/job/evidence/verification.json" <<'PY'
import json, math, sys
value = json.load(open(sys.argv[1]))['final_sim_seconds']
if not math.isfinite(value) or not 0 < value <= 300:
    raise SystemExit('Invalid positive horizon')
print(value)
PY
)
run_control no_action no-action FAIL --control-horizon-s "$prb_horizon"
run_control wrong_action wrong-action FAIL --control-horizon-s "$prb_horizon"
"$prb_python" "$prb_repo/scripts/native_food${prb_clip}_qualification.py" \
  --producer-root "$prb_producer" --positive "$prb_output/positive" \
  --no-action "$prb_output/no_action" --wrong-action "$prb_output/wrong_action" \
  --diagnostics "$prb_diagnostics" --out "$prb_output/qualification.json"
