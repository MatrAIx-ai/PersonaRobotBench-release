#!/bin/bash
# BOWLING (390 base; 391, 392 by clip) and the second BED 387 attempt after the path guard (387 _01 swept 11 mm into the
# head while approaching the side of the face). Physical controls on the current scripts, then Astra Medium per clip only
# if its own and its base contract's controls match the contract.
# Refuses to start unless the sign tests pass; stops at the first Codex usage-limit error.
set -u
cd /home/lucy/PersonaRobotBench/runs/v2d-wlasl || exit 3
export PRB_RUNTIME_ROOT=$PWD PRB_ISAAC_PYTHON=/home/lucy/PersonaRobotBench/.venv-isaacsim/bin/python PRB_ISAAC_WRAPPER=none \
       PRB_RUNTIME_DEPS=none PRB_ISAAC_LOCK=/home/lucy/PersonaRobotBench/runs/v2d-shared/isaac.lock PRB_GPU_INDEX=0
PY=$PRB_ISAAC_PYTHON
date
PYTHONPATH=/home/lucy/PersonaRobotBench/runs/v2d-testdeps "$PY" -m pytest -q -p no:cacheprovider \
  tests/test_sign_humanoid.py tests/test_components_sign_metrics.py tests/test_components_sign_scene.py
T=$?; echo "pytest exit $T"; [ $T -eq 0 ] || { echo "tests failed: no run started"; exit 5; }
run() { # clip contract mode tag
  "$PY" scripts/components_sign_humanoid_run.py --number $1 --contract configs/tasks/$2 --mode $3 --out outputs/wlasl_team/$4 \
    > outputs/wlasl_team/$4.runner.log 2>&1; echo "$4 runner exit $?"; }
gate() { # contract tag-prefix attempt modes...
  "$PY" -I - "$@" <<'PY'
import json, sys
from pathlib import Path
contract, prefix, attempt, modes = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
want = json.loads(Path('configs/tasks', contract).read_text())['controls_required']
ok = True
for mode in modes:
    d = Path('outputs/wlasl_team', f'{prefix}_{mode}_{attempt}')
    try:
        v = json.loads((d / 'episode/verification.json').read_text()); e = json.loads((d / 'execution.json').read_text())
        good = (v['task_outcome'] == want[mode] and e['launcher_exit'] == 0 and all(x['intact'] for x in e['input_integrity'].values())
                and (mode != 'positive' or v['physics_validation'] == 'PASS_SCOPED'))
        got = v['task_outcome']
    except Exception as exc:
        good, got = False, f'unreadable {exc}'
    ok &= good; print(f'gate {prefix}_{attempt} {mode}: want {want[mode]} got {got} {"OK" if good else "BAD"}')
print('GATE', prefix, attempt, 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
PY
}
astra() { # clip contract tag
  run $1 $2 astra $3
  if grep -rqs "hit your usage limit" outputs/wlasl_team/$3/inference; then echo "USAGE LIMIT in $3: batch stopped"; date; exit 4; fi; }
SWING="positive no_action static_in_front reversed_swing palm_down_swing wrong_handshape_5 wrong_handshape_s flat_swing high_swing"
SITE="positive no_action static_near_site single_contact wrong_handshape_5 wrong_handshape_s wrong_location wrong_contact_point wrong_orientation"
for m in $SWING; do run 390 wlasl_bowling_humanoid_v1.json $m 390bowling_control_${m}_01; done
gate wlasl_bowling_humanoid_v1.json 390bowling_control 01 $SWING; W=$?
for c in 391 392; do
  for m in positive no_action; do run $c wlasl_bowling_humanoid_v1_clip$c.json $m ${c}bowling_control_${m}_01; done
done
gate wlasl_bowling_humanoid_v1_clip391.json 391bowling_control 01 positive no_action; W1=$?
gate wlasl_bowling_humanoid_v1_clip392.json 392bowling_control 01 positive no_action; W2=$?
for m in $SITE; do run 387 wlasl_bed_humanoid_v1.json $m 387bed_control_${m}_02; done
gate wlasl_bed_humanoid_v1.json 387bed_control 02 $SITE; B=$?
[ $W -eq 0 ] && astra 390 wlasl_bowling_humanoid_v1.json 390bowling_astra_described_01 || echo "390: no model request"
[ $W -eq 0 ] && [ $W1 -eq 0 ] && astra 391 wlasl_bowling_humanoid_v1_clip391.json 391bowling_astra_described_01 || echo "391: no model request"
[ $W -eq 0 ] && [ $W2 -eq 0 ] && astra 392 wlasl_bowling_humanoid_v1_clip392.json 392bowling_astra_described_01 || echo "392: no model request"
[ $B -eq 0 ] && astra 387 wlasl_bed_humanoid_v1.json 387bed_astra_described_02 || echo "387: no model request"
date
