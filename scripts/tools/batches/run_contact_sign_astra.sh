#!/bin/bash
# Fresh physical controls (_02) for MOTHER (370), FINE (341) and FINE 342 wiring on the current scripts,
# then Astra Medium per clip only if that gloss's _02 controls all match its contract. The _01 controls
# predate the chin-site move (z 0.08 -> 0.09) and the thumb-field fix, so they never gate a model run.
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
gate() { # contract tag-prefix modes...
  "$PY" -I - "$@" <<'PY'
import json, sys
from pathlib import Path
contract, prefix, modes = sys.argv[1], sys.argv[2], sys.argv[3:]
want = json.loads(Path('configs/tasks', contract).read_text())['controls_required']
ok = True
for mode in modes:
    d = Path('outputs/wlasl_team', f'{prefix}_{mode}_02')
    try:
        v = json.loads((d / 'episode/verification.json').read_text()); e = json.loads((d / 'execution.json').read_text())
        good = (v['task_outcome'] == want[mode] and e['launcher_exit'] == 0 and all(x['intact'] for x in e['input_integrity'].values())
                and (mode != 'positive' or v['physics_validation'] == 'PASS_SCOPED'))
        got = v['task_outcome']
    except Exception as exc:
        good, got = False, f'unreadable {exc}'
    ok &= good; print(f'gate {prefix}_02 {mode}: want {want[mode]} got {got} {"OK" if good else "BAD"}')
print('GATE', prefix, 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
PY
}
astra() { # clip contract tag
  run $1 $2 astra $3
  if grep -rqs "hit your usage limit" outputs/wlasl_team/$3/inference; then echo "USAGE LIMIT in $3: batch stopped"; date; exit 4; fi; }
MODES="positive no_action static_near_site wrong_handshape_s wrong_handshape_closed wrong_location wrong_contact_point single_contact wrong_orientation"
for m in $MODES; do run 370 wlasl_mother_humanoid_v1.json $m 370mother_control_${m}_02; done
gate wlasl_mother_humanoid_v1.json 370mother_control $MODES; MOTHER_OK=$?
for m in $MODES; do run 341 wlasl_fine_humanoid_v1.json $m 341fine_control_${m}_02; done
gate wlasl_fine_humanoid_v1.json 341fine_control $MODES; FINE_OK=$?
for m in positive no_action; do run 342 wlasl_fine_humanoid_v1_clip342.json $m 342fine_control_${m}_02; done
gate wlasl_fine_humanoid_v1_clip342.json 342fine_control positive no_action; FINE342_OK=$?
[ $MOTHER_OK -eq 0 ] && astra 370 wlasl_mother_humanoid_v1.json 370mother_astra_described_01 || echo "370: no model request"
[ $FINE_OK -eq 0 ] && astra 341 wlasl_fine_humanoid_v1.json 341fine_astra_described_01 || echo "341: no model request"
[ $FINE_OK -eq 0 ] && [ $FINE342_OK -eq 0 ] && astra 342 wlasl_fine_humanoid_v1_clip342.json 342fine_astra_described_01 || echo "342: no model request"
date
