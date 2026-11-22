#!/bin/bash
# B04 phase 7 (2026-10-27): WALK 352 again. Its phase-6 episode (_01) stopped at the third model request with "Selected model is
# at capacity" (a provider capacity error; invalid, listed in outputs/wlasl_team/INVALID_USAGE_LIMIT.json). The scripts changed
# since phase 6 after an independent review of the hand-contact repair (the touch back-off checks the path in, refusals name the
# deepest pair of parts, a refused contact stage says where the hand stopped, the left finger spreads are observed), so the WALK
# controls run again first: the base contract's full set and 353's positive and no_action, as attempt 02. Astra Medium
# (description-assisted) for 352 only if they match; 353 passed in phase 6. Refuses to start unless the sign tests pass; stops at
# the first Codex usage-limit or model-capacity error.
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
controls() { # contract: every control the contract requires
  "$PY" -I -c "import json, sys; print(' '.join(json.load(open(sys.argv[1]))['controls_required']))" configs/tasks/$1; }
astra() { # clip contract tag
  run $1 $2 astra $3
  if grep -rqsE "hit your usage limit|model is at capacity" outputs/wlasl_team/$3/inference; then echo "USAGE LIMIT OR CAPACITY in $3: batch stopped"; date; exit 4; fi; }
# WALK variation 0, attempt 02: 352 base (on 354), 353 (on 354)
ALTERNATE=$(controls wlasl_walk_humanoid_v1.json)
for m in $ALTERNATE; do run 352 wlasl_walk_humanoid_v1.json $m 352walk_control_${m}_02; done
gate wlasl_walk_humanoid_v1.json 352walk_control 02 $ALTERNATE; W1=$?
for m in positive no_action; do run 353 wlasl_walk_humanoid_v1_clip353.json $m 353walk_control_${m}_02; done
gate wlasl_walk_humanoid_v1_clip353.json 353walk_control 02 positive no_action; W2=$?
echo "controls done"; date
if [ "${CONTROLS_ONLY:-0}" = 1 ]; then echo "CONTROLS_ONLY: no model request"; date; exit 0; fi
[ $W1 -eq 0 ] && [ $W2 -eq 0 ] && astra 352 wlasl_walk_humanoid_v1.json 352walk_astra_described_02 || echo "352: no model request"
date
