#!/bin/bash
# B04 phase 5 (two-handed signs with hand contact): HELP variation 0 contract version 3 (version 2 plus the right fist resting
# still on the left palm: version 2's brief_touch control passed in physics and no model ran on it; 343 base on 344, 344 on
# 343), BEFORE variation 1 (324: the right fingers touch the left fingers, then the right hand moves away from the still left
# hand; calibrated on 323) and COMPUTER variation 0 (313: the right C hand moves along the top of the left forearm held across
# the body; calibrated on 314). Physical controls on the current scripts: each base contract's full set (read from the
# contract), each by-clip contract's positive and no_action. Astra Medium (description-assisted) per clip only if its own and
# its base contract's controls match. Refuses to start unless the sign tests pass; stops at the first Codex usage-limit error.
set -u
cd /home/lucy/PersonaRobotBench/runs/v2d-wlasl || exit 3
export PRB_RUNTIME_ROOT=$PWD PRB_ISAAC_PYTHON=/home/lucy/PersonaRobotBench/.venv-isaacsim/bin/python PRB_ISAAC_WRAPPER=none \
       PRB_RUNTIME_DEPS=none PRB_ISAAC_LOCK=/home/lucy/PersonaRobotBench/runs/v2d-shared/isaac.lock PRB_GPU_INDEX=0
PY=$PRB_ISAAC_PYTHON
ATTEMPT=${1:-01}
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
  if grep -rqs "hit your usage limit" outputs/wlasl_team/$3/inference; then echo "USAGE LIMIT in $3: batch stopped"; date; exit 4; fi; }
# HELP variation 0, contract version 3: 343 base (on 344), 344 (on 343)
REST=$(controls wlasl_help_humanoid_v3.json)
for m in $REST; do run 343 wlasl_help_humanoid_v3.json $m 343helpv3_control_${m}_$ATTEMPT; done
gate wlasl_help_humanoid_v3.json 343helpv3_control $ATTEMPT $REST; H1=$?
for m in positive no_action; do run 344 wlasl_help_humanoid_v3_clip344.json $m 344helpv3_control_${m}_$ATTEMPT; done
gate wlasl_help_humanoid_v3_clip344.json 344helpv3_control $ATTEMPT positive no_action; H2=$?
# BEFORE variation 1: 324 (on 323)
DEPART=$(controls wlasl_before2_humanoid_v1.json)
for m in $DEPART; do run 324 wlasl_before2_humanoid_v1.json $m 324before2_control_${m}_$ATTEMPT; done
gate wlasl_before2_humanoid_v1.json 324before2_control $ATTEMPT $DEPART; B1=$?
# COMPUTER variation 0: 313 (on 314)
FOREARM=$(controls wlasl_computer_forearm_humanoid_v1.json)
for m in $FOREARM; do run 313 wlasl_computer_forearm_humanoid_v1.json $m 313computer0_control_${m}_$ATTEMPT; done
gate wlasl_computer_forearm_humanoid_v1.json 313computer0_control $ATTEMPT $FOREARM; C1=$?
echo "controls done"; date
if [ "${CONTROLS_ONLY:-0}" = 1 ]; then echo "CONTROLS_ONLY: no model request"; date; exit 0; fi
[ $H1 -eq 0 ] && astra 343 wlasl_help_humanoid_v3.json 343helpv3_astra_described_$ATTEMPT || echo "343: no model request"
[ $H1 -eq 0 ] && [ $H2 -eq 0 ] && astra 344 wlasl_help_humanoid_v3_clip344.json 344helpv3_astra_described_$ATTEMPT || echo "344: no model request"
[ $B1 -eq 0 ] && astra 324 wlasl_before2_humanoid_v1.json 324before2_astra_described_$ATTEMPT || echo "324: no model request"
[ $C1 -eq 0 ] && astra 313 wlasl_computer_forearm_humanoid_v1.json 313computer0_astra_described_$ATTEMPT || echo "313: no model request"
date
