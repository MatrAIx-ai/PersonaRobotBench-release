#!/bin/bash
# B04 phase 6. Reruns after an interface repair (2026-10-27): in phase 5, HELP 343 and BEFORE 324 ran out of model decisions on
# refusals that did not say which parts of the hands would meet, and HELP 344 ended 10.1 mm deep in the left hand against the
# 10 mm bound because the controller planned up to the bound itself. The controller now plans 2 mm inside the bound, a touch
# stops short (by at most 1 cm) where another part of the right hand would press in deeper, refusals and short stops name the
# two parts that meet, and the HELP controls reach their start above the base by the lower chest. Contracts are unchanged.
# Then WALK variation 0 (352 base, 353 by clip, both calibrated on 354 outside B04): the hands change in turn between flat
# and turned in, one in each state, at least two swaps. Physical controls on the current scripts: each base contract's full set
# (read from the contract), each by-clip contract's positive and no_action (HELP and BEFORE as attempt 02, WALK as 01). Astra
# Medium (description-assisted) per clip only if its own and its base contract's controls match. Refuses to start unless the
# sign tests pass; stops at the first Codex usage-limit error.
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
  if grep -rqs "hit your usage limit" outputs/wlasl_team/$3/inference; then echo "USAGE LIMIT in $3: batch stopped"; date; exit 4; fi; }
# HELP variation 0, contract version 3 (unchanged), attempt 02: 343 base (on 344), 344 (on 343)
REST=$(controls wlasl_help_humanoid_v3.json)
for m in $REST; do run 343 wlasl_help_humanoid_v3.json $m 343helpv3_control_${m}_02; done
gate wlasl_help_humanoid_v3.json 343helpv3_control 02 $REST; H1=$?
for m in positive no_action; do run 344 wlasl_help_humanoid_v3_clip344.json $m 344helpv3_control_${m}_02; done
gate wlasl_help_humanoid_v3_clip344.json 344helpv3_control 02 positive no_action; H2=$?
# BEFORE variation 1 (unchanged), attempt 02: 324 (on 323)
DEPART=$(controls wlasl_before2_humanoid_v1.json)
for m in $DEPART; do run 324 wlasl_before2_humanoid_v1.json $m 324before2_control_${m}_02; done
gate wlasl_before2_humanoid_v1.json 324before2_control 02 $DEPART; B1=$?
# WALK variation 0, attempt 01: 352 base (on 354), 353 (on 354)
ALTERNATE=$(controls wlasl_walk_humanoid_v1.json)
for m in $ALTERNATE; do run 352 wlasl_walk_humanoid_v1.json $m 352walk_control_${m}_01; done
gate wlasl_walk_humanoid_v1.json 352walk_control 01 $ALTERNATE; W1=$?
for m in positive no_action; do run 353 wlasl_walk_humanoid_v1_clip353.json $m 353walk_control_${m}_01; done
gate wlasl_walk_humanoid_v1_clip353.json 353walk_control 01 positive no_action; W2=$?
echo "controls done"; date
if [ "${CONTROLS_ONLY:-0}" = 1 ]; then echo "CONTROLS_ONLY: no model request"; date; exit 0; fi
[ $H1 -eq 0 ] && astra 343 wlasl_help_humanoid_v3.json 343helpv3_astra_described_02 || echo "343: no model request"
[ $H1 -eq 0 ] && [ $H2 -eq 0 ] && astra 344 wlasl_help_humanoid_v3_clip344.json 344helpv3_astra_described_02 || echo "344: no model request"
[ $B1 -eq 0 ] && astra 324 wlasl_before2_humanoid_v1.json 324before2_astra_described_02 || echo "324: no model request"
[ $W1 -eq 0 ] && astra 352 wlasl_walk_humanoid_v1.json 352walk_astra_described_01 || echo "352: no model request"
[ $W1 -eq 0 ] && [ $W2 -eq 0 ] && astra 353 wlasl_walk_humanoid_v1_clip353.json 353walk_astra_described_01 || echo "353: no model request"
date
