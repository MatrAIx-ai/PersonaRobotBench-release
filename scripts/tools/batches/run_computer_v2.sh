#!/bin/bash
# B04 COMPUTER contract version 2 (loops counted from the first standstill inside the box): 319 (base, calibrated on 320) and
# 320 (by clip, calibrated on 319). Physical controls on the current scripts: the base contract's full set, the by-clip
# contract's positive and no_action. Astra Medium (description-assisted) per clip only if its own and the base contract's
# controls match. Refuses to start unless the sign tests pass; stops at the first Codex usage-limit error.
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
astra() { # clip contract tag
  run $1 $2 astra $3
  if grep -rqs "hit your usage limit" outputs/wlasl_team/$3/inference; then echo "USAGE LIMIT in $3: batch stopped"; date; exit 4; fi; }
CIRCLE="positive no_action static_in_place half_loop line_only wrong_plane wrong_handshape_5 wrong_handshape_s wrong_location"
for m in $CIRCLE; do run 319 wlasl_computer_humanoid_v2.json $m 319computerv2_control_${m}_$ATTEMPT; done
gate wlasl_computer_humanoid_v2.json 319computerv2_control $ATTEMPT $CIRCLE; B=$?
for m in positive no_action; do run 320 wlasl_computer_humanoid_v2_clip320.json $m 320computerv2_control_${m}_$ATTEMPT; done
gate wlasl_computer_humanoid_v2_clip320.json 320computerv2_control $ATTEMPT positive no_action; C=$?
echo "controls done"; date
if [ "${CONTROLS_ONLY:-0}" = 1 ]; then echo "CONTROLS_ONLY: no model request"; date; exit 0; fi
[ $B -eq 0 ] && astra 319 wlasl_computer_humanoid_v2.json 319computerv2_astra_described_$ATTEMPT || echo "319: no model request"
[ $B -eq 0 ] && [ $C -eq 0 ] && astra 320 wlasl_computer_humanoid_v2_clip320.json 320computerv2_astra_described_$ATTEMPT || echo "320: no model request"
date
