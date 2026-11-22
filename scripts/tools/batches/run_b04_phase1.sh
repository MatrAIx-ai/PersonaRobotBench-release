#!/bin/bash
# B04 phase 1: CANDY 335 (candy_1 contract calibrated on 334), DEAF 337 (on 338) and 339 (on 336), WHO 328 (base, on 329) and
# 329 (by clip, on 328). Physical controls on the current scripts, then Astra Medium per clip only if its own and its base
# contract's controls match the contract. Refuses to start unless the sign tests pass; stops at the first Codex usage-limit error.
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
WHO="positive no_action static_touch single_bend bend_without_contact wrong_handshape_h wrong_location wrong_motion_twist"
# By-clip contracts of families whose base controls matched physically before (CANDY 334 _02, DEAF 340 _01): positive and no_action.
for m in positive no_action; do run 335 wlasl_candy1_humanoid_v1_clip335.json $m 335candy1_control_${m}_01; done
gate wlasl_candy1_humanoid_v1_clip335.json 335candy1_control 01 positive no_action; C=$?
for c in 337 339; do for m in positive no_action; do run $c wlasl_deaf_humanoid_v1_clip$c.json $m ${c}deaf_control_${m}_01; done; done
gate wlasl_deaf_humanoid_v1_clip337.json 337deaf_control 01 positive no_action; D7=$?
gate wlasl_deaf_humanoid_v1_clip339.json 339deaf_control 01 positive no_action; D9=$?
for m in $WHO; do run 328 wlasl_who_humanoid_v1.json $m 328who_control_${m}_01; done
gate wlasl_who_humanoid_v1.json 328who_control 01 $WHO; W=$?
for m in positive no_action; do run 329 wlasl_who_humanoid_v1_clip329.json $m 329who_control_${m}_01; done
gate wlasl_who_humanoid_v1_clip329.json 329who_control 01 positive no_action; W9=$?
echo "controls done"; date
[ $C -eq 0 ] && astra 335 wlasl_candy1_humanoid_v1_clip335.json 335candy1_astra_described_01 || echo "335: no model request"
[ $D7 -eq 0 ] && astra 337 wlasl_deaf_humanoid_v1_clip337.json 337deaf_astra_described_01 || echo "337: no model request"
[ $D9 -eq 0 ] && astra 339 wlasl_deaf_humanoid_v1_clip339.json 339deaf_astra_described_01 || echo "339: no model request"
[ $W -eq 0 ] && astra 328 wlasl_who_humanoid_v1.json 328who_astra_described_01 || echo "328: no model request"
[ $W -eq 0 ] && [ $W9 -eq 0 ] && astra 329 wlasl_who_humanoid_v1_clip329.json 329who_astra_described_01 || echo "329: no model request"
date
