#!/bin/bash
# CANDY: candy_1 (334, index twist on the cheek) and candy_2 (331 base; 332, 333 by clip; H fingers brushing the chin).
# Physical controls on the current scripts, then Astra Medium per clip only if its own and its base contract's controls
# match the contract. Refuses to start unless the sign tests pass; stops at the first Codex usage-limit error.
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
TWIST="positive no_action static_touch single_twist twist_without_contact wrong_handshape_5 wrong_handshape_closed wrong_location wrong_contact_point"
FLEX="positive no_action static_touch single_brush flex_without_contact flex_after_release wrong_handshape_1 wrong_handshape_v wrong_location"
for m in $TWIST; do run 334 wlasl_candy1_humanoid_v1.json $m 334candy1_control_${m}_01; done
gate wlasl_candy1_humanoid_v1.json 334candy1_control 01 $TWIST; C1=$?
for m in $FLEX; do run 331 wlasl_candy2_humanoid_v1.json $m 331candy2_control_${m}_01; done
gate wlasl_candy2_humanoid_v1.json 331candy2_control 01 $FLEX; C2=$?
for c in 332 333; do
  for m in positive no_action; do run $c wlasl_candy2_humanoid_v1_clip$c.json $m ${c}candy2_control_${m}_01; done
done
gate wlasl_candy2_humanoid_v1_clip332.json 332candy2_control 01 positive no_action; C32=$?
gate wlasl_candy2_humanoid_v1_clip333.json 333candy2_control 01 positive no_action; C33=$?
[ $C1 -eq 0 ] && astra 334 wlasl_candy1_humanoid_v1.json 334candy1_astra_described_01 || echo "334: no model request"
[ $C2 -eq 0 ] && astra 331 wlasl_candy2_humanoid_v1.json 331candy2_astra_described_01 || echo "331: no model request"
[ $C2 -eq 0 ] && [ $C32 -eq 0 ] && astra 332 wlasl_candy2_humanoid_v1_clip332.json 332candy2_astra_described_01 || echo "332: no model request"
[ $C2 -eq 0 ] && [ $C33 -eq 0 ] && astra 333 wlasl_candy2_humanoid_v1_clip333.json 333candy2_astra_described_01 || echo "333: no model request"
date
