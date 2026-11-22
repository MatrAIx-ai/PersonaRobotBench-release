#!/bin/bash
# Mirrored two-handed signs (MANY 369; WHAT variation 1: 380 base, 381 by clip) and the approved BED 388 rerun on the current
# scripts (388 _02 hit the Codex usage limit). Attempt _01 of every two-hand control failed at scene build (the job looked
# for the left hand beside its own copy of the scripts; fixed, with a test) and the handshape skill reported a quick opening
# as failed before the fingers had settled (now settles 0.3 s). Controls rerun as _02; the 388 _03 controls already matched.
# Physical controls first; Astra Medium only after the stated quota reset (14:08) and only for clips whose own and base
# contracts' controls match the contract.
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
OPEN="positive no_action static_fists static_open closing slow_opening open_together wrong_location right_hand_only"
SHAKE="positive no_action static_palms_up one_way small_shake palms_down wrong_handshape_s wrong_location forward_back_shake right_hand_only"
for m in $OPEN; do run 369 wlasl_many_humanoid_v1.json $m 369many_control_${m}_02; done
gate wlasl_many_humanoid_v1.json 369many_control 02 $OPEN; M=$?
for m in $SHAKE; do run 380 wlasl_what_humanoid_v1.json $m 380what_control_${m}_02; done
gate wlasl_what_humanoid_v1.json 380what_control 02 $SHAKE; W=$?
for m in positive no_action; do run 381 wlasl_what_humanoid_v1_clip381.json $m 381what_control_${m}_02; done
gate wlasl_what_humanoid_v1_clip381.json 381what_control 02 positive no_action; W1=$?
gate wlasl_bed_humanoid_v1_clip388.json 388bed_control 03 positive no_action; B=$?  # ran in the first batch on the same contract
echo "controls done; waiting for the stated Codex reset (14:08)"; date
while [ "$(date +%s)" -lt "$(date -d '14:10' +%s)" ]; do sleep 30; done
date
[ $B -eq 0 ] && astra 388 wlasl_bed_humanoid_v1_clip388.json 388bed_astra_described_03 || echo "388: no model request"
[ $M -eq 0 ] && astra 369 wlasl_many_humanoid_v1.json 369many_astra_described_01 || echo "369: no model request"
[ $W -eq 0 ] && astra 380 wlasl_what_humanoid_v1.json 380what_astra_described_01 || echo "380: no model request"
[ $W -eq 0 ] && [ $W1 -eq 0 ] && astra 381 wlasl_what_humanoid_v1_clip381.json 381what_astra_described_01 || echo "381: no model request"
date
