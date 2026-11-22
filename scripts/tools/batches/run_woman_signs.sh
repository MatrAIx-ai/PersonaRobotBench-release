#!/bin/bash
# WOMAN (two forms): full physical controls on the base contracts (382 woman5, 384 womana), wiring controls on the
# derived ones (383, 385), then Astra Medium per clip only if its own and its base contract's controls match.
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
    d = Path('outputs/wlasl_team', f'{prefix}_{mode}_01')
    try:
        v = json.loads((d / 'episode/verification.json').read_text()); e = json.loads((d / 'execution.json').read_text())
        good = (v['task_outcome'] == want[mode] and e['launcher_exit'] == 0 and all(x['intact'] for x in e['input_integrity'].values())
                and (mode != 'positive' or v['physics_validation'] == 'PASS_SCOPED'))
        got = v['task_outcome']
    except Exception as exc:
        good, got = False, f'unreadable {exc}'
    ok &= good; print(f'gate {prefix} {mode}: want {want[mode]} got {got} {"OK" if good else "BAD"}')
print('GATE', prefix, 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
PY
}
astra() { # clip contract tag
  run $1 $2 astra $3
  if grep -rqs "hit your usage limit" outputs/wlasl_team/$3/inference; then echo "USAGE LIMIT in $3: batch stopped"; date; exit 4; fi; }
MODES="positive no_action static_near_sites first_site_only second_site_only reversed_order swapped_first_handshape wrong_handshape_closed wrong_contact_point wrong_location"
for m in $MODES; do run 382 wlasl_woman5_humanoid_v1.json $m 382woman5_control_${m}_01; done
gate wlasl_woman5_humanoid_v1.json 382woman5_control $MODES; W5=$?
for m in $MODES; do run 384 wlasl_womana_humanoid_v1.json $m 384womana_control_${m}_01; done
gate wlasl_womana_humanoid_v1.json 384womana_control $MODES; WA=$?
for m in positive no_action; do run 383 wlasl_woman5_humanoid_v1_clip383.json $m 383woman5_control_${m}_01; done
gate wlasl_woman5_humanoid_v1_clip383.json 383woman5_control positive no_action; W5D=$?
for m in positive no_action; do run 385 wlasl_womana_humanoid_v1_clip385.json $m 385womana_control_${m}_01; done
gate wlasl_womana_humanoid_v1_clip385.json 385womana_control positive no_action; WAD=$?
[ $W5 -eq 0 ] && astra 382 wlasl_woman5_humanoid_v1.json 382woman5_astra_described_01 || echo "382: no model request"
[ $W5 -eq 0 ] && [ $W5D -eq 0 ] && astra 383 wlasl_woman5_humanoid_v1_clip383.json 383woman5_astra_described_01 || echo "383: no model request"
[ $WA -eq 0 ] && astra 384 wlasl_womana_humanoid_v1.json 384womana_astra_described_01 || echo "384: no model request"
[ $WA -eq 0 ] && [ $WAD -eq 0 ] && astra 385 wlasl_womana_humanoid_v1_clip385.json 385womana_astra_described_01 || echo "385: no model request"
date
