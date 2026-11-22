#!/bin/bash
# B04 phase 4 (two-handed signs with hand contact): HELP variation 0 contract version 2 (the right A fist lands upright on the
# upturned left palm; version 1's physical positive control landed from 3.8 cm against the 4 cm bound and no model ran on it;
# 343 base on 344, 344 on 343) and YEAR variation 0 (the right S fist loops down past the left fist and lands upright on its
# top; 356 base and 357 by clip, both calibrated on 355). Physical controls on the current scripts: each base contract's full
# set, each by-clip contract's positive and no_action. Astra Medium (description-assisted) per clip only if its own and its base
# contract's controls match. Refuses to start unless the sign tests pass; stops at the first Codex usage-limit error.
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
REST="positive no_action hover_without_contact brief_touch wrong_handshape_right_s wrong_handshape_left_5 wrong_contact_region right_hand_only"
ORBIT="positive no_action land_without_loop loop_without_landing brief_landing wrong_handshape_right_b wrong_handshape_left_b wrong_contact_region right_hand_only"
# HELP variation 0, contract version 2 (upright fist; controls start 20 cm above the base): 343 base (on 344), 344 (on 343)
for m in $REST; do run 343 wlasl_help_humanoid_v2.json $m 343helpv2_control_${m}_$ATTEMPT; done
gate wlasl_help_humanoid_v2.json 343helpv2_control $ATTEMPT $REST; H1=$?
for m in positive no_action; do run 344 wlasl_help_humanoid_v2_clip344.json $m 344helpv2_control_${m}_$ATTEMPT; done
gate wlasl_help_humanoid_v2_clip344.json 344helpv2_control $ATTEMPT positive no_action; H2=$?
# YEAR variation 0: base contract 356 (calibrated on 355), by-clip contract 357 (on 355)
for m in $ORBIT; do run 356 wlasl_year_humanoid_v1.json $m 356year_control_${m}_$ATTEMPT; done
gate wlasl_year_humanoid_v1.json 356year_control $ATTEMPT $ORBIT; Y1=$?
for m in positive no_action; do run 357 wlasl_year_humanoid_v1_clip357.json $m 357year_control_${m}_$ATTEMPT; done
gate wlasl_year_humanoid_v1_clip357.json 357year_control $ATTEMPT positive no_action; Y2=$?
echo "controls done"; date
if [ "${CONTROLS_ONLY:-0}" = 1 ]; then echo "CONTROLS_ONLY: no model request"; date; exit 0; fi
[ $H1 -eq 0 ] && astra 343 wlasl_help_humanoid_v2.json 343helpv2_astra_described_$ATTEMPT || echo "343: no model request"
[ $H1 -eq 0 ] && [ $H2 -eq 0 ] && astra 344 wlasl_help_humanoid_v2_clip344.json 344helpv2_astra_described_$ATTEMPT || echo "344: no model request"
[ $Y1 -eq 0 ] && astra 356 wlasl_year_humanoid_v1.json 356year_astra_described_$ATTEMPT || echo "356: no model request"
[ $Y1 -eq 0 ] && [ $Y2 -eq 0 ] && astra 357 wlasl_year_humanoid_v1_clip357.json 357year_astra_described_$ATTEMPT || echo "357: no model request"
date
