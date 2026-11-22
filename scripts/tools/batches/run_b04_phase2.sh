#!/bin/bash
# B04 phase 2 (one-handed forms): BEFORE variation 0 (10 hand held at the right shoulder; 321 base calibrated on 322, 322 on
# 321) and THIN variation 1 (chin touch, then a downward stroke; 347 base on 349, 348 and 350 on 349, 349 on 347; 351 is
# another form without a second example and is not run). Physical controls on the current scripts: each base contract's full
# set, each by-clip contract's positive and no_action. Astra Medium (description-assisted) per clip only if its own and its
# base contract's controls match. Refuses to start unless the sign tests pass; stops at the first Codex usage-limit error.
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
HOLD="positive no_action brief_visit wrong_handshape_b wrong_handshape_thumb_in wrong_location wrong_orientation"
STROKE="positive no_action touch_only stroke_without_contact upward_stroke short_stroke sideways_stroke wrong_start"
# BEFORE variation 0: base contract 321 (calibrated on 322), by-clip contract 322 (on 321)
for m in $HOLD; do run 321 wlasl_before_humanoid_v1.json $m 321before_control_${m}_$ATTEMPT; done
gate wlasl_before_humanoid_v1.json 321before_control $ATTEMPT $HOLD; B1=$?
for m in positive no_action; do run 322 wlasl_before_humanoid_v1_clip322.json $m 322before_control_${m}_$ATTEMPT; done
gate wlasl_before_humanoid_v1_clip322.json 322before_control $ATTEMPT positive no_action; B2=$?
# THIN variation 1 (347-350 form): base contract 347 (on 349), by-clip contracts 348 (on 349), 349 (on 347), 350 (on 349)
for m in $STROKE; do run 347 wlasl_thin_humanoid_v1.json $m 347thin_control_${m}_$ATTEMPT; done
gate wlasl_thin_humanoid_v1.json 347thin_control $ATTEMPT $STROKE; T1=$?
declare -A TG
for q in 348 349 350; do
  for m in positive no_action; do run $q wlasl_thin_humanoid_v1_clip$q.json $m ${q}thin_control_${m}_$ATTEMPT; done
  gate wlasl_thin_humanoid_v1_clip$q.json ${q}thin_control $ATTEMPT positive no_action; TG[$q]=$?
done
echo "controls done"; date
if [ "${CONTROLS_ONLY:-0}" = 1 ]; then echo "CONTROLS_ONLY: no model request"; date; exit 0; fi
[ $B1 -eq 0 ] && astra 321 wlasl_before_humanoid_v1.json 321before_astra_described_$ATTEMPT || echo "321: no model request"
[ $B1 -eq 0 ] && [ $B2 -eq 0 ] && astra 322 wlasl_before_humanoid_v1_clip322.json 322before_astra_described_$ATTEMPT || echo "322: no model request"
[ $T1 -eq 0 ] && astra 347 wlasl_thin_humanoid_v1.json 347thin_astra_described_$ATTEMPT || echo "347: no model request"
for q in 348 349 350; do
  [ $T1 -eq 0 ] && [ ${TG[$q]} -eq 0 ] && astra $q wlasl_thin_humanoid_v1_clip$q.json ${q}thin_astra_described_$ATTEMPT || echo "$q: no model request"
done
date
