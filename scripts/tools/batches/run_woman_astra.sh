#!/bin/bash
# WOMAN Astra Medium episodes after the 17:35 usage-limit stop: 382 (rerun, _02), 383, 384, 385.
# Gates on the _01 physical controls of each contract and its base. Refuses to start if the scripts
# differ from the ones frozen in those controls' jobs, or if the sign tests fail; stops at the first
# Codex usage-limit error.
set -u
cd /home/lucy/PersonaRobotBench/runs/v2d-wlasl || exit 3
export PRB_RUNTIME_ROOT=$PWD PRB_ISAAC_PYTHON=/home/lucy/PersonaRobotBench/.venv-isaacsim/bin/python PRB_ISAAC_WRAPPER=none \
       PRB_RUNTIME_DEPS=none PRB_ISAAC_LOCK=/home/lucy/PersonaRobotBench/runs/v2d-shared/isaac.lock PRB_GPU_INDEX=0
PY=$PRB_ISAAC_PYTHON
date
for job in outputs/wlasl_team/382woman5_control_positive_01/job outputs/wlasl_team/384womana_control_positive_01/job; do
  for f in "$job"/scripts/*.py; do
    cmp -s "$f" "scripts/$(basename "$f")" || { echo "refusing: scripts/$(basename "$f") differs from the controls' frozen copy in $job"; exit 6; }
  done
done
echo "scripts identical to the controls' frozen copies"
PYTHONPATH=/home/lucy/PersonaRobotBench/runs/v2d-testdeps "$PY" -m pytest -q -p no:cacheprovider \
  tests/test_sign_humanoid.py tests/test_components_sign_metrics.py tests/test_components_sign_scene.py
T=$?; echo "pytest exit $T"; [ $T -eq 0 ] || { echo "tests failed: no run started"; exit 5; }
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
    except Exception:
        good = False
    ok &= good
print('GATE', prefix, 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
PY
}
astra() { # clip contract tag
  "$PY" scripts/components_sign_humanoid_run.py --number $1 --contract configs/tasks/$2 --mode astra --out outputs/wlasl_team/$3 \
    > outputs/wlasl_team/$3.runner.log 2>&1; echo "$3 runner exit $?"
  if grep -rqs "hit your usage limit" outputs/wlasl_team/$3/inference; then echo "USAGE LIMIT in $3: batch stopped"; date; exit 4; fi; }
MODES="positive no_action static_near_sites first_site_only second_site_only reversed_order swapped_first_handshape wrong_handshape_closed wrong_contact_point wrong_location"
gate wlasl_woman5_humanoid_v1.json 382woman5_control $MODES; W5=$?
gate wlasl_womana_humanoid_v1.json 384womana_control $MODES; WA=$?
gate wlasl_woman5_humanoid_v1_clip383.json 383woman5_control positive no_action; W5D=$?
gate wlasl_womana_humanoid_v1_clip385.json 385womana_control positive no_action; WAD=$?
[ $W5 -eq 0 ] && astra 382 wlasl_woman5_humanoid_v1.json 382woman5_astra_described_02 || echo "382: no model request"
[ $W5 -eq 0 ] && [ $W5D -eq 0 ] && astra 383 wlasl_woman5_humanoid_v1_clip383.json 383woman5_astra_described_01 || echo "383: no model request"
[ $WA -eq 0 ] && astra 384 wlasl_womana_humanoid_v1.json 384womana_astra_described_01 || echo "384: no model request"
[ $WA -eq 0 ] && [ $WAD -eq 0 ] && astra 385 wlasl_womana_humanoid_v1_clip385.json 385womana_astra_described_01 || echo "385: no model request"
date
