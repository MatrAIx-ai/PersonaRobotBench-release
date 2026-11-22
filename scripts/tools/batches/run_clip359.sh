#!/bin/bash
# Clip 359 (YES, signer 4): wiring controls on its derived contract, then Astra Medium only if both match the contract.
set -u
cd /home/lucy/PersonaRobotBench/runs/v2d-wlasl || exit 3
export PRB_RUNTIME_ROOT=$PWD PRB_ISAAC_PYTHON=/home/lucy/PersonaRobotBench/.venv-isaacsim/bin/python PRB_ISAAC_WRAPPER=none \
       PRB_RUNTIME_DEPS=none PRB_ISAAC_LOCK=/home/lucy/PersonaRobotBench/runs/v2d-shared/isaac.lock PRB_GPU_INDEX=0
date
for m in positive no_action; do
  "$PRB_ISAAC_PYTHON" scripts/components_sign_humanoid_run.py --number 359 --mode $m --out outputs/wlasl_team/359v2_control_${m}_01 \
    > outputs/wlasl_team/359v2_control_${m}_01.runner.log 2>&1
  echo "359 $m runner exit $?"
done
"$PRB_ISAAC_PYTHON" -I - <<'PY'
import json, sys
from pathlib import Path
want = json.loads(Path('configs/tasks/wlasl_yes_humanoid_v2_clip359.json').read_text())['controls_required']
ok = True
for mode in ('positive', 'no_action'):
    d = Path(f'outputs/wlasl_team/359v2_control_{mode}_01')
    v = json.loads((d / 'episode/verification.json').read_text()); e = json.loads((d / 'execution.json').read_text())
    good = (v['task_outcome'] == want[mode] and e['launcher_exit'] == 0 and v['physics_validation'] == 'PASS_SCOPED'
            and all(x['intact'] for x in e['input_integrity'].values()) and v['source_condition']['sample_id'] == '64283')
    ok &= good; print(f"gate {mode}: want {want[mode]} got {v['task_outcome']} {'OK' if good else 'BAD'}")
print('GATE', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
PY
if [ $? -eq 0 ]; then
  "$PRB_ISAAC_PYTHON" scripts/components_sign_humanoid_run.py --number 359 --mode astra --instruction-mode described \
    --out outputs/wlasl_team/359v2_astra_described_01 > outputs/wlasl_team/359v2_astra_described_01.runner.log 2>&1
  echo "359 astra runner exit $?"
else
  echo "gate failed: no model request made"
fi
date
