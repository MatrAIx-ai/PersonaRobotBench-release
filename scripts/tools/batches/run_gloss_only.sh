#!/bin/bash
# Gloss-only ablation: the 22 B14 WLASL clips with a PASS under the description-assisted instruction, rerun with the
# instruction reduced to the gloss ("Sign 'X' in American Sign Language with the right hand.", no description).
# Same contracts, scorers and budget. Before any model request, positive and no_action controls of every contract rerun
# on the current scripts and must match (the one-handed contracts' controls last ran physically on earlier scripts).
# Resumable: a clip whose Astra folder exists is skipped; tags listed in RERUN (space-separated) run as _02 because their _01
# was interrupted by a usage limit (listed in outputs/wlasl_team/INVALID_USAGE_LIMIT.json). Refuses to start unless the
# sign tests pass; stops at a usage limit.
set -u
cd /home/lucy/PersonaRobotBench/runs/v2d-wlasl || exit 3
export PRB_RUNTIME_ROOT=$PWD PRB_ISAAC_PYTHON=/home/lucy/PersonaRobotBench/.venv-isaacsim/bin/python PRB_ISAAC_WRAPPER=none \
       PRB_RUNTIME_DEPS=none PRB_ISAAC_LOCK=/home/lucy/PersonaRobotBench/runs/v2d-shared/isaac.lock PRB_GPU_INDEX=0
PY=$PRB_ISAAC_PYTHON
ATTEMPT=${1:-04}   # control attempt suffix for this batch
RERUN=${RERUN:-}   # e.g. RERUN="338deaf": its gloss-only episode is written as _02
gtag() { case " $RERUN " in *" $1 "*) echo ${1}_astra_gloss_02;; *) echo ${1}_astra_gloss_01;; esac; }
date
PYTHONPATH=/home/lucy/PersonaRobotBench/runs/v2d-testdeps "$PY" -m pytest -q -p no:cacheprovider \
  tests/test_sign_humanoid.py tests/test_components_sign_metrics.py tests/test_components_sign_scene.py
T=$?; echo "pytest exit $T"; [ $T -eq 0 ] || { echo "tests failed: no run started"; exit 5; }
run() { # clip contract mode tag [instruction mode]
  "$PY" scripts/components_sign_humanoid_run.py --number $1 --contract configs/tasks/$2 --mode $3 --out outputs/wlasl_team/$4 \
    --instruction-mode ${5:-described} > outputs/wlasl_team/$4.runner.log 2>&1; echo "$4 runner exit $?"; }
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
# clip:contract:tag for the 22 clips with a PASS under the described instruction (claim table, 2026-10-20)
CLIPS="358:wlasl_yes_humanoid_v2.json:358v2 359:wlasl_yes_humanoid_v2_clip359.json:359v2 370:wlasl_mother_humanoid_v1.json:370mother
341:wlasl_fine_humanoid_v1.json:341fine 342:wlasl_fine_humanoid_v1_clip342.json:342fine
382:wlasl_woman5_humanoid_v1.json:382woman5 383:wlasl_woman5_humanoid_v1_clip383.json:383woman5
384:wlasl_womana_humanoid_v1.json:384womana 385:wlasl_womana_humanoid_v1_clip385.json:385womana
360:wlasl_black_humanoid_v1.json:360black 361:wlasl_black_humanoid_v1_clip361.json:361black
340:wlasl_deaf_humanoid_v1.json:340deaf 336:wlasl_deaf_humanoid_v1_clip336.json:336deaf 338:wlasl_deaf_humanoid_v1_clip338.json:338deaf
334:wlasl_candy1_humanoid_v1.json:334candy1 387:wlasl_bed_humanoid_v1.json:387bed 388:wlasl_bed_humanoid_v1_clip388.json:388bed
390:wlasl_bowling_humanoid_v1.json:390bowling 391:wlasl_bowling_humanoid_v1_clip391.json:391bowling 392:wlasl_bowling_humanoid_v1_clip392.json:392bowling
362:wlasl_finish_humanoid_v1.json:362finish 363:wlasl_finish_humanoid_v1_clip363.json:363finish"
declare -A OK
for entry in $CLIPS; do IFS=: read -r clip contract tag <<< "$entry"
  if [ -d outputs/wlasl_team/$(gtag $tag) ]; then echo "$tag: gloss-only episode exists, skipped"; continue; fi
  for m in positive no_action; do [ -d outputs/wlasl_team/${tag}_control_${m}_$ATTEMPT ] || run $clip $contract $m ${tag}_control_${m}_$ATTEMPT; done
  gate $contract ${tag}_control $ATTEMPT positive no_action; OK[$tag]=$?
done
echo "controls done"; date
for entry in $CLIPS; do IFS=: read -r clip contract tag <<< "$entry"
  [ -d outputs/wlasl_team/$(gtag $tag) ] && continue
  if [ "${OK[$tag]:-1}" -ne 0 ]; then echo "$tag: controls did not match, no model request"; continue; fi
  run $clip $contract astra $(gtag $tag) gloss
  if grep -rqs "hit your usage limit" outputs/wlasl_team/$(gtag $tag)/inference; then echo "USAGE LIMIT in $tag: batch stopped (rerun this script to resume)"; date; exit 4; fi
done
date
