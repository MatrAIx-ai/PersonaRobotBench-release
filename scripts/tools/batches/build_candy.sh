#!/bin/bash
# CANDY contracts (334 candy_1; 331, 332, 333 candy_2) and their calibration records. CPU only.
# Run after the contact_motion family is in scripts/. Refuses to overwrite any contract or record.
set -u
cd /home/lucy/PersonaRobotBench/runs/v2d-wlasl || exit 3
PY=/home/lucy/PersonaRobotBench/.venv-isaacsim/bin/python
"$PY" -I scripts/tools/make_candy_contracts.py; echo "base contracts exit $?"
derive() { # clip calibration-clip sentence
  "$PY" scripts/build_wlasl_yes_clip_contract.py --base configs/tasks/wlasl_candy2_humanoid_v1.json --clip $1 --calibration-clip $2 \
    --calibration-sentence "$3" --out configs/tasks/wlasl_candy2_humanoid_v1_clip$1.json \
    --report reports/wlasl_sign_smoke/candy2_v1_clip$1_calibration.json --note 'Criteria are those of the base CANDY H-hand contract.'
  echo "clip$1 contract exit $?"; }
[ -e configs/tasks/wlasl_candy2_humanoid_v1_clip332.json ] && { echo "clip332 contract exists: stop"; exit 6; }
[ -e configs/tasks/wlasl_candy2_humanoid_v1_clip333.json ] && { echo "clip333 contract exists: stop"; exit 6; }
derive 332 333 'the two fingertips touch the chin from below and in front and bend so they brush down off it while the hand drops away, twice'
derive 333 331 'the two fingertips rest on the chin below the lower lip while the fingers bend at the knuckles and straighten again, twice'
for pair in candy1_humanoid_v1:candy1_v1_clip334 candy2_humanoid_v1:candy2_v1_clip331 candy2_humanoid_v1_clip332:candy2_v1_clip332 \
            candy2_humanoid_v1_clip333:candy2_v1_clip333; do
  contract=${pair%%:*}; record=${pair##*:}
  "$PY" scripts/calibrate_wlasl_contact_motion.py --contract configs/tasks/wlasl_$contract.json \
    --scene-dir outputs/wlasl_team/calib_scenes/$record --out reports/wlasl_sign_smoke/${record}_calibration.json
  echo "$record calibration exit $?"
done
