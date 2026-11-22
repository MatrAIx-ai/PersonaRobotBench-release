"""Exact commands for one attempt, run from the repository root after `setup`.

Score and replay commands work on saved evidence: none calls the model and none writes row.json, so a
repeat cannot change a reviewed result. `execute` calls the model and needs a new attempt name, because
an attempt is never overwritten.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = '$PRB_ISAAC_PYTHON'
SETUP = 'source outputs/v2d_tasks/runtime.env && export PYTHONPATH=$PRB_RUNTIME_DEPS:scripts:.'
WALK_ASSETS = '$PRB_RUNTIME_ROOT/outputs/v2d_tasks/_g1_walk_dev/assets'


def signing(n, folder, spec):
    run = f'{folder}/run'
    legacy = 'implementation_dependencies' not in json.loads((ROOT / spec['contract']).read_text())
    evaluate = 'scripts/v2d_r2_evaluate_legacy.py' if legacy else 'scripts/full_plan_evaluate_frozen.py'
    tag = f'r2_{n}_{Path(folder).name}'
    return dict(setup=SETUP, reset=f"Included in execute: the driver resets the scene and settles the rest pose before the first model call. Checked by the no-action control {spec['no_action_control']}",
                execute=f'{PY} scripts/v2d_r2_signing_queue.py --ids {n} --attempt <new attempt name>',
                score=[f"{PY} {evaluate} --run {run} --checker-name {Path(spec['checker']).name}", f'{PY} scripts/signing_hand_body_guard_v1.py --run {run}/job/evidence --out {run}/actual_collider_guard', f'{PY} scripts/v2d_persona_contract.py --attempt {folder}'],
                replay=[f"{PY} scripts/full_plan_render.py --runs ../../../{run}/job/evidence --tag {tag} --renderer $PWD/scripts/components_signing_go_render.py --view {spec['view']}"])


def walking(n, folder):
    job = f'{folder}/run/job'
    return dict(setup=SETUP, reset='Included in execute: the free-base G1 settles 2 s under the policy at zero command, with no root or joint writes afterwards. Checked by the idle_stand and no_action controls in outputs/v2d_tasks/_g1_walk_dev/controls',
                execute=f'{PY} scripts/v2d_r2_walking_run.py --ids {n} --attempt <new attempt name>', score=[f'(cd {job} && {PY} scripts/v2d_g1_walk_score.py --run evidence)'],
                replay=[f"(cd {job} && flock $PRB_ISAAC_LOCK {PY} scripts/v2d_g1_walk_render.py --run evidence --out $PWD/../replay --assets {WALK_ASSETS} --label 'CLIP {n}')"])


def contact(n, folder):
    finalize = f'{PY} scripts/b09_contact_finalize.py --run {folder}/run --progress-root {folder}/progress'
    return dict(setup=SETUP, reset='Included in execute: scripts/v2d_autonomous_contact.py resets the scene and checks the initial state, recorded as initial_state_ready in run/physics/verification.json',
                execute=f'{PY} scripts/v2d_r2_contact_run.py --clip {n} --attempt <new attempt name>', score=[finalize, f'{PY} scripts/v2d_persona_contract.py --attempt {folder}'],
                replay=[f'{finalize}  # renders only when run/replay is absent'])


def for_row(row, classes, folder=None):
    folder = folder or row['evidence_path']
    n = row['clip_id']
    if row['dataset'] == 'gait3d':
        return walking(n, folder)
    if row['dataset'].startswith('ntu'):
        return contact(n, folder)
    return signing(n, folder, classes[row['class_key']])
