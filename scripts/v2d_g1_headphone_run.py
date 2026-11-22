"""One Astra Medium put-on-headphone episode with the source profile in the real model request.

Requires this clip's scripted controls. Wraps the validated contact runner and finalizer. Handoff and
persona criteria freeze before the job. The authored A/B persona is only the fixture's condition; the
dataset-user persona is scored separately, against other users' recordings of the same action.
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import v2d_persona_contract as persona
from v2d_persona_validity import wrist

OUT = ROOT/'outputs/v2d_tasks'
DEV = OUT/'_headphone_dev'
FEATURES, VALIDITY = OUT/'_persona/source_features.json', OUT/'_persona/validity.json'
OWNER = os.environ.get('V2D_OWNER', 'rain305f')
MIN_SCENE_RATIO, MAX_SCENE_RATIO = .5, 2.
EMBODIMENT = 'Unitree G1 with lower body locked, three-finger hands and a rigid headphone on a table; the headphone moves only through robot contact (declared in the scene README and scene.json)'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, private=False):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False))
    if private:
        Path(path).chmod(0o600)


def call(args, log):
    with Path(log).open('x') as f:
        code = subprocess.run([str(x) for x in args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        raise RuntimeError(f'{args[1]} exit {code}; see {log}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip', type=int, choices=[601, 602, 611, 612, 613, 614], required=True)
    p.add_argument('--attempt', default='attempt01')
    p.add_argument('--authored-persona', choices=['A', 'B'], default='A')
    p.add_argument('--finish-only', action='store_true', help='Score and report a saved episode; no model call')
    a = p.parse_args()
    py = sys.executable
    folder = OUT/f'clip_{a.clip}'/a.attempt; folder.mkdir(parents=True, exist_ok=a.finish_only)
    scene = ROOT/f'motion_player/interaction/{a.clip}_headphone_fit'
    controls_file = DEV/f'controls_{a.clip}.json'
    assert read(controls_file)['status'] == 'PASS_CONTROLS'
    run = folder/'run'
    if a.finish_only:
        handoff, private = read(folder/f'handoff/clip_{a.clip}/policy_input.json'), read(folder/'persona/criteria.private.json')
        finish(a, folder, run, scene, handoff, private)
        return
    neutral = DEV/f'controls_{a.clip}/outputs/contact_transfer/positive'
    call([py, ROOT/'.runtime/v2d-profile/scripts/build_v2d_handoff.py', '--pilot-root', ROOT, '--staging-root', ROOT, '--clip-ids', a.clip, '--output-dir', folder/'handoff'], folder/'handoff.log')
    handoff = read(folder/f'handoff/clip_{a.clip}/policy_input.json')
    (folder/'persona').mkdir()
    user, action = handoff['binding']['user_id'], handoff['semantic_action']
    rows = [r for r in read(FEATURES)['rows'] if r['dataset'] == 'ntu120' and r['action'] == action and r['user_id'] != user]
    baseline = {f: float(np.median([wrist(r, 'active')[f] for r in rows])) for f in persona.FEATURES}
    tracks = persona.episode_features(neutral, 0.0, tracks=persona.contact_tracks(neutral, scene))
    side = 'right' if tracks['right']['frontal_path'] >= tracks['left']['frontal_path'] else 'left'
    summary, private = persona.build_contact(handoff, FEATURES, VALIDITY, neutral, scene, side, baseline=baseline)
    private['baseline'] = dict(kind='median of other users on this action, active wrist, released recordings', values=baseline, acting_side=side)
    # The scene starts with the headphone already raised, so some motion people perform cannot occur at all.
    # A feature applies only if the correct scripted execution reaches a comparable amplitude to people.
    kept = []
    for rule in private['constraints']:
        ratio = tracks[side][rule['feature']]/rule['neutral_value']
        if MIN_SCENE_RATIO <= ratio <= MAX_SCENE_RATIO:
            kept.append(rule)
        else:
            private['skipped'].append(dict(feature=rule['feature'], reason=f"the correct scripted execution reaches {ratio:.2f} of people's amplitude because the scene starts with the headphone in hand at head height; {MIN_SCENE_RATIO}-{MAX_SCENE_RATIO} required"))
    private['constraints'] = kept
    if not kept:
        private.update(status='NOT_EVALUATED', reason='No admissible criterion for this user in this scene.')
    write(folder/'persona/criteria.private.json', private, private=True)
    public = dict(handoff)
    if summary:
        public['personalized_instruction'] += '\nMeasured from this user\'s other recordings, relative to other performers on the same actions: '+json.dumps(summary)+'. The stated task terms come first; apply these proportions only where the task allows.'
    write(folder/'persona/public_context.json', public)
    (folder/'progress').mkdir(); write(folder/'progress/progress.json', dict(attempts=[]))
    call([py, 'scripts/b09_contact_run.py', '--clip', a.clip, '--persona', a.authored_persona, '--stress', 'none', '--out', run, '--progress-root', folder/'progress', '--controls', controls_file, '--profile-handoff', folder/'persona/public_context.json'], folder/'runner.log')
    finish(a, folder, run, scene, handoff, private)


def finish(a, folder, run, scene, handoff, private):
    """Score, render and report a saved episode; no model call."""
    user, action = handoff['binding']['user_id'], handoff['semantic_action']
    log = folder/'finalize.log'
    if log.exists():
        log.rename(folder/f'finalize_failed_{int(datetime.now().timestamp())}.log')
    call([sys.executable, 'scripts/b09_contact_finalize.py', '--run', run, '--progress-root', folder/'progress', '--task-group', 'headphone_put_on'], log)
    outcomes = read(run/'final_evidence_audit.json')['outcomes']
    task_ok = outcomes['original_checker'] == 'PASS' and outcomes['object_state'] == 'PASS'
    score = persona.score_contact(private, run/'physics', scene, task_ok)
    write(folder/'persona/score.json', score)
    rel = lambda x: str(Path(x).relative_to(ROOT))
    write(folder/'task_interface.json', dict(clip_id=a.clip, dataset='ntu120', source_user_id=user, sample_id=handoff['binding']['query_id'], semantic_action=action, runtime_task_id=f'v2d_clip{a.clip}_autonomous', embodiment=EMBODIMENT,
                                             authored_persona=a.authored_persona, reset='Scene reset with initial-state checks in the released driver', observation='Measured robot, object and contact state', action='Skills: grasp, adjust_grip, move, align_head, seat, release, withdraw, hold, observe, done', termination='Model done or decision, action and time budgets',
                                             model=dict(name='gpt-6-astra', effort='medium', seed='unseeded'), checkers=dict(task='success_check rules and object-state score', physical=outcomes['physical_quality'], persona='scripts/v2d_persona_contract.py'),
                                             commands=dict(setup='scripts/b11_restore_runtime.sh', controls=f'$PRB_ISAAC_PYTHON scripts/v2d_g1_headphone_controls.py --clip {a.clip}', execute=f'$PRB_ISAAC_PYTHON scripts/v2d_g1_headphone_run.py --clip {a.clip} --attempt {a.attempt}', replay='scripts/b09_contact_finalize.py'), artifacts=dict(run=rel(run), criteria=rel(folder/'persona/criteria.private.json')), missing_components=[] if private['constraints'] else [private['reason']]))
    write(folder/'row.json', dict(clip_id=a.clip, dataset='ntu120', owner=OWNER, task_package=f'{a.clip}_headphone_fit', interface_status='READY', environment_status='READY', class_key='ntu120:put_on_headphone', attempt=a.attempt, astra_status='EXECUTED', task_success='PASS_PENDING_REVIEW' if task_ok else 'FAILED_POLICY',
                                  source_persona_success=score['status'], physical_quality=outcomes['physical_quality'], criteria_path=rel(folder/'persona/criteria.private.json'), evidence_path=rel(folder), replay_path=rel(run/'replay'), remaining_issue='; '.join(s['reason'] for s in private.get('skipped', [])), review_pending=True, utc=datetime.now(timezone.utc).isoformat()))
    print(a.clip, outcomes, 'persona', score['status'], flush=True)


if __name__ == '__main__':
    main()
