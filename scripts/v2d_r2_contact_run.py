"""Round-2 NTU headphone episode: source profile in the real request, authored A/B kept separate.

Wraps the validated B09 contact runner and finalizer. The handoff and persona criteria are frozen before
the job is prepared. The authored persona is only the fixture condition; the dataset-user persona is
scored independently here. Never adopts a result: row.json stays review_pending.
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import v2d_persona_contract as persona

OUT = ROOT / 'outputs/v2d_tasks'
CONTROL = ROOT / 'outputs/claims/617_repair_20261019/control_positive03'
EMBODIMENT = 'Unitree G1 fixed base with Dex3 hands and a rigid headphone fixture; the left arm acts (declared in the scene README and contact scene.json)'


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
    p.add_argument('--clip', type=int, choices=[617, 618], required=True)
    p.add_argument('--attempt', default='attempt01')
    p.add_argument('--authored-persona', choices=['A', 'B'], default='A')
    a = p.parse_args()
    py = sys.executable
    folder = OUT / f'clip_{a.clip}' / a.attempt
    folder.mkdir(parents=True)
    scene = ROOT / f'motion_player/interaction/{a.clip}_headphone_takeoff'
    call([py, ROOT / '.runtime/v2d-profile/scripts/build_v2d_handoff.py', '--pilot-root', ROOT, '--staging-root', ROOT, '--clip-ids', a.clip, '--output-dir', folder / 'handoff'], folder / 'handoff.log')
    source = folder / f'handoff/clip_{a.clip}/policy_input.json'
    handoff = read(source)
    (folder / 'persona').mkdir()
    summary, private = persona.build_contact(handoff, OUT / '_persona/source_features.json', OUT / '_persona/validity_contact.json', CONTROL / 'outputs/contact_transfer/positive', ROOT / 'motion_player/interaction/617_headphone_takeoff', 'left')
    write(folder / 'persona/criteria.private.json', private, private=True)
    public = dict(handoff)
    if summary:
        public['personalized_instruction'] += '\nMeasured from this user\'s other recordings, relative to other performers on the same actions: ' + json.dumps(summary) + '. The stated task terms come first; apply these proportions only where the task allows.'
    write(folder / 'persona/public_context.json', public)
    (folder / 'progress').mkdir()
    write(folder / 'progress/progress.json', dict(attempts=[]))
    run = folder / 'run'
    call([py, 'scripts/b09_contact_run.py', '--clip', a.clip, '--persona', a.authored_persona, '--stress', 'none', '--out', run, '--progress-root', folder / 'progress', '--repair-control', CONTROL, '--profile-handoff', folder / 'persona/public_context.json'], folder / 'launcher.log')
    call([py, 'scripts/b09_contact_finalize.py', '--run', run, '--progress-root', folder / 'progress'], folder / 'finalize.log')
    outcomes = read(run / 'final_evidence_audit.json')['outcomes']
    task_ok = outcomes['original_checker'] == 'PASS' and outcomes['object_state'] == 'PASS'
    score = persona.score_contact(private, run / 'physics', scene, task_ok)
    write(folder / 'persona/score.json', score)
    rel = lambda x: str(Path(x).relative_to(ROOT))
    write(folder / 'task_interface.json', dict(clip_id=a.clip, dataset='ntu120', source_user_id=handoff['binding']['user_id'], sample_id=handoff['binding']['query_id'], semantic_action=handoff['semantic_action'], task_package=f'{a.clip}_headphone_takeoff',
                                               runtime_task_id=f'v2d_clip{a.clip}_autonomous', embodiment=EMBODIMENT, authored_persona=a.authored_persona, reset='Scene reset with initial-state checks in scripts/v2d_autonomous_contact.py', observation='Privileged measured state and skills from the contact runner', action='Schema-validated reusable contact skills',
                                               termination='Model done or decision, action and time budgets', model=dict(name='gpt-6-astra', effort='medium', seed='unseeded'), checkers=dict(task='success_check strict rules, object state', physical='autonomous_physics_quality_v1', persona='scripts/v2d_persona_contract.py', authored_persona='explicit_persona_measured_v2'),
                                               commands=dict(setup='source outputs/v2d_tasks/runtime.env', execute=f'$PRB_ISAAC_PYTHON scripts/v2d_r2_contact_run.py --clip {a.clip} --attempt {a.attempt}', replay='scripts/b09_contact_finalize.py'), artifacts=dict(run=rel(run), criteria=rel(folder / 'persona/criteria.private.json')), missing_components=[]))
    write(folder / 'row.json', dict(clip_id=a.clip, dataset='ntu120', owner='Yixuan Wang', task_package=f'{a.clip}_headphone_takeoff', interface_status='READY', environment_status='READY', attempt=a.attempt, astra_status='EXECUTED', task_success='PASS_PENDING_REVIEW' if task_ok else 'FAILED_POLICY',
                                    source_persona_success=score['status'], physical_quality=outcomes['physical_quality'], criteria_path=rel(folder / 'persona/criteria.private.json'), evidence_path=rel(folder), replay_path=rel(run / 'replay/replay.mp4'), remaining_issue='' if task_ok else str(outcomes), authored_persona_outcome=outcomes.get('persona'), review_pending=True, utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(dict(outcomes=outcomes, persona=score['status'])))


if __name__ == '__main__':
    main()
