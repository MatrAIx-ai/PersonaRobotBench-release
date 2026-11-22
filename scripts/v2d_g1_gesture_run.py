"""One Astra Medium episode per NTU hand-gesture clip on a fixed-base G1 with two Sharpa hands.

Freezes the source handoff, persona criteria and controls before the first model request, runs the
existing broker, scores the measured trace with the independent checker, replays saved states and audits
that model output equals executed actions. Never adopts a result: row.json stays review_pending.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from astra_process import terminate_group
from components_runtime import resolve_runtime
from v2d_contact_astra_policy import validate_response
import v2d_persona_contract as persona
from v2d_robot_motion_features import episode_features
from v2d_g1_gesture_score import score

OUT = ROOT/'outputs/v2d_tasks'
DEV = OUT/'_g1_gesture_dev'
FEATURES, VALIDITY = OUT/'_persona/source_features.json', OUT/'_persona/validity.json'
OWNER = os.environ.get('V2D_OWNER', 'rain305f')
PACKAGE = 'v2d_g1_sharpa_gesture_v2'
GESTURES = {'thumb up': 'thumb_up', 'thumb down': 'thumb_down', 'make ok sign': 'ok', 'make victory sign': 'victory', 'hush (quite)': 'hush', 'flick hair': 'flick_hair', 'snapping fingers': 'snap'}
GOALS = dict(thumb_up='Make a thumbs-up gesture with the right hand: thumb extended and pointing straight up, the other four fingers curled into the palm, the hand in front of the torso.',
             thumb_down='Make a thumbs-down gesture with the right hand: thumb extended and pointing straight down, the other four fingers curled into the palm, the hand in front of the torso.',
             ok='Make the OK sign with the right hand: thumb tip and index fingertip touching to form a ring, the middle, ring and little fingers extended, the hand in front of the torso.',
             victory='Make the victory sign with the right hand: index and middle fingers extended and spread into a V, ring and little fingers curled, thumb folded, the hand in front of the torso.',
             hush='Make the hush gesture with the right hand: index finger extended and vertical, its tip at the centre of the front of the face at mouth height, just outside the face, the other three fingers curled.',
             flick_hair='Flick your hair with the right hand: bring the fingers to the right side of the head at about ear height, then sweep the hand quickly backward or outward away from the face.',
             snap='Snap the fingers of the right hand with the hand raised: press the tips of the thumb and middle finger together and hold briefly, then drive the middle finger quickly down into the palm as the fingertips part.')
# The robot knows its own body: without these points the model sees torso and hands but not the head it must reach.
HEAD_POINTS = ' Robot head landmarks in world coordinates (the head and torso do not move): mouth point x=0.074 y=0.000 z=2.230 m on the front of the face; right side of the head at ear height x=-0.004 y=-0.078 z=2.271 m.'
GOALS['hush'] += HEAD_POINTS
GOALS['flick_hair'] += HEAD_POINTS
EMBODIMENT = 'Complete articulated Unitree G1 (29 DOF) with two 22-DOF Sharpa hands; pelvis fixed to the world, zero gravity, self-collision disabled, as declared in the task package'
FILES = ['v2d_g1_gesture_control.py', 'components_signing_generic_v19.py', 'signing_mount_v19.py', 'signing_actuator_v4.py', 'b12_signing_ids.py', 'b13_signing_ids.py',
         'v2d_autonomous_policy.py', 'v2d_contact_astra_policy.py', 'astra_broker.py', 'astra_provider.py', 'astra_process.py', 'astra_prompt.py', 'astra_capabilities.py']
NEUTRAL_RESULT = dict(metrics=dict(ready_s=0.0))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, private=False):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False))
    if private:
        Path(path).chmod(0o600)


def source_baseline(row, user):
    rows = [r for r in read(FEATURES)['rows'] if r['dataset'] == 'ntu120' and r['action'] == row['action'] and r['user_id'] != user]
    if len(rows) < 2:
        raise RuntimeError(f"Too few other users on {row['action']}")
    return {f: float(np.median([r['right'][f] for r in rows])) for f in persona.FEATURES}


def freeze_persona(clip, folder, gesture, row):
    py = sys.executable
    with (folder/'handoff.log').open('x') as log:
        subprocess.run([py, str(ROOT/'.runtime/v2d-profile/scripts/build_v2d_handoff.py'), '--pilot-root', str(ROOT), '--staging-root', str(ROOT), '--clip-ids', str(clip),
                        '--output-dir', str(folder/'handoff')], check=True, stdout=log, stderr=subprocess.STDOUT)
    source = folder/f'handoff/clip_{clip}/policy_input.json'
    handoff = read(source); handoff['handoff_sha256'] = sha(source)
    (folder/'persona').mkdir()
    neutral = DEV/'controls'/gesture
    baseline = source_baseline(row, handoff['binding']['user_id'])
    public, private = persona.build(handoff, FEATURES, VALIDITY, neutral, NEUTRAL_RESULT, baseline=baseline)
    private['baseline'] = dict(kind='median of other users on this action, right wrist, released recordings', values=baseline)
    if private['constraints']:
        # The scripted neutral trace only exercises the measurement path; the baseline itself comes from people.
        measured = episode_features(neutral, 0.0)['right']
        checked = persona.controls(dict(private, constraints=[dict(c, neutral_value=measured[c['feature']]) for c in private['constraints']]), neutral, NEUTRAL_RESULT)
        write(folder/'persona/controls.json', checked)
        if not checked['passed']:
            raise RuntimeError(f'Persona controls failed for clip {clip}; criteria not frozen')
    write(folder/'persona/public_context.json', public)
    write(folder/'persona/criteria.private.json', private, private=True)
    return handoff, public, private


def run_episode(clip, gesture, run, context_path, *, render_output=True, timeout=2100,
                runtime=None, controls_path=None, assets=None):
    controls = read(controls_path or DEV/'controls/gesture_controls.json')
    assert controls['status'] == 'PASS_CONTROLS' and controls['driver_sha256'] == sha(ROOT/'scripts/v2d_g1_gesture_control.py') and controls['checker_sha256'] == sha(ROOT/'scripts/v2d_g1_gesture_score.py')
    job = run/'job'; (job/'scripts').mkdir(parents=True)
    for name in FILES:
        shutil.copy2(ROOT/'scripts'/name, job/'scripts'/name)
    for name in ('motion_player', 'persona_robot_bench'):
        (job/name).symlink_to(ROOT/name, target_is_directory=True)
    runtime = runtime or resolve_runtime(ROOT); env = runtime.environment(job); env['PATH'] = os.environ['PATH']
    assets = Path(assets) if assets is not None else ROOT/'examples/real_human/signing_humanoid_cohort24/shared/assets'
    instruction = 'The arms start hanging at the sides. Raise the right hand. '+GOALS[gesture]+' Keep any final pose still for at least one second, then lower the hand back to the side.'
    driver = runtime.command(['scripts/v2d_g1_gesture_control.py', '--clip', clip, '--gesture', gesture, '--instruction', instruction, '--out', 'evidence', '--mode', 'astra',
                              '--planner-spool', 'spool', '--context', context_path, '--max-decisions', 4, '--assets', assets])
    broker = [str(runtime.python), 'scripts/astra_broker.py', '--host', 'local', '--remote-spool', 'spool', '--work', 'inference', '--reasoning-effort', 'medium', '--workers', '1',
              '--task-filter', f'v2d_g1_clip{clip}_gesture', '--prompt-policy', 'v1', '--max-requests', '4', '--drain-file', 'broker.drain']
    write(run/'protocol.json', dict(clip=clip, gesture=gesture, instruction=instruction, model='gpt-6-astra', reasoning_effort='medium', seed='unseeded', max_decisions=4, driver_command=driver, broker_command=broker,
                                    source_files={str(p.relative_to(job)): sha(p) for p in (job/'scripts').glob('*.py')}, context_sha256=sha(context_path), controls_status=controls['status'],
                                    commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), query_reference_motion_used=False))
    b = d = None; state = {}
    with runtime.lock(), (run/'broker.log').open('x') as bl, (run/'physics.log').open('x') as dl:
        state['acquired_utc'] = datetime.now(timezone.utc).isoformat(); start = time.monotonic()
        try:
            b = subprocess.Popen(broker, cwd=job, env=env, stdout=bl, stderr=subprocess.STDOUT, start_new_session=True)
            d = subprocess.Popen(driver, cwd=job, env=env, stdout=dl, stderr=subprocess.STDOUT, start_new_session=True)
            while d.poll() is None:
                if b.poll() not in (None, 0):
                    raise RuntimeError('Astra broker exited before the episode completed')
                if time.monotonic()-start > timeout:
                    raise TimeoutError('Bounded execution timeout')
                time.sleep(3)
        finally:
            if d is not None and d.poll() is None:
                state['driver_cleanup'] = terminate_group(d)
            (job/'broker.drain').touch()
            if b is not None:
                try:
                    b.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    state['broker_cleanup'] = terminate_group(b)
            state.update(driver_exit=d.returncode if d else None, broker_exit=b.returncode if b else None)
            write(run/'execution.json', state)
    if state['driver_exit'] != 0 or state['broker_exit'] != 0:
        raise RuntimeError('Native gesture process failed; see execution.json')
    if render_output:
        with runtime.lock():
            render(run, runtime)


def render(run, runtime):
    # RTX can hang after a fatal descriptor error; a saved episode can always be rendered again.
    for attempt in range(1, 4):
        try:
            with (run/'render.log').open('a') as log:
                subprocess.run(runtime.command([ROOT/'scripts/v2d_g1_gesture_render.py', '--run', run/'job/evidence', '--out', run/'replay']), cwd=ROOT, env=runtime.environment(ROOT/'scripts'), stdout=log, stderr=subprocess.STDOUT, check=True, timeout=420)
            return
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            if (run/'replay').exists():
                (run/'replay').rename(run/f'replay_failed_{attempt}_{int(time.time())}')
            if attempt == 3:
                raise


def audit(run, user):
    """Model output equals executed actions, requests equal the measured trace, and no private target leaked."""
    job = run/'job'; report, events, trace = read(job/'evidence/verification.json'), read(job/'evidence/events.json'), read(job/'evidence/trace.json')
    decisions = report.get('astra_decisions', [])
    assert decisions and report['status'] == 'EXECUTED'
    executed = [e['action'] for e in events]
    assert executed == [a for d in decisions for a in d['actions']][:len(executed)]
    context_seen = 0
    for path in sorted(job.glob('spool/*/requests/*.json')):
        req = read(path); response = path.parent.parent/'responses'/path.name
        validate_response(read(response), read(response.with_suffix('.receipt.json')), req, path.read_bytes(), response.read_bytes())
        assert not any(k in json.dumps(req) for k in ('criteria.private', 'neutral_value', 'tolerance_basis', 'query_motion'))
        context_seen += int(req['task']['source_user_context']['source']['user_id'] == user)
        # The driver reports the latest recorded frame, which is at or just before the observation time.
        latest = [r for r in trace if r['t'] <= req['observation']['time_s']+1e-9][-1]
        assert np.array_equal(latest['joint_positions_rad'], req['observation']['joint_positions_rad'])
    assert context_seen == len(decisions)
    result = dict(status='PASS_EVIDENCE_INTEGRITY', model='gpt-6-astra', effort='medium', model_calls=len(decisions), context_in_requests=context_seen, executed_actions=len(executed))
    write(run/'final_evidence_audit.json', result)
    return result


def one(clip, attempt):
    row = next(r for r in read(ROOT/'motion_player/index.json')['samples'] if r['number'] == clip)
    gesture = GESTURES[row['action']]
    folder = OUT/f'clip_{clip}'/attempt; folder.mkdir(parents=True)
    handoff, public, private = freeze_persona(clip, folder, gesture, row)
    run = folder/'run'; run.mkdir()
    run_episode(clip, gesture, run, (folder/'persona/public_context.json').resolve())
    finish(clip, attempt, row, gesture, folder, handoff, private)


def finish(clip, attempt, row, gesture, folder, handoff, private):
    """Score, audit and report a saved episode; safe to repeat because nothing is re-executed."""
    run = folder/'run'
    trace, events = read(run/'job/evidence/trace.json'), read(run/'job/evidence/events.json')
    result = score(trace, gesture, events); write(run/'gesture_results.json', result)
    checks = audit(run, handoff['binding']['user_id'])
    q = np.array([r['joint_positions_rad'] for r in trace]); t = np.array([r['t'] for r in trace])
    speed = float(np.max(np.abs(np.diff(q, axis=0))/np.diff(t)[:, None]))
    rejected = [e for e in events if e['result']['status'] != 'success']
    physical = dict(finite_measured_states=bool(trace), bounded_joint_velocity=speed < 12., no_rejected_actions=not rejected, max_joint_speed_rad_s=speed)
    physical_ok = all(v for k, v in physical.items() if k != 'max_joint_speed_rad_s')
    task = result['outcome'] == 'PASS'
    persona_score = persona.score(private, run/'job/evidence', NEUTRAL_RESULT, task)
    write(folder/'persona/score.json', persona_score)
    rel = lambda x: str(Path(x).relative_to(ROOT))
    command = f'$PRB_ISAAC_PYTHON scripts/v2d_g1_gesture_run.py --ids {clip} --attempt {attempt}'
    write(folder/'task_interface.json', dict(clip_id=clip, dataset='ntu120', source_user_id=handoff['binding']['user_id'], sample_id=handoff['binding']['query_id'], semantic_action=row['action'], gesture=gesture, embodiment=EMBODIMENT,
                                             runtime_task=f'v2d_g1_clip{clip}_gesture', task_package=PACKAGE, reset='Arms hanging at the sides (elbows 1.4 rad), 0.5 s settle', observation='Measured joint positions, measured link positions, execution history', action='Absolute joint targets via move_joints, hold, done', termination='done, four model decisions, twelve actions or 30 simulated seconds',
                                             model=dict(name='gpt-6-astra', effort='medium', seed='unseeded'), checkers=dict(task='scripts/v2d_g1_gesture_score.py', physical=physical, persona='scripts/v2d_persona_contract.py'),
                                             commands=dict(setup='scripts/b11_restore_runtime.sh', execute=command, score=f'scripts/v2d_g1_gesture_score.py --run {rel(run/"job/evidence")}', replay=f'scripts/v2d_g1_gesture_render.py --run {rel(run/"job/evidence")} --out <new dir>'),
                                             artifacts=dict(run=rel(run), criteria=rel(folder/'persona/criteria.private.json')), missing_components=[] if private['constraints'] else [private['reason']]))
    failed = [k for k, v in result['checks'].items() if not v]
    issue = '; '.join(filter(None, [', '.join(failed), *[s['reason'] for s in private.get('skipped', [])]]))
    write(folder/'row.json', dict(clip_id=clip, dataset='ntu120', owner=OWNER, task_package=PACKAGE, interface_status='READY', environment_status='READY', class_key=f'ntu120:{gesture}', attempt=attempt, astra_status='EXECUTED',
                                  task_success='PASS_PENDING_REVIEW' if task else 'FAILED_POLICY', source_persona_success=persona_score['status'], physical_quality='PASS' if physical_ok else 'FAIL', criteria_path=rel(folder/'persona/criteria.private.json'), evidence_path=rel(folder), replay_path=rel(run/'replay/replay.mp4'), remaining_issue=issue, review_pending=True, audit=checks['status'], utc=datetime.now(timezone.utc).isoformat()))
    print(clip, gesture, result['outcome'], 'persona', persona_score['status'], 'physical', physical_ok, 'hold', round(result['hold_s'], 2), 'failed', failed, result['final'], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ids', type=int, nargs='+', required=True)
    p.add_argument('--attempt', default='attempt01')
    p.add_argument('--finish-only', action='store_true', help='Render and report a saved episode; no model call')
    a = p.parse_args()
    for clip in a.ids:
        folder = OUT/f'clip_{clip}'/a.attempt
        if (folder/'row.json').exists():
            continue
        if a.finish_only:
            row = next(r for r in read(ROOT/'motion_player/index.json')['samples'] if r['number'] == clip)
            handoff = read(folder/f'handoff/clip_{clip}/policy_input.json')
            run = folder/'run'
            if not (run/'replay/render_verification.json').is_file():
                if (run/'replay').exists():
                    (run/'replay').rename(run/f'replay_interrupted_{int(time.time())}')
                runtime = resolve_runtime(ROOT)
                with runtime.lock():
                    render(run, runtime)
            finish(clip, a.attempt, row, GESTURES[row['action']], folder, handoff, read(folder/'persona/criteria.private.json'))
            continue
        try:
            one(clip, a.attempt)
        except Exception as e:
            folder.mkdir(parents=True, exist_ok=True)
            limited = any('usage limit' in p.read_text().lower() for p in (folder/'run/job/inference').glob('*/events.jsonl'))
            if limited:
                write(folder/'infrastructure_failure.json', dict(id=clip, classification='INFRASTRUCTURE_USAGE_LIMIT', cause='Codex account usage limit', error=repr(e), utc=datetime.now(timezone.utc).isoformat(), model_semantic_failure=False))
                print(clip, 'USAGE_LIMIT stopping the batch', flush=True)
                raise SystemExit(75)
            write(folder/'infrastructure_failure.json', dict(id=clip, classification='INFRASTRUCTURE_QUEUE_STEP', error=repr(e), utc=datetime.now(timezone.utc).isoformat(), model_semantic_failure=False))
            print(clip, 'INFRASTRUCTURE', repr(e)[:300], flush=True)


if __name__ == '__main__':
    main()
