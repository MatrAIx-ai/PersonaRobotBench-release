"""Round-2 Gait3D episode: free-base G1 walking with the source profile in the real model request.

Freezes the handoff and persona decision before the job, runs one Astra Medium episode through the
scripted-control-validated driver, scores it, audits provenance against the measured trace and renders
the same saved states. The reliability study admits no gait feature, so source persona stays
NOT_EVALUATED with its measured reason. Never adopts a result: row.json stays review_pending.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from astra_process import terminate_group
from audit_autonomous_astra import check_authorized_events
from b09_verify import media
from components_runtime import resolve_runtime
from v2d_contact_astra_policy import validate_response
from v2d_g1_walk_score import score

OUT = ROOT / 'outputs/v2d_tasks'
OWNER = os.environ.get('V2D_OWNER', 'Yixuan Wang')
DEV = OUT / '_g1_walk_dev'
ASSETS = DEV / 'assets'
FILES = ['v2d_g1_walk_control.py', 'v2d_r2_walk_launch.py', 'v2d_g1_walk_render.py', 'v2d_g1_walk_score.py', 'interaction_geometry.py', 'v2d_autonomous_policy.py', 'v2d_contact_astra_policy.py', 'astra_broker.py', 'astra_provider.py', 'astra_process.py', 'astra_prompt.py', 'astra_capabilities.py']
PHYSICAL = ('finite_measured_states', 'free_base_physics', 'upright_stable', 'supported_body', 'stance_not_sliding', 'no_base_jumps', 'bounded_joint_velocity')
EMBODIMENT = 'Complete articulated free-base Unitree G1 (Isaac Lab g1_minimal, 37 joints, 44 bodies, hands attached); only foot and torso colliders; walking by NVIDIA pretrained Isaac-Velocity-Flat-G1-v0, whose gait is not human-like'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, private=False):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False))
    if private:
        Path(path).chmod(0o600)


def audit(folder, protocol):
    """Provenance: model output equals executed commands, and every request equals the measured trace."""
    from astra_provider import audit_codex_identity_retry, inference_call_count
    job = folder / 'job'
    report, trace, events = read(job / 'evidence/verification.json'), read(job / 'evidence/trace.json'), read(job / 'evidence/autonomous_events.json')
    assert report['clip'] == protocol['clip'] and protocol['model'] == 'gpt-6-astra' and protocol['reasoning_effort'] == 'medium'
    for name, value in protocol['source_files'].items():
        # The renderer runs after the episode and media() ties its output to the trace, so it cannot affect measurements.
        assert name.endswith('v2d_g1_walk_render.py') or sha(job / name) == value, name
    decisions = report['astra_decisions']
    assert decisions and events == report['autonomous_events']
    check_authorized_events(decisions, events)
    requests = {read(p)['request_id']: p for p in job.glob('spool/*/requests/*.json')}
    invocations = {read(p)['request_id']: p for p in job.glob('inference/*/invocation.json')}
    assert len(requests) == len(invocations) == len(decisions)
    context_seen = 0
    for d in decisions:
        request = requests[d['request_id']]
        response = request.parent.parent / 'responses' / request.name
        receipt = response.with_suffix('.receipt.json')
        inv = invocations[d['request_id']]
        req, res = read(request), read(response)
        validate_response(res, read(receipt), req, request.read_bytes(), response.read_bytes())
        audit_codex_identity_retry(inv.parent, read(receipt), req, request.read_bytes(), response.read_bytes())
        assert read(inv) == read(receipt) and sha(inv.parent / 'request.json') == sha(request) and sha(inv.parent / 'response.json') == sha(response)
        assert d['actions'] == [s['action'] for s in res['steps']] and d['request_sha256'] == sha(request) and d['response_sha256'] == sha(response)
        assert not any(k in req['observation'] for k in ('reference_motion', 'query_motion', 'source_trajectory'))
        context_seen += int(req['task'].get('source_user_context', {}).get('source', {}).get('user_id') == protocol['source_identity']['user_id'])
        obs = req['observation']
        nearest = min(trace, key=lambda r: abs(r['t'] - obs['time_s']))
        assert abs(nearest['t'] - obs['time_s']) < 1e-8
        for key in ('root_position', 'root_quaternion_wxyz', 'foot_positions', 'joint_positions'):
            assert np.array_equal(np.asarray(obs[key]), np.asarray(nearest[key])), key
    assert context_seen == len(decisions), 'A model request lacked the source user context'
    for event in events:
        action = event['action']
        if action['skill'] == 'done':
            continue
        rows = [r for r in trace if event['start_s'] + 1e-6 < r['t'] <= event['end_s'] + 1e-6]
        expected = [action.get('speed_m_s', 0.), action.get('lateral_m_s', 0.), action.get('yaw_rate_rad_s', 0.)] if action['skill'] == 'walk' else [0., 0., 0.]
        assert rows and all(np.allclose(r['command'], expected, atol=1e-6) for r in rows)
    measured, recorded = score(trace, report), read(job / 'evidence/walking_results.json')
    assert measured['outcome'] == recorded['outcome'] and measured['metrics'] == recorded['metrics']
    result = dict(status='PASS_EVIDENCE_INTEGRITY', clip=protocol['clip'], model='gpt-6-astra', effort='medium', model_calls=sum(inference_call_count(read(path)) for path in invocations.values()), accepted_model_decisions=len(decisions), context_in_requests=context_seen, raw_output_action_discrepancies=0, semantic_task=measured['outcome'], metrics=measured['metrics'], checks=measured['checks'])
    write(folder / 'final_evidence_audit.json', result)
    return result


def run_episode(clip, folder, context, *, render_output=True, timeout=2100, runtime=None,
                controls_path=None, assets=None):
    controls = read(controls_path or DEV / 'controls/walking_controls.json')
    assert controls['status'] == 'PASS_CONTROLS' and controls['driver_sha256'] == sha(ROOT / 'scripts/v2d_g1_walk_control.py') and controls['checker_sha256'] == sha(ROOT / 'scripts/v2d_g1_walk_score.py')
    job = folder / 'job'
    (job / 'scripts').mkdir(parents=True)
    for name in FILES:
        shutil.copy2(ROOT / 'scripts' / name, job / 'scripts' / name)
    for name in ('motion_player', 'persona_robot_bench'):
        (job / name).symlink_to(os.path.relpath(ROOT / name, job), target_is_directory=True)
    write(job / 'source_user_context.json', context)
    runtime = runtime or resolve_runtime(ROOT)
    assets = Path(assets) if assets is not None else ASSETS
    env = runtime.environment(job)
    row = next(r for r in read(ROOT / 'motion_player/index.json')['samples'] if r['number'] == clip)
    driver = runtime.command(['scripts/v2d_r2_walk_launch.py', '--out', 'evidence', '--mode', 'astra', '--clip', str(clip), '--planner-spool', 'spool', '--assets', str(assets)])
    broker = [str(runtime.python), 'scripts/astra_broker.py', '--host', 'local', '--remote-spool', 'spool', '--work', 'inference', '--reasoning-effort', 'medium', '--workers', '1',
              '--task-filter', f'v2d_g1_clip{clip}_walking', '--prompt-policy', 'v1', '--max-requests', '3', '--drain-file', 'broker.drain']
    protocol = dict(clip=clip, source_identity=row, model='gpt-6-astra', reasoning_effort='medium', seed='unseeded', controls=dict(status=controls['status'], driver_sha256=controls['driver_sha256'], checker_sha256=controls['checker_sha256']),
                    source_files={str(p.relative_to(job)): sha(p) for p in (job / 'scripts').glob('*.py')}, context_sha256=sha(job / 'source_user_context.json'), driver_command=driver, broker_command=broker, runtime=runtime.record(),
                    max_decisions=3, max_actions=6, max_sim_seconds=20, query_reference_motion_used=False, commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    write(folder / 'protocol.json', protocol)
    b = d = None
    state = {}
    with runtime.lock(), (folder / 'broker.log').open('x') as bl, (folder / 'physics.log').open('x') as dl:
        state['acquired_utc'] = datetime.now(timezone.utc).isoformat()
        start = time.monotonic()
        try:
            b = subprocess.Popen(broker, cwd=job, env=env, stdout=bl, stderr=subprocess.STDOUT, start_new_session=True)
            d = subprocess.Popen(driver, cwd=job, env=env, stdout=dl, stderr=subprocess.STDOUT, start_new_session=True)
            while d.poll() is None:
                elapsed = time.monotonic() - start
                if elapsed > 300 and not (list(job.glob('spool/*/requests/*.json')) or list(job.glob('inference/*/invocation.json'))):
                    raise TimeoutError('Pre-request startup; no inference executed')
                if b.poll() not in (None, 0):
                    raise RuntimeError('Astra broker exited before the episode completed')
                if elapsed > timeout:
                    raise TimeoutError('Bounded execution timeout')
                time.sleep(5)
        finally:
            if d is not None and d.poll() is None:
                state['driver_cleanup'] = terminate_group(d)
            (job / 'broker.drain').touch()
            if b is not None:
                try:
                    b.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    state['broker_cleanup'] = terminate_group(b)
            state.update(driver_exit=d.returncode if d else None, broker_exit=b.returncode if b else None)
            state['frozen_sources_intact'] = all(sha(job / k) == v for k, v in protocol['source_files'].items())
            write(folder / 'execution.json', state)
    if state['driver_exit'] != 0 or state['broker_exit'] != 0:
        raise RuntimeError('Native walking process failed; see execution.json')
    with (folder / 'score.log').open('x') as log:
        subprocess.run(runtime.command(['scripts/v2d_g1_walk_score.py', '--run', 'evidence']), cwd=job, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if render_output:
        with runtime.lock():
            render(clip, folder, runtime=runtime, assets=assets)


def render(clip, folder, *, runtime=None, assets=None):
    """Saved-state replay of the measured episode; the caller holds the GPU lock."""
    runtime = runtime or resolve_runtime(ROOT)
    assets = Path(assets) if assets is not None else ASSETS
    job = folder / 'job'
    if not (job / 'scripts/interaction_geometry.py').exists():
        shutil.copy2(ROOT / 'scripts/interaction_geometry.py', job / 'scripts/interaction_geometry.py')
    with (folder / 'render.log').open('a') as log:
        subprocess.run(runtime.command(['scripts/v2d_g1_walk_render.py', '--run', 'evidence', '--out', str(folder / 'replay'), '--assets', str(assets), '--label', f'CLIP {clip}']), cwd=job, env=runtime.environment(job), stdout=log, stderr=subprocess.STDOUT, check=True)
    if not (folder / 'replay/render_verification.json').is_file():
        raise RuntimeError(f'Render produced no verification for clip {clip}; see render.log')


def one(clip, attempt):
    py = sys.executable
    folder = OUT / f'clip_{clip}' / attempt
    folder.mkdir(parents=True)
    with (folder / 'handoff.log').open('x') as log:
        subprocess.run([py, str(ROOT / '.runtime/v2d-profile/scripts/build_v2d_handoff.py'), '--pilot-root', str(ROOT), '--staging-root', str(ROOT), '--clip-ids', str(clip), '--output-dir', str(folder / 'handoff')], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    handoff = read(folder / f'handoff/clip_{clip}/policy_input.json')
    gate = read(OUT / '_persona/validity.json')['datasets']['gait3d']
    reason = f"{len(handoff['support'])} independent recording of this subject; across {gate['subjects_with_two_recordings']} subjects, test-retest ICC is at most {max(gate['test_retest_icc'].values()):.2f} and leg length {gate['test_retest_icc']['leg_length']:.2f}, so no user-specific gait target is justified. No source clock for timing."
    (folder / 'persona').mkdir()
    private = dict(schema='v2d_persona_criteria.v2', binding=handoff['binding'], status='NOT_EVALUATED', reason=reason, constraints=[], skipped=[], scope='None')
    context = dict(source=dict(dataset='gait3d', user_id=handoff['binding']['user_id']), instruction=handoff['personalized_instruction'], verified_user_facts=handoff['user_evidence']['profile'], task_conditions=handoff['condition'], support_inventory=handoff['support'], measured_support_summary=[],
                   usage='No released attribute or reliable measured gait feature is available for this user, so no style adjustment is expected.')
    write(folder / 'persona/criteria.private.json', private, private=True)
    write(folder / 'persona/public_context.json', context)
    write(folder / 'persona/score.json', dict(schema='v2d_persona_score.v2', status='NOT_EVALUATED', checks=[], skipped=[], reason=reason, scope='None'))
    run = folder / 'run'
    run.mkdir()
    run_episode(clip, run, context)
    finish(clip, folder)


def usage_limited(run):
    return any('usage limit' in p.read_text().lower() for p in (run / 'job/inference').glob('*/events.jsonl'))


def finish(clip, folder):
    """Audit, media check and row from the saved episode; safe to repeat because nothing is re-executed."""
    run = folder / 'run'
    if usage_limited(run):
        write(folder / 'infrastructure_failure.json', dict(id=clip, classification='INFRASTRUCTURE_ZERO_INFERENCE', cause='Codex account usage limit', model_semantic_failure=False))
        raise SystemExit(75)
    handoff = read(folder / f'handoff/clip_{clip}/policy_input.json')
    reason = read(folder / 'persona/criteria.private.json')['reason']
    result = read(run / 'job/evidence/walking_results.json')
    checks = audit(run, read(run / 'protocol.json'))['checks']
    media(run / 'replay', run / 'job/evidence/trace.json', run / 'job/evidence/verification.json')
    task_ok = result['outcome'] == 'PASS'
    physical = 'PASS' if all(checks.get(k) for k in PHYSICAL) else 'FAIL'
    rel = lambda x: str(Path(x).relative_to(ROOT))
    write(folder / 'task_interface.json', dict(clip_id=clip, dataset='gait3d', source_user_id=handoff['binding']['user_id'], sample_id=handoff['binding']['query_id'], semantic_action=handoff['semantic_action'], task_package='v2d_g1_upright_contact_walking_v1', runtime_task_id=f'v2d_g1_clip{clip}_walking', embodiment=EMBODIMENT,
                                               reset='Free-base G1 settled 2 s under the policy at zero command; no root or joint writes afterwards', observation='Measured root pose and velocity, foot positions and contact forces, joint positions', action='Schema-validated walk, stand and done skills: commanded velocities for the pretrained closed-loop policy', termination='Model done, 3 decisions, 6 actions or 20 simulated seconds',
                                               model=dict(name='gpt-6-astra', effort='medium', seed='unseeded'), checkers=dict(task='scripts/v2d_g1_walk_score.py', physical=list(PHYSICAL), persona='NOT_EVALUATED'), commands=dict(setup='source outputs/v2d_tasks/runtime.env', execute=f'$PRB_ISAAC_PYTHON scripts/v2d_r2_walking_run.py --ids {clip} --attempt {folder.name}', score='scripts/v2d_g1_walk_score.py --run evidence', replay='scripts/v2d_g1_walk_render.py'),
                                               artifacts=dict(run=rel(run), criteria=rel(folder / 'persona/criteria.private.json')), missing_components=[reason]))
    failed = [k for k, v in result['checks'].items() if not v]
    write(folder / 'row.json', dict(clip_id=clip, dataset='gait3d', owner=OWNER, task_package='v2d_g1_upright_contact_walking_v1', interface_status='READY', environment_status='READY', class_key='gait3d:walking', attempt=folder.name, astra_status='EXECUTED', task_success='PASS_PENDING_REVIEW' if task_ok else 'FAILED_POLICY', physical_quality=physical,
                                    remaining_issue=(', '.join(failed) + '. ' if failed else '') + reason, source_persona_success='NOT_EVALUATED', criteria_path=rel(folder / 'persona/criteria.private.json'), evidence_path=rel(folder), replay_path=rel(run / 'replay/replay.mp4'), review_pending=True, utc=datetime.now(timezone.utc).isoformat()))
    print(clip, result['outcome'], physical, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ids', type=int, nargs='+', required=True)
    p.add_argument('--attempt', default='attempt01')
    p.add_argument('--finish-only', action='store_true', help='Re-render and report a saved episode; no model call')
    a = p.parse_args()
    for clip in a.ids:
        folder = OUT / f'clip_{clip}' / a.attempt
        if (folder / 'row.json').exists():
            continue
        if a.finish_only:
            import fcntl
            lock = resolve_runtime(ROOT).lock_path.open('a')
            fcntl.flock(lock, fcntl.LOCK_EX)
            replay = folder / 'run/replay'
            if replay.is_dir() and not any(replay.iterdir()):
                replay.rmdir()
            render(clip, folder / 'run')
            fcntl.flock(lock, fcntl.LOCK_UN)
            finish(clip, folder)
            continue
        try:
            one(clip, a.attempt)
        except Exception as e:
            # A tooling failure on one clip stays visible and does not stop the others.
            write(folder / 'infrastructure_failure.json', dict(id=clip, classification='INFRASTRUCTURE_QUEUE_STEP', error=repr(e), utc=datetime.now(timezone.utc).isoformat(), model_semantic_failure=False))
            print(clip, 'INFRASTRUCTURE', repr(e)[:200], flush=True)


if __name__ == '__main__':
    main()
