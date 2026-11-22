"""Round-2 signing queue: one persona-conditioned Astra Medium episode per clip, sequentially.

Per clip: source handoff, frozen persona criteria, class gate re-validation, real episode through the
unchanged class runner, inference audit, frozen task checker, dense hand/body guard, saved-state replay,
raw contact sheet and persona score. Every artifact goes to outputs/v2d_tasks/clip_{id}/{attempt}/. The
queue never adopts a result: row.json stays review_pending until an actual replay review.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import v2d_persona_contract as persona
from signing_guard_evidence_v1 import validate_class

OUT = ROOT / 'outputs/v2d_tasks'
PROFILE = ROOT / '.runtime/v2d-profile'
FEATURES = OUT / '_persona/source_features.json'
VALIDITY = OUT / '_persona/validity.json'
RESUME = False
EMBODIMENT = 'Unitree G1 29-DOF upper-body articulated with two 22-DOF Sharpa hands; fixed base, gravity disabled, self collision disabled (declared in each class contract)'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, private=False):
    path = Path(path)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    if private:
        path.chmod(0o600)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def call(args, log):
    """Run a child to completion in the repository root; a first run's log file must be new."""
    with Path(log).open('a' if RESUME else 'x') as f:
        return subprocess.run([str(x) for x in args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode


def must(args, log):
    code = call(args, log)
    if code:
        raise RuntimeError(f'{Path(str(args[1])).name} exit {code}; see {log}')


def locate(run):
    run = ROOT / run
    evidence = next((c for c in (run / 'job/evidence', run / 'evidence', run) if (c / 'verification.json').is_file() or (c / 'verification.json.gz').is_file()), None)
    result = next((c for c in (run / 'semantic_result/result.json', run / 'result.json') if c.is_file()), None)
    return evidence, read(result) if result else None


def usage_limited(run):
    for events in (run / 'job/inference').glob('*/events.jsonl'):
        if 'usage limit' in events.read_text().lower():
            return str(events)


def prepare(n, spec, attempt_dir):
    """Handoff and frozen criteria, written before any model call."""
    py = sys.executable
    attempt_dir.mkdir(parents=True)
    must([py, PROFILE / 'scripts/build_v2d_handoff.py', '--pilot-root', ROOT, '--staging-root', ROOT, '--clip-ids', n, '--output-dir', attempt_dir / 'handoff'], attempt_dir / 'handoff.log')
    handoff = read(attempt_dir / f'handoff/clip_{n}/policy_input.json')
    handoff['handoff_sha256'] = sha(attempt_dir / f'handoff/clip_{n}/policy_input.json')
    (attempt_dir / 'persona').mkdir()
    if spec.get('neutral_run'):
        evidence, result = locate(spec['neutral_run'])
    else:
        evidence, result = None, None
    if evidence is None:
        public = dict(source=dict(dataset=handoff['binding']['source_dataset'], user_id=handoff['binding']['user_id']), instruction=handoff['personalized_instruction'], verified_user_facts=handoff['user_evidence']['profile'],
                      task_conditions=handoff['condition'], support_inventory=handoff['support'], measured_support_summary=[], usage='No measured support summary is available for this class.')
        private = dict(schema='v2d_persona_criteria.v2', binding=handoff['binding'], status='NOT_EVALUATED', reason='Class has no measured neutral control for calibration.', constraints=[], skipped=[], scope='None')
    else:
        public, private = persona.build(handoff, FEATURES, VALIDITY, evidence, result)
    if private['constraints']:
        checked = persona.controls(private, evidence, result)
        write(attempt_dir / 'persona/controls.json', checked)
        if not checked['passed']:
            raise RuntimeError(f'Persona controls failed for clip {n}; criteria not frozen')
    write(attempt_dir / 'persona/public_context.json', public)
    write(attempt_dir / 'persona/criteria.private.json', private, private=True)
    return handoff, public, private


def interface(n, spec, attempt_dir, handoff, status):
    run = attempt_dir / 'run'
    rel = lambda p: str(Path(p).relative_to(ROOT))
    command = ['$PRB_ISAAC_PYTHON', 'scripts/v2d_r2_signing_queue.py', '--ids', str(n), '--attempt', attempt_dir.name]
    write(attempt_dir / 'task_interface.json', dict(
        clip_id=n, dataset=handoff['binding']['source_dataset'], source_user_id=handoff['binding']['user_id'], sample_id=handoff['binding']['query_id'], semantic_action=handoff['semantic_action'],
        task_package=spec['version'], runtime_task_id=f'v2d_clip{n}_signing_diagnostic', embodiment=EMBODIMENT,
        reset=dict(driver=spec['driver'], binding='Settled rest pose after physics reset; pose updates after reset are refused and counted'),
        observation='Measured joint state, named link positions and measured signing geometry from the driver (job/inference/*/request.json)',
        action='Schema-validated skills move_joints, move_hand_pose, probe_hand_pose, hold, done decoded by the driver into G1 and Sharpa joint targets',
        termination='Model done, decision budget, action budget or 20 s simulated limit', model=dict(name='gpt-6-astra', effort='medium', seed='unseeded'),
        checkers=dict(task=spec['checker'], task_contract=spec['contract'], physical='scripts/signing_hand_body_guard_v1.py', persona='scripts/v2d_persona_contract.py'),
        commands=dict(setup='source outputs/v2d_tasks/runtime.env', execute=' '.join(command), score='scripts/full_plan_evaluate_frozen.py and scripts/signing_hand_body_guard_v1.py on run/', replay='scripts/full_plan_render.py with scripts/components_signing_go_render.py'),
        artifacts=dict(run=rel(run), handoff=rel(attempt_dir / 'handoff'), criteria=rel(attempt_dir / 'persona/criteria.private.json'), public_context=rel(attempt_dir / 'persona/public_context.json')),
        missing_components=status))


def execute(n, key, spec, attempt_dir, handoff):
    py = sys.executable
    run = attempt_dir / 'run'
    if spec.get('physical_gate'):
        try:
            validate_class(ROOT / spec['physical_gate'], ROOT / spec['gate'])
        except KeyError as missing:
            # Gates written before per-case semantic bindings: check what they record and say so.
            gate = read(ROOT / spec['physical_gate'])
            assert gate['status'] == 'VALIDATED_SUPPLEMENTAL_PHYSICAL_CONTROLS' and gate['semantic_control_gate_sha256'] == sha(ROOT / spec['gate'])
            write(attempt_dir / 'gate_note.json', dict(note=f'Physical gate predates per-case bindings (no {missing}); status and semantic gate hash checked, per-case replay not re-verified.'))
    args = [py, 'scripts/v2d_r2_launch_runner.py', '--user-context', attempt_dir / 'persona/public_context.json', '--runner', ROOT / spec['runner'], '--clip', n, '--out', run,
            '--positive-control', ROOT / spec['positive_control'], '--no-action-control', ROOT / spec['no_action_control'], '--contract', ROOT / spec['contract'], '--semantic-controls', ROOT / spec['gate'], '--thumb-validation', ROOT / spec['thumb_validation']]
    if not spec['runner'].endswith('signing_go_v4_run.py'):
        args += ['--driver', ROOT / spec['driver'], '--checker', ROOT / spec['checker']]
    if spec.get('arm_validation'):
        args += ['--arm-validation', ROOT / spec['arm_validation']]
    code = 0 if RESUME else call(args, attempt_dir / 'launcher.log')
    raw = run / 'job/evidence'
    row = dict(clip_id=n, dataset=handoff['binding']['source_dataset'], owner='Yixuan Wang', task_package=spec['version'], interface_status='READY', environment_status='READY', class_key=key, attempt=attempt_dir.name)
    rel = str(raw.relative_to(ROOT / 'outputs/claims/full_plan_20261022', walk_up=True))
    render = [py, 'scripts/full_plan_render.py', '--runs', rel, '--tag', f'r2_{n}_{attempt_dir.name}', '--renderer', ROOT / 'scripts/components_signing_go_render.py', '--view', spec['view']]

    def sheets():
        if not (raw.parent / 'evidence_review_attempt01/replay.mp4').is_file():
            must(render, attempt_dir / 'render.log')
        if (run / 'raw_review/sheet.png').is_file():
            return
        frames = len(read(raw / 'trace.json'))
        picks = sorted({0, frames // 6, frames // 3, frames // 2, (2 * frames) // 3, (5 * frames) // 6, frames - 1})
        must([py, 'scripts/signing_raw_contact_sheet.py', '--run', raw, '--out', run / 'raw_review', '--frames', *picks, '--crop', 260, 90, 700, 560], attempt_dir / 'raw_sheet.log')
        must([py, 'scripts/takeover_20261027/make_sheets.py', '--run', run], attempt_dir / 'near_sheet.log')
    if code:
        hit = usage_limited(run) if run.exists() else None
        if hit:
            write(attempt_dir / 'infrastructure_failure.json', dict(id=n, classification='INFRASTRUCTURE_ZERO_INFERENCE', cause='Codex account usage limit', evidence=hit, model_semantic_failure=False))
            return dict(row, astra_status='BLOCKED', task_success='BLOCKED', remaining_issue='Codex usage limit; rerun required'), 'PAUSE'
        report = raw / 'verification.json'
        if not (report.exists() and read(report).get('status') == 'FAIL' and read(report).get('astra_decisions')):
            write(attempt_dir / 'infrastructure_failure.json', dict(id=n, classification='INFRASTRUCTURE_RUNNER_EXIT', exit=code, utc=now(), model_semantic_failure=False))
            return dict(row, astra_status='INFRASTRUCTURE_FAILURE', task_success='NOT_EVALUATED', remaining_issue=f'Runner exit {code}; see launcher.log'), 'RERUN'
        must([py, 'scripts/audit_signing_failed_execution.py', '--run', run, '--out', run / 'failed_inference_audit.json'], attempt_dir / 'audit.log')
        sheets()
        events = [e for e in read(raw / 'autonomous_events.json') if e['result']['status'] != 'success']
        reason = str(events[0]['result'].get('error') or events[0]['result'].get('reason')) if events else 'rejected action'
        return dict(row, astra_status='EXECUTED_ACTION_REJECTED', task_success='FAILED_POLICY', physical_quality='NOT_EVALUATED', remaining_issue=reason[:200]), 'REVIEW'
    if not (run / 'inference_audit.json').is_file():
        must([py, 'scripts/audit_signing_inference.py', '--run', run, '--out', run / 'inference_audit.json'], attempt_dir / 'audit.log')
    if not (run / 'semantic_result/result.json').is_file():
        legacy = 'implementation_dependencies' not in read(ROOT / spec['contract'])
        must([py, 'scripts/v2d_r2_evaluate_legacy.py' if legacy else 'scripts/full_plan_evaluate_frozen.py', '--run', run, '--checker-name', Path(spec['checker']).name], attempt_dir / 'score.log')
    if not (run / 'actual_collider_guard/result.json').is_file():
        must([py, 'scripts/signing_hand_body_guard_v1.py', '--run', raw, '--out', run / 'actual_collider_guard'], attempt_dir / 'guard.log')
    result, guard = read(run / 'semantic_result/result.json'), read(run / 'actual_collider_guard/result.json')
    sheets()
    outcome = next(result[k] for k in ('authored_task_success', 'scoped_lexical_task_success', 'task_success') if k in result)
    passed = outcome in ('PASS', 'PASS*')  # task success is the semantic goal; the guard sets physical quality alone
    failed = [k for k, v in result.get('terms', result.get('checks', {})).items() if not v] + ([] if guard['passed'] else ['whole_episode_hand_body_nonpenetration'])
    return dict(row, astra_status='EXECUTED', task_success='PASS_PENDING_REVIEW' if passed else 'FAILED_POLICY', physical_quality='PASS' if guard['passed'] else 'FAIL', remaining_issue=', '.join(failed)[:300]), 'REVIEW'


def finish(n, attempt_dir, row, private):
    run = attempt_dir / 'run'
    raw = run / 'job/evidence'
    result_path = run / 'semantic_result/result.json'
    task_ok = row.get('task_success') == 'PASS_PENDING_REVIEW'
    if raw.exists() and row.get('astra_status', '').startswith('EXECUTED') and private['constraints']:
        score = persona.score(private, raw, read(result_path) if result_path.is_file() else None, task_ok)
    else:
        score = dict(schema='v2d_persona_score.v2', status='NOT_EVALUATED', checks=[], skipped=private.get('skipped', []), reason=private.get('reason'), scope=private.get('scope'))
    write(attempt_dir / 'persona/score.json', score)
    rel = lambda p: str(Path(p).relative_to(ROOT))
    near = raw.parent / 'evidence_review_attempt01/replay.mp4'
    row.update(source_persona_success=score['status'], criteria_path=rel(attempt_dir / 'persona/criteria.private.json'), evidence_path=rel(attempt_dir), replay_path=rel(near) if near.is_file() else '', review_pending=True, utc=now())
    write(attempt_dir / 'row.json', row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ids', type=int, nargs='+', required=True)
    p.add_argument('--attempt', default='attempt01')
    p.add_argument('--prepare-only', action='store_true', help='Build handoff and frozen criteria without a model call')
    p.add_argument('--resume-scoring', action='store_true', help='Finish a saved episode after a tooling failure; no new model call')
    a = p.parse_args()
    if a.resume_scoring:
        global RESUME
        RESUME = True
    classes = read(ROOT / 'configs/v2d_r2_signing_classes.json')
    index = {n: k for k, v in classes.items() for n in v['ids']}
    status_path = OUT / '_queue_status.json'
    done = []
    for n in a.ids:
        key = index[n]
        spec = classes[key]
        attempt_dir = OUT / f'clip_{n}' / a.attempt
        if a.resume_scoring:
            failure = attempt_dir / 'infrastructure_failure.json'
            if not (attempt_dir / 'run/job/evidence/verification.json').is_file():
                raise RuntimeError(f'Clip {n} has no saved episode to score')
            if failure.is_file():
                failure.rename(attempt_dir / 'tooling_failure_resolved.json')
            handoff, private = read(attempt_dir / f'handoff/clip_{n}/policy_input.json'), read(attempt_dir / 'persona/criteria.private.json')
            row, state = execute(n, key, spec, attempt_dir, handoff)
            finish(n, attempt_dir, row, private)
            continue
        if (attempt_dir / 'row.json').exists():
            done.append(n)
            continue
        if attempt_dir.exists():
            raise RuntimeError(f'Existing incomplete {attempt_dir}; preserve it and use a new attempt name')
        write(status_path, dict(utc=now(), pid=os.getpid(), state='RUNNING', current_id=n, done=done))
        handoff, public, private = prepare(n, spec, attempt_dir)
        gaps = [] if private['constraints'] else [private['reason']]
        interface(n, spec, attempt_dir, handoff, gaps + [s['reason'] for s in private['skipped']])
        if a.prepare_only:
            done.append(n)
            continue
        try:
            row, state = execute(n, key, spec, attempt_dir, handoff)
            finish(n, attempt_dir, row, private)
        except Exception as e:
            # One clip's tooling failure must not stop the others; it stays visible and needs a new attempt.
            write(attempt_dir / 'infrastructure_failure.json', dict(id=n, classification='INFRASTRUCTURE_QUEUE_STEP', error=repr(e), traceback=traceback.format_exc(), utc=now(), model_semantic_failure=False))
            write(attempt_dir / 'row.json', dict(clip_id=n, dataset=handoff['binding']['source_dataset'], owner='Yixuan Wang', task_package=spec['version'], interface_status='READY', environment_status='READY', class_key=key, attempt=attempt_dir.name, astra_status='INFRASTRUCTURE_FAILURE', task_success='NOT_EVALUATED',
                                                 source_persona_success='NOT_EVALUATED', remaining_issue=repr(e)[:200], review_pending=True, utc=now()))
            state = 'RERUN'
        done.append(n)
        if state == 'PAUSE':
            write(status_path, dict(utc=now(), pid=os.getpid(), state='PAUSED_USAGE_LIMIT', current_id=n, done=done))
            return
    write(status_path, dict(utc=now(), pid=os.getpid(), state='QUEUE_FINISHED_PENDING_REVIEW', done=done))


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        (OUT / '_queue_error.json').write_text(json.dumps(dict(error=repr(e), traceback=traceback.format_exc(), utc=now()), indent=2))
        raise
