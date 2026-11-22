"""Isolated Astra Medium signing diagnostic using the existing broker/runtime."""
import argparse
from b13_signing_ids import B13_IDS
from b12_signing_ids import B12_IDS
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from components_runtime import resolve_runtime

ROOT = Path(__file__).resolve().parents[1]


def stop(process):
    from astra_process import terminate_group
    if process is not None:
        return terminate_group(process, grace_s=20.)


def inference_started(job):
    return (any((job/'spool').glob('*/requests/*.json'))
            or any((job/'inference').glob('*/invocation.json'))
            or any((job/'inference').glob('*/events.jsonl'))
            or (job/'evidence/autonomous_events.json').exists())


def cancel(signum, frame):
    raise InterruptedError(f'Runner cancelled by signal {signum}')


def main():
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip', type=int, choices=B13_IDS + B12_IDS, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--positive-control', type=Path, required=True)
    p.add_argument('--no-action-control', type=Path, required=True)
    p.add_argument('--owner-waives-semantic-checker', action='store_true',
                   help='Explicitly acknowledge this diagnostic has no semantic task checker; never implies measured success.')
    a = p.parse_args()
    p.error('Legacy owner-waiver acceptance revoked. No validated strict semantic runner is configured; see B12_B13_semantic_20261019.')
    implementation = hashlib.sha256((ROOT/'scripts/components_signing_diagnostic.py').read_bytes()).hexdigest()
    positive = json.loads(a.positive_control.read_text()); negative = json.loads(a.no_action_control.read_text())
    for control in [positive, negative]:
        if control.get('status') != 'EXECUTED' or control.get('implementation_sha256') != implementation:
            raise ValueError('Missing/stale physical control; rerun controls for this implementation')
    c = positive.get('actuation_control', {})
    if c.get('measured_delta_rad', 0) < .1 or c.get('max_joint_error_rad', 1e9) > .2:
        raise ValueError('Physical actuation positive control failed')
    if negative.get('no_action_max_drift_rad', 1e9) > .03:
        raise ValueError('No-action control drift exceeds frozen 0.03 rad limit')
    runtime = resolve_runtime(ROOT); environment = runtime.environment(ROOT)
    folder = a.out.resolve(); folder.mkdir(parents=True, exist_ok=False)
    job = folder/'job'; job.mkdir(); scripts = job/'scripts'; scripts.mkdir()
    for source in (ROOT/'scripts').glob('*.py'): shutil.copy2(source, scripts/source.name)
    for name in ['motion_player', 'manifests', 'persona_robot_bench', 'supply_rack', 'examples']:
        (job/name).symlink_to(os.path.relpath(ROOT/name, job), target_is_directory=True)
    hashes = {str(f.relative_to(job)): hashlib.sha256(f.read_bytes()).hexdigest() for f in scripts.glob('*.py')}
    row = next(r for r in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if r['number'] == a.clip)
    driver = runtime.command(['scripts/components_signing_diagnostic.py', '--clip', str(a.clip), '--mode', 'astra',
                              '--assets', 'examples/real_human/signing_humanoid_cohort24/shared/assets',
                              '--out', 'evidence', '--planner-spool', 'spool', '--max-decisions', '2'])
    broker = [str(runtime.python), 'scripts/astra_broker.py', '--host', 'local', '--remote-spool', 'spool',
              '--work', 'inference', '--reasoning-effort', 'medium', '--workers', '1',
              '--task-filter', f'v2d_clip{a.clip}_signing_diagnostic', '--prompt-policy', 'v1',
              '--max-requests', '2', '--drain-file', 'broker.drain']
    environment = runtime.environment(job)
    protocol = dict(clip=a.clip, source_sample=row, model='gpt-6-astra', effort='medium', max_model_decisions=2,
                    source_files=hashes, driver_command=driver, broker_command=broker, runtime=runtime.record(),
                    scope='Diagnostic model-to-physical-joint execution; semantic/source-persona checkers unavailable',
                    owner_acceptance='PENDING_COMPLETED_DIAGNOSTIC', automatic_task_success='NOT_EVALUATED',
                    owner_waiver_explicit=a.owner_waives_semantic_checker,
                    source_persona_success='N/A', source_reference_motion_used=False,
                    commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                    diff_sha256=hashlib.sha256(subprocess.check_output(['git','diff','--binary'], cwd=ROOT)).hexdigest(),
                    positive_control_sha256=hashlib.sha256(a.positive_control.read_bytes()).hexdigest(),
                    no_action_control_sha256=hashlib.sha256(a.no_action_control.read_bytes()).hexdigest())
    (folder/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    b = d = None
    with runtime.lock():
        started = time.monotonic()
        with (folder/'broker.log').open('x') as bl, (folder/'physics.log').open('x') as pl:
            try:
                b = subprocess.Popen(broker, cwd=job, env=environment, stdout=bl, stderr=subprocess.STDOUT, start_new_session=True)
                time.sleep(.5)
                if b.poll() is not None: raise RuntimeError('Broker startup failed')
                d = subprocess.Popen(driver, cwd=job, env=environment, stdout=pl, stderr=subprocess.STDOUT, start_new_session=True)
                (folder/'owned_processes.json').write_text(json.dumps(dict(driver_pid=d.pid, broker_pid=b.pid, runner_pid=os.getpid())))
                while d.poll() is None:
                    elapsed = time.monotonic()-started
                    if elapsed > 300 and not inference_started(job):
                        (folder/'startup_failure.json').write_text(json.dumps(dict(
                            reason='PRE_REQUEST_STARTUP_TIMEOUT', elapsed_seconds=elapsed,
                            no_request_invocation_or_actions=True, driver_pid=d.pid, broker_pid=b.pid), indent=2)+'\n')
                        raise TimeoutError('Pre-request startup exceeded 300 seconds')
                    if elapsed > 1500:
                        raise TimeoutError('Diagnostic exceeded 1500 seconds')
                    time.sleep(2)
            finally:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                stop(d); (job/'broker.drain').touch()
                if b is not None:
                    try: b.wait(timeout=90)
                    except subprocess.TimeoutExpired: stop(b)
                result = dict(driver_exit=d.returncode if d else None, broker_exit=b.returncode if b else None,
                              wall_seconds=time.monotonic()-started,
                              frozen_source_hashes_intact=all(hashlib.sha256((job/k).read_bytes()).hexdigest()==v for k,v in hashes.items()))
                (folder/'execution.json').write_text(json.dumps(result, indent=2)+'\n')
    report = job/'evidence/verification.json'
    return 0 if report.is_file() and json.loads(report.read_text()).get('status') == 'EXECUTED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
