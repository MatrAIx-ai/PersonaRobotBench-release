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
    p.add_argument('--clip', type=int, choices=B12_IDS+B13_IDS, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--driver', type=Path, default=ROOT/'scripts/components_signing_generic_v15.py')
    p.add_argument('--checker', type=Path, default=ROOT/'scripts/signing_meal_v14.py')
    p.add_argument('--positive-control', type=Path, required=True)
    p.add_argument('--no-action-control', type=Path, required=True)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--thumb-validation', type=Path, required=True)
    p.add_argument('--arm-validation', type=Path)
    p.add_argument('--semantic-controls', type=Path, required=True)
    a = p.parse_args()
    validation=json.loads(a.thumb_validation.read_text())
    if validation['status']!='PASS':raise ValueError('thumb metrology failed')
    for relative,digest in validation['bindings'].items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=digest:raise ValueError('corrupted metrology evidence')
    contract=json.loads(a.contract.read_text()); gate=json.loads(a.semantic_controls.read_text())
    if a.arm_validation:
        arm_validation=json.loads(a.arm_validation.read_text())
        if arm_validation['status']!='PASS' or arm_validation['module_sha256']!=hashlib.sha256((ROOT/'scripts/signing_arm_kinematics_v6.py').read_bytes()).hexdigest():raise ValueError('missing/stale arm metrology')
        for relative,digest in arm_validation['bindings'].items():
            if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=digest:raise ValueError('corrupted arm metrology evidence')
    if contract.get('public_goal_builder_sha256')!=hashlib.sha256((ROOT/'scripts/signing_public_goal_v4.py').read_bytes()).hexdigest():raise ValueError('public goal builder changed after freeze')
    row = next(r for r in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if r['number']==a.clip)
    if row['action']!=contract['gloss'] or ('TID' if row['dataset']=='autsl' else 'ASL')!=contract['language']:raise ValueError('wrong class/source binding')
    for name,digest in contract.get('implementation_dependencies',{}).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('implementation dependency changed')
    if gate.get('status')!='VALIDATED_SCOPED_CONTROLS':raise ValueError('semantic controls not validated')
    if gate['contract_sha256']!=hashlib.sha256(a.contract.read_bytes()).hexdigest():raise ValueError('stale semantic controls')
    if contract['checker_sha256']!=hashlib.sha256(a.checker.read_bytes()).hexdigest():raise ValueError('checker changed after freeze')
    for relative,digest in {**contract['source_hashes'],**contract['calibration_bindings']}.items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=digest:raise ValueError('source or calibration binding changed')
    implementation = hashlib.sha256(a.driver.read_bytes()).hexdigest()
    if 'move_hand_pose' in a.driver.read_text():
        binding=contract.get('generic_interface_validation')
        if not binding:raise ValueError('Generic Cartesian interface lacks frozen physical calibration')
        calibration_path=ROOT/binding['path']
        if hashlib.sha256(calibration_path.read_bytes()).hexdigest()!=binding['sha256']:raise ValueError('Cartesian calibration changed')
        generic_validation=json.loads(calibration_path.read_text())
        if generic_validation.get('pending'):raise ValueError('Cartesian calibration still has pending acceptance checks')
        if generic_validation['status']!='PASS_CALIBRATED_GENERIC_HAND_ENDPOINTS' or generic_validation['driver_sha256']!=implementation:raise ValueError('Unvalidated Cartesian driver')
        if generic_validation['solver_sha256']!=hashlib.sha256((ROOT/'scripts/signing_cartesian_v15.py').read_bytes()).hexdigest():raise ValueError('Cartesian solver changed')
        for relative,digest in generic_validation['bindings'].items():
            if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=digest:raise ValueError('Cartesian calibration raw binding changed')
    positive = json.loads(a.positive_control.read_text()); negative = json.loads(a.no_action_control.read_text())
    for control in [positive, negative]:
        if control.get('status') != 'EXECUTED' or control.get('implementation_sha256') != implementation:
            raise ValueError('Missing/stale physical control; rerun controls for this implementation')
    c = positive.get('actuation_control', {})
    if c.get('measured_delta_rad', 0) < .1 or c.get('max_joint_error_rad', 1e9) > .2:
        raise ValueError('Physical actuation positive control failed')
    if negative.get('no_action_max_drift_rad', 1e9) > .03:
        raise ValueError('No-action control drift exceeds frozen 0.03 rad limit')
    if implementation!=contract['driver_sha256']:raise ValueError('driver changed after criterion freeze')
    runtime = resolve_runtime(ROOT); environment = runtime.environment(ROOT)
    folder = a.out.resolve(); folder.mkdir(parents=True, exist_ok=False)
    job = folder/'job'; job.mkdir(); scripts = job/'scripts'; scripts.mkdir()
    for source in (ROOT/'scripts').glob('*.py'): shutil.copy2(source, scripts/source.name)
    shutil.copy2(a.driver,scripts/'components_signing_diagnostic.py')
    shutil.copy2(a.contract,job/'semantic_contract.json')
    shutil.copy2(a.thumb_validation,job/'thumb_validation.json')
    if a.arm_validation:shutil.copy2(a.arm_validation,job/'arm_validation.json')
    from signing_public_goal_v4 import public_goal
    (job/'public_goal.json').write_text(json.dumps(public_goal(contract),indent=2))
    for name in ['motion_player', 'manifests', 'persona_robot_bench', 'supply_rack', 'examples']:
        (job/name).symlink_to(os.path.relpath(ROOT/name, job), target_is_directory=True)
    hashes = {str(f.relative_to(job)): hashlib.sha256(f.read_bytes()).hexdigest() for f in scripts.glob('*.py')}
    hashes['public_goal.json']=hashlib.sha256((job/'public_goal.json').read_bytes()).hexdigest()
    hashes['thumb_validation.json']=hashlib.sha256((job/'thumb_validation.json').read_bytes()).hexdigest()
    if a.arm_validation:hashes['arm_validation.json']=hashlib.sha256((job/'arm_validation.json').read_bytes()).hexdigest()
    hashes['semantic_contract.json']=hashlib.sha256((job/'semantic_contract.json').read_bytes()).hexdigest()
    row = next(r for r in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if r['number'] == a.clip)
    driver = runtime.command(['scripts/components_signing_diagnostic.py', '--clip', str(a.clip), '--mode', 'astra',
                              '--assets', 'examples/real_human/signing_humanoid_cohort24/shared/assets',
                              '--out', 'evidence', '--planner-spool', 'spool', '--max-decisions', '2', '--thumb-validation','thumb_validation.json','--public-goal','public_goal.json'])
    if a.arm_validation:driver+=['--arm-validation','arm_validation.json']
    broker = [str(runtime.python), 'scripts/astra_broker.py', '--host', 'local', '--remote-spool', 'spool',
              '--work', 'inference', '--reasoning-effort', 'medium', '--workers', '1',
              '--task-filter', f'v2d_clip{a.clip}_signing_diagnostic', '--prompt-policy', 'v1',
              '--max-requests', '2', '--drain-file', 'broker.drain']
    environment = runtime.environment(job)
    protocol = dict(clip=a.clip, source_sample=row, model='gpt-6-astra', effort='medium', max_model_decisions=2,
                    source_files=hashes, driver_command=driver, broker_command=broker, runtime=runtime.record(),
                    scope=f"Prospective frozen {contract['language']} {contract['gloss']} authored manual-form task ({contract['version']}); full benchmark semantics and source persona separate",
                    owner_acceptance='PENDING_COMPLETED_DIAGNOSTIC', automatic_task_success='NOT_EVALUATED',
                    owner_waiver_explicit=False, semantic_contract_sha256=hashlib.sha256(a.contract.read_bytes()).hexdigest(), semantic_controls_sha256=hashlib.sha256(a.semantic_controls.read_bytes()).hexdigest(),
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
                    if elapsed > 450:
                        raise TimeoutError('Prospective episode exceeded 450 seconds after lock acquisition')
                    state_path=ROOT/'outputs/claims/full_plan_20261022/progress.json'
                    state=json.loads(state_path.read_text());state.update(phase=f'prospective {contract["version"]} Astra Medium',currentID=a.clip,ownedPIDs=[d.pid,b.pid,os.getpid()],heartbeatUTC=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat());tmp=state_path.with_name(state_path.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(state_path)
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
