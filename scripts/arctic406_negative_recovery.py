"""Complete only the two unqualified roles of frozen source406 controls10.

Original positive and the zero-trace SDK startup ERROR remain immutable. This
supervisor never changes native commands or retries a scored control.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import types
from datetime import datetime, timezone

PACKAGE_SHA = '4360a1e57a9152d08e32b6a28c2b27b30b06591ee9a7cdc3be7441c7644d65c3'
ROLES = ('no_action', 'wrong_action')


def artifact(path):
    path = Path(path).resolve(strict=True)
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def read(path): return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def terminal_guard(guard, healthy=True):
    if (guard.get('status') != 'exited' or guard.get('stop_reason') is not None
            or guard.get('cleanup', {}).get('remaining') or guard.get('cleanup_errors')):
        raise ValueError('Control guard is active or cleanup is incomplete')
    if healthy and guard.get('child_exit_code') != 0:
        raise ValueError('Unhealthy control guard cannot qualify')


def no_concurrency(guards):
    intervals = sorted((x['admitted_at_utc'], x['finished_at_utc']) for x in guards)
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError('Native guard intervals overlap')


def validate_prior(package, prior):
    if read(package)['candidate_spec']['path'] != str(Path(package).parent / 'candidate/g1_candidate.json'):
        raise ValueError('Unexpected frozen package view')
    pos = read(prior / 'positive_episode/verification.json')
    gpos = read(prior / 'positive_guard/guard.json')
    gbad = read(prior / 'no_action_guard/guard.json')
    terminal_guard(gpos)
    terminal_guard(gbad, False)
    if (pos['number'] != 406 or pos['mode'] != 'positive' or pos['model_calls'] != 0
            or pos['strict_task_outcome'] != 'PASS' or pos['physical_quality']['status'] != 'PASS'
            or pos['physical_execution_completed'] is not True
            or pos['trace_frames'] != 1200 or pos['physical_step_callback_count'] != 4800):
        raise ValueError('Original full positive is not accepted')
    if gbad['child_exit_code'] != -6:
        raise ValueError('Recovery is limited to the declared SDK startup abort')
    failed = prior / 'no_action_episode'
    if sorted(p.name for p in failed.iterdir()) != ['execution_started.json']:
        raise ValueError('Failed attempt has unexpected or scored evidence')
    log = (prior / 'no_action_guard/physics.log').read_text()
    if 'gilstate_tss_set: failed to set current tstate (TSS)' not in log or 'get_dof_limits' not in log:
        raise ValueError('Unrecognized startup failure')
    if read(prior / 'dispatch.json')['status'] != 'ERROR':
        raise ValueError('Original ERROR must be retained')
    no_concurrency([gpos, gbad])
    return gpos, gbad


def load_producer(package, receipts):
    obj = read(package)
    record = obj['producer_manifest']
    if artifact(record['path']) != record: raise ValueError('Producer manifest drift')
    manifest = read(record['path'])
    root = Path(manifest['producer_root'])
    srcpath = root / 'scripts/arctic_frozen_control_launcher.py'
    data = srcpath.read_bytes()
    if artifact(srcpath) != manifest['files']['scripts/arctic_frozen_control_launcher.py']:
        raise ValueError('Frozen launcher source drift')
    frozen = types.ModuleType('_recovery_verified_frozen'); frozen.__file__ = str(srcpath)
    exec(compile(data, str(srcpath), 'exec', dont_inherit=True), frozen.__dict__)
    manifest = frozen.read_manifest(record['path'], record['sha256'])
    sys.path[:0] = [str(root / 'scripts'), str(root)]
    recorder = frozen.OriginRecorder(manifest, receipts)
    frozen.reject_preloaded(recorder)
    sys.meta_path.insert(0, frozen.OriginFinder(recorder))
    prep = importlib.import_module('prepare_arctic_frozen_controls')
    runtime = importlib.import_module('components_runtime').resolve_runtime(root)
    if runtime.record() != manifest['runtime']: raise ValueError('Runtime changed')
    prep.verify_package(package, PACKAGE_SHA)
    return frozen, prep, runtime, manifest, root


def prepare(package, out, peer_guard):
    package, out = Path(package).resolve(strict=True), Path(out).absolute()
    if artifact(package)['sha256'] != PACKAGE_SHA: raise ValueError('Not exact controls10')
    prior = package.parent / 'native_controls_run01'
    guards = list(validate_prior(package, prior))
    peer = read(peer_guard); terminal_guard(peer); guards.append(peer); no_concurrency(guards)
    out.mkdir(parents=True, exist_ok=False)
    frozen, prep, runtime, manifest, root = load_producer(package, out / 'prepare_modules.json')
    paths = [package, Path(__file__), Path(peer_guard), prior / 'dispatch.json',
             prior / 'positive_episode/verification.json', prior / 'positive_episode/trace.jsonl.gz',
             prior / 'positive_episode/cleanup.json', prior / 'positive_executed_modules.json',
             prior / 'positive_guard/guard.json', prior / 'no_action_guard/guard.json',
             prior / 'no_action_guard/physics.log', prior / 'no_action_episode/execution_started.json']
    plan = dict(schema='arctic406.remaining_negative_recovery/1', status='PREPARED_NOT_EXECUTED',
        package=artifact(package), script=artifact(__file__), roles=list(ROLES), original_prior=str(prior),
        unchanged_inputs=[artifact(p) for p in paths], producer_manifest=read(package)['producer_manifest'],
        host=dict(node=platform.node(), machine=platform.machine(), kernel=platform.release(),
                  boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip()),
        prior_native_intervals=[{k:g[k] for k in ('admitted_at_utc','finished_at_utc','child_exit_code')} for g in guards],
        source=406, model_calls=0, native_engine='Unchanged CPU PhysX worker; GPU index0 runtime/lock retained',
        limits=dict(active_s=180, queue_s=3600, native_worker_s=120),
        startup_error=dict(classification='SDK_STARTUP_ERROR_NOT_NEGATIVE_ACCEPTANCE',
            recorded_physics_samples=0, evidence='Only execution_started.json; abort at get_dof_limits before stepping',
            cause='Fatal CPython TSS allocation; root cause not established. CUDA warnings also present in successful positive.'),
        positive_reexecution_allowed=False, scored_control_retry_allowed=False, actor_launch_allowed=False,
        hardware_scope='Same host boot and bound runtime; prior native guards did not record a hardware serial number')
    save(out / 'plan.json', plan)
    return plan


def execute(plan_path, expected_sha):
    plan_path = Path(plan_path).resolve(strict=True)
    if artifact(plan_path)['sha256'] != expected_sha: raise ValueError('Plan hash drift')
    plan = read(plan_path)
    if plan['roles'] != list(ROLES) or plan['source'] != 406 or plan['model_calls'] != 0:
        raise ValueError('Role/source expansion forbidden')
    for record in plan['unchanged_inputs']:
        if artifact(record['path']) != record: raise ValueError('Recovery input drift')
    if artifact(__file__) != plan['script']: raise ValueError('Supervisor changed')
    if platform.node() != plan['host']['node'] or Path('/proc/sys/kernel/random/boot_id').read_text().strip() != plan['host']['boot_id']:
        raise ValueError('Host/boot differs from prepared recovery')
    out = plan_path.parent / 'native_run01'; out.mkdir(exist_ok=False)
    package_path = Path(plan['package']['path']); package = read(package_path)
    prior = Path(plan['original_prior']); validate_prior(package_path, prior)
    frozen, prep, runtime, manifest, root = load_producer(package_path, out / 'supervisor_modules.json')
    env = runtime.environment(root); env['PRB_ARCTIC_REGISTRY_B05'] = '1'
    refs = [dict(job=package['jobs']['positive'], episode=str(prior / 'positive_episode'), guard=str(prior / 'positive_guard/guard.json'))]
    origins = [dict(mode='positive', receipt=artifact(prior / 'positive_executed_modules.json'))]
    frozen.verify_receipt(manifest, origins[0]['receipt']['path'], read(Path(package['jobs']['positive']) / 'job.json'))
    state = dict(status='RECOVERY_STARTED', plan=artifact(plan_path), model_calls=0, attempts=[], retained_original_error=artifact(prior / 'dispatch.json'))
    save(out / 'dispatch.json', state)
    try:
        for mode in ROLES:
            prep.verify_package(package_path, PACKAGE_SHA)
            job = Path(package['jobs'][mode]); episode = out / (mode + '_episode')
            guard = out / (mode + '_guard'); origin = out / (mode + '_executed_modules.json')
            mr = package['producer_manifest']
            child = runtime.command([root / 'scripts/arctic_frozen_control_launcher.py', '--manifest', mr['path'],
                '--manifest-sha256', mr['sha256'], '--worker', root / 'scripts/arctic_g1_grasp_run.py',
                '--job', job, '--out', episode, '--origin-receipt', origin, '--wall-seconds', '120'])
            command = [str(runtime.python), str(root / 'scripts/run_v2d_guarded.py'), '--out', str(guard),
                '--timeout', '180', '--queue-timeout', '3600', '--lock', str(runtime.lock_path),
                '--cwd', str(root), '--gpu-index', str(runtime.gpu_index), '--', *child]
            item = dict(mode=mode, command=command, queued_at=datetime.now(timezone.utc).isoformat())
            state['attempts'].append(item); state['status'] = mode.upper() + '_QUEUED_OR_RUNNING'; save(out / 'dispatch.json', state)
            with (out / (mode + '_dispatch.log')).open('x') as log:
                result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            g = read(guard / 'guard.json'); item.update(returncode=result.returncode, guard=artifact(guard / 'guard.json'))
            save(out / 'dispatch.json', state)
            terminal_guard(g)
            if result.returncode: raise RuntimeError('Native infrastructure failure: ' + mode)
            prep.verify_package(package_path, PACKAGE_SHA)
            frozen.verify_receipt(manifest, origin, read(job / 'job.json'))
            report = read(episode / 'verification.json')
            if report['status'] != 'PHYSICAL_CONTROL_COMPLETED' or report['strict_task_outcome'] != 'FAIL' or report['physical_quality']['status'] != 'FAIL':
                raise RuntimeError('Negative measured acceptance rejected: ' + mode)
            refs.append(dict(job=str(job), episode=str(episode), guard=str(guard / 'guard.json')))
            origins.append(dict(mode=mode, receipt=artifact(origin)))
        # Original source-specific gate replays all actual traces and compares original reported checks.
        from arctic_g1_astra_policy import gate_controls
        gate = gate_controls(refs)
        prep.verify_package(package_path, PACKAGE_SHA)
        for record in plan['unchanged_inputs']:
            if artifact(record['path']) != record: raise ValueError('Retained original changed during recovery')
        save(out / 'controls_manifest.json', refs); save(out / 'physical_gate.json', gate)
        save(out / 'executed_producer_proof.json', dict(status='VERIFIED_EXECUTED_FROZEN_PRODUCER',
            producer_manifest=package['producer_manifest'], controls=origins,
            source=406, model_calls=0, merged_attempts=True, original_error=plan['startup_error'],
            original_error_artifact=artifact(prior / 'dispatch.json'), unchanged_package=artifact(package_path),
            scope='Original positive plus exactly two fresh negatives; no startup abort counted as a negative'))
        state.update(status='PASS_SOURCE_SPECIFIC_CONTROLS_RECOVERED', physical_gate=artifact(out / 'physical_gate.json'),
                     controls_manifest=artifact(out / 'controls_manifest.json'))
        save(out / 'dispatch.json', state)
        return 0
    except BaseException as exc:
        state.update(status='ERROR', error=type(exc).__name__ + ': ' + str(exc)); save(out / 'dispatch.json', state)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='mode',required=True)
    q=sub.add_parser('prepare'); q.add_argument('--package',type=Path,required=True); q.add_argument('--out',type=Path,required=True); q.add_argument('--peer-guard',type=Path,required=True)
    q=sub.add_parser('run'); q.add_argument('--plan',type=Path,required=True); q.add_argument('--plan-sha256',required=True)
    a=p.parse_args()
    if a.mode=='prepare': prepare(a.package,a.out,a.peer_guard); return 0
    return execute(a.plan,a.plan_sha256)

if __name__=='__main__': raise SystemExit(main())
