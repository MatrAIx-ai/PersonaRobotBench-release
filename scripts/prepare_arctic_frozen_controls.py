"""Requalify unchanged auxiliary controls using an immutable producer checkout.

Only code provenance paths change in the copied candidate. Scene/assets, source
motion, reset, sensors, motor-plan bytes and original acceptance stay fixed.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys

import arctic_frozen_control_launcher as frozen
from components_runtime import resolve_runtime

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def rebind_code(value, old_root, new_root, changes):
    """Rebase only identical Python/Kit records, never scene/source assets."""
    if isinstance(value, dict):
        if set(value) == {'path', 'bytes', 'sha256'}:
            old = Path(value['path'])
            if old.is_relative_to(old_root):
                if old.suffix not in ('.py', '.kit'):
                    # The copied scene still references its original assets.
                    # Their existing path/hash records remain mandatory.
                    return value
                replacement = frozen.artifact(new_root / old.relative_to(old_root))
                if any(value[k] != replacement[k] for k in ('bytes', 'sha256')):
                    raise ValueError('Candidate producer bytes changed: ' + str(old))
                changes.append({'original': value, 'frozen': replacement})
                return replacement
        return {key: rebind_code(item, old_root, new_root, changes) for key, item in value.items()}
    if isinstance(value, list):
        return [rebind_code(item, old_root, new_root, changes) for item in value]
    return value


def prepare(source_controls, output, original_root):
    import arctic_g1_grasp_run as worker
    from arctic_control_relocation import exact_source
    original_root = Path(original_root).resolve(strict=True)
    if ROOT == original_root:
        raise ValueError('Prepare from the detached frozen checkout')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT).strip():
        raise ValueError('Producer checkout must be clean')
    output = Path(output).absolute()
    output.mkdir(parents=True, exist_ok=False)
    old_refs = read(source_controls)
    old_jobs = {read(Path(row['job']) / 'job.json')['mode']: Path(row['job']) for row in old_refs}
    if len(old_refs) != 3 or set(old_jobs) != {'positive', 'no_action', 'wrong_action'}:
        raise ValueError('Exactly three source control conditions are required')
    prior_job = read(old_jobs['positive'] / 'job.json')
    old_candidate_dir = Path(prior_job['candidate_directory'])
    old_candidate = read(old_candidate_dir / 'g1_candidate.json')
    changes = []
    candidate = rebind_code(copy.deepcopy(old_candidate), original_root, ROOT, changes)
    candidate_dir = output / 'candidate'
    candidate_dir.mkdir()
    shutil.copyfile(old_candidate_dir / old_candidate['scene'], candidate_dir / candidate['scene'])
    save(candidate_dir / 'g1_candidate.json', candidate)
    if frozen.artifact(candidate_dir / candidate['scene'])['sha256'] != old_candidate['scene_sha256']:
        raise ValueError('Scene bytes changed')
    source_proof = exact_source(candidate, ROOT)
    comparisons, jobs = [], {}
    same_fields = ('number', 'mode', 'sensors', 'reset_state', 'motor_plan', 'initial_settle_s',
                   'final_hold_s', 'motor_interpolation', 'clock', 'model_calls_allowed',
                   'source_persona_outcome', 'designed_persona_outcome', 'control_scope',
                   'original_numeric_task_thresholds_changed')
    for mode in ('positive', 'no_action', 'wrong_action'):
        old = read(old_jobs[mode] / 'job.json')
        if old['candidate_spec'] != prior_job['candidate_spec']:
            raise ValueError('Original controls did not use the same candidate')
        plan = None if mode == 'no_action' else Path(old['motor_plan_file']['path'])
        if plan is not None and frozen.artifact(plan) != old['motor_plan_file']:
            raise ValueError('Original explicit plan bytes changed')
        selected = next(name for name, path in old['sensors']['hand_links'].items()
                        if path == old['sensors']['contact_body'])
        opposing = next(name for name, path in old['sensors']['hand_links'].items()
                        if path == old['sensors']['thumb_contact_body'])
        job_dir = output / (mode + '_job')
        fresh = worker.prepare(candidate_dir, job_dir, mode=mode, motor_plan=plan,
                               selected=selected, opposing=opposing,
                               part=old['sensors']['grasp_object_part'])
        equal = {key: old[key] == fresh[key] for key in same_fields}
        if not all(equal.values()):
            raise ValueError('Fresh control condition differs: ' + repr(equal))
        comparisons.append(dict(mode=mode, original_job=frozen.artifact(old_jobs[mode] / 'job.json'),
                                fresh_job=frozen.artifact(job_dir / 'job.json'), unchanged=equal,
                                original_plan=None if plan is None else frozen.artifact(plan),
                                plan_sha256=None if plan is None else frozen.artifact(plan)['sha256']))
        jobs[mode] = str(job_dir)
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    required = {'motion_player/index.json', 'manifests/arctic.json',
                'reports/internal_data_delivery/arctic_artifacts.json',
                'reports/internal_data_delivery/arctic_files.json',
                str(Path(source_proof['target_checker']['path']).relative_to(ROOT))}
    names = sorted({name for name in tracked if name.endswith(('.py', '.kit'))} | required)
    files = {name: frozen.artifact(ROOT / name) for name in names}
    runtime = resolve_runtime(ROOT)
    runtime_files = [frozen.artifact(runtime.python)]
    if runtime.wrapper:
        runtime_files.append(frozen.artifact(runtime.wrapper))
    runtime_files.append(frozen.artifact(runtime.python.parent.parent / 'pyvenv.cfg'))
    manifest = dict(schema_version='arctic.frozen_control_producer/1', producer_root=str(ROOT),
                    original_mutable_root=str(original_root), files=files, runtime=runtime.record(),
                    runtime_files=runtime_files,
                    producer_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    save(output / 'producer_manifest.json', manifest)
    # Prevent accidental edits. Hash verification remains authoritative even for
    # an owner who could deliberately restore write permissions.
    for name in files:
        path = ROOT / name
        path.chmod(path.stat().st_mode & ~0o222)
    package = dict(schema_version='arctic.frozen_control_package/1', status='PREPARED_NOT_EXECUTED',
                   source_controls=frozen.artifact(source_controls), candidate=str(candidate_dir), jobs=jobs,
                   candidate_spec=frozen.artifact(candidate_dir / 'g1_candidate.json'),
                   scene=frozen.artifact(candidate_dir / candidate['scene']),
                   producer_manifest=frozen.artifact(output / 'producer_manifest.json'),
                   original_candidate=frozen.artifact(old_candidate_dir / 'g1_candidate.json'),
                   candidate_code_path_changes=changes, unchanged_scene_sha256=candidate['scene_sha256'],
                   exact_source=source_proof, comparisons=comparisons, model_calls=0,
                   source_persona_outcome='NOT_VALIDATED', original_thresholds_changed=False)
    save(output / 'package.json', package)
    frozen.read_manifest(output / 'producer_manifest.json', package['producer_manifest']['sha256'])
    return package


def verify_package(package_path, expected_sha):
    if frozen.artifact(package_path)['sha256'] != expected_sha:
        raise ValueError('Frozen package bytes changed')
    package = read(package_path)
    if (package.get('schema_version') != 'arctic.frozen_control_package/1'
            or len(package['comparisons']) != 3
            or set(package['jobs']) != {'positive', 'no_action', 'wrong_action'}):
        raise ValueError('Incomplete control package')
    records = [package['source_controls'], package['original_candidate'],
               package['candidate_spec'], package['scene']]
    if Path(package['candidate_spec']['path']) != Path(package['candidate']) / 'g1_candidate.json':
        raise ValueError('Candidate package path changed')
    if Path(package['scene']['path']) != Path(package['candidate']) / 'initial.usda':
        raise ValueError('Scene package path changed')
    modes = set()
    for comparison in package['comparisons']:
        mode = comparison['mode']
        if mode in modes or mode not in package['jobs']:
            raise ValueError('Duplicate/unknown package control')
        modes.add(mode)
        job_path = Path(package['jobs'][mode]) / 'job.json'
        if job_path != Path(comparison['fresh_job']['path']):
            raise ValueError('Package job differs from unchanged-condition proof')
        records.extend([comparison['fresh_job'], comparison['original_job']])
        job = read(job_path)
        if job['mode'] != mode or job['candidate_spec'] != package['candidate_spec']:
            raise ValueError('Prepared job mode/candidate changed')
        if comparison['original_plan'] is not None:
            records.extend([comparison['original_plan'], job['motor_plan_file']])
            if job['motor_plan_file']['sha256'] != comparison['plan_sha256']:
                raise ValueError('Copied motor-plan bytes changed')
        original = read(comparison['original_job']['path'])
        if not comparison['unchanged'] or not all(comparison['unchanged'].values()):
            raise ValueError('Incomplete unchanged-condition proof')
        for field in comparison['unchanged']:
            if original[field] != job[field]:
                raise ValueError('Control condition changed: ' + field)
    for record in records:
        if frozen.artifact(record['path']) != record:
            raise ValueError('Prepared package artifact changed: ' + record['path'])
    frozen.read_manifest(package['producer_manifest']['path'], package['producer_manifest']['sha256'])
    return package


def execute(package_path, expected_sha, *, queue_seconds=3600.):
    package = verify_package(package_path, expected_sha)
    manifest_record = package['producer_manifest']
    manifest = frozen.read_manifest(manifest_record['path'], manifest_record['sha256'])
    if Path(manifest['producer_root']) != ROOT:
        raise ValueError('Execute using the package producer checkout')
    runtime = resolve_runtime(ROOT)
    if runtime.record() != manifest['runtime']:
        raise ValueError('Configured runtime differs from prepared package')
    out = Path(package_path).parent / 'native_controls_run01'
    out.mkdir(exist_ok=False)
    state = dict(status='QUEUED_FRESH_CONTROLS', model_calls=0, attempts=[],
                 package=frozen.artifact(package_path), source_persona_outcome='NOT_VALIDATED')
    save(out / 'dispatch.json', state)
    refs, origins = [], []
    env = runtime.environment(ROOT)
    env['PRB_ARCTIC_REGISTRY_B05'] = '1'
    try:
        for mode in ('positive', 'no_action', 'wrong_action'):
            verify_package(package_path, expected_sha)
            job, episode = Path(package['jobs'][mode]), out / (mode + '_episode')
            guard, origin = out / (mode + '_guard'), out / (mode + '_executed_modules.json')
            child = runtime.command([ROOT / 'scripts/arctic_frozen_control_launcher.py',
                '--manifest', manifest_record['path'], '--manifest-sha256', manifest_record['sha256'],
                '--worker', ROOT / 'scripts/arctic_g1_grasp_run.py', '--job', job, '--out', episode,
                '--origin-receipt', origin, '--wall-seconds', '120'])
            command = [str(runtime.python), str(ROOT / 'scripts/run_v2d_guarded.py'),
                '--out', str(guard), '--timeout', '180', '--queue-timeout', str(queue_seconds),
                '--lock', str(runtime.lock_path), '--cwd', str(ROOT), '--gpu-index', str(runtime.gpu_index),
                '--', *child]
            item = dict(mode=mode, command=command, queued_at=datetime.now(timezone.utc).isoformat())
            state['attempts'].append(item)
            state['status'] = mode.upper() + '_QUEUED_OR_RUNNING'
            save(out / 'dispatch.json', state)
            with (out / (mode + '_dispatch.log')).open('x') as log:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            runtime_report = read(guard / 'guard.json')
            item.update(returncode=result.returncode, guard_status=runtime_report['status'],
                        queue_wait_s=runtime_report.get('queue_wait_s'), active_wall_s=runtime_report.get('wall_s'))
            save(out / 'dispatch.json', state)
            if result.returncode or runtime_report.get('child_exit_code') != 0:
                raise RuntimeError('Native control infrastructure failure: ' + mode)
            frozen.read_manifest(manifest_record['path'], manifest_record['sha256'])
            verify_package(package_path, expected_sha)
            observed = frozen.verify_receipt(manifest, origin, read(job / 'job.json'))
            origins.append(dict(mode=mode, receipt=frozen.artifact(origin), module_count=len(observed['modules'])))
            verification = read(episode / 'verification.json')
            expected = 'PASS' if mode == 'positive' else 'FAIL'
            if (verification['status'] != 'PHYSICAL_CONTROL_COMPLETED'
                    or verification['strict_task_outcome'] != expected
                    or verification['physical_quality']['status'] != expected):
                state['status'] = 'MEASURED_CONTROL_ACCEPTANCE_REJECTED'
                state['rejected_mode'] = mode
                save(out / 'dispatch.json', state)
                return 2
            refs.append(dict(job=str(job), episode=str(episode), guard=str(guard / 'guard.json')))
        from arctic_g1_astra_policy import gate_controls
        result = gate_controls(refs)
        save(out / 'controls_manifest.json', refs)
        save(out / 'physical_gate.json', result)
        save(out / 'executed_producer_proof.json', dict(status='VERIFIED_EXECUTED_FROZEN_PRODUCER',
            producer_manifest=manifest_record, controls=origins, scope='Manifest-pinned repository modules and separately bound runtime'))
        state.update(status='PASS_FRESH_SOURCE_SPECIFIC_CONTROLS', physical_gate=result['status'],
                     executed_producer_proof=frozen.artifact(out / 'executed_producer_proof.json'))
        save(out / 'dispatch.json', state)
        return 0
    except BaseException as exc:
        state.update(status='ERROR', error=type(exc).__name__ + ': ' + str(exc))
        save(out / 'dispatch.json', state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--source-controls', type=Path, required=True)
    prep.add_argument('--out', type=Path, required=True)
    prep.add_argument('--original-mutable-root', type=Path, required=True)
    run = sub.add_parser('run')
    run.add_argument('--package', type=Path, required=True)
    run.add_argument('--package-sha256', required=True)
    run.add_argument('--queue-seconds', type=float, default=3600.)
    args = parser.parse_args()
    if args.command == 'prepare':
        result = prepare(args.source_controls, args.out, args.original_mutable_root)
        print(json.dumps({'status': result['status'], 'package': str(args.out / 'package.json')}))
        return 0
    return execute(args.package, args.package_sha256, queue_seconds=args.queue_seconds)


if __name__ == '__main__':
    raise SystemExit(main())
