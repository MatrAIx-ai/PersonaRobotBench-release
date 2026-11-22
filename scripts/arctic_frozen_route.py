"""Admit a requalified immutable ARCTIC producer through the unified G1 route.

The approved producer supplies preparation, mechanics, inference and auditing.
This adapter verifies its control package and compiles its exact pinned Python
source bytes. It does not change task, source, motor or quality semantics.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
SOURCE465_PRODUCER = '4196ca44e0a329935a20fb0a82bc4921ea14c7e7'
SOURCE456_PRODUCER = 'a35948706879cfa77cb1a84f21e59893080fdba0'
SOURCE410_PRIMARY_PRODUCER = '55de25c5edc05cde9b60f78aaa1f2e42e42eb3d4'
SOURCE457_PRODUCER = 'f10b41e686ef7c881c5c7d0f1e0dd4eff6dc02ad'
APPROVED_PRODUCERS = {'7f480c76f7526619d221099c127073e2f71b6567', SOURCE465_PRODUCER, SOURCE456_PRODUCER, SOURCE457_PRODUCER, SOURCE410_PRIMARY_PRODUCER}
MODULES = {'worker': 'arctic_g1_astra_run', 'broker': 'astra_broker', 'audit': 'audit_arctic_g1_astra'}


def producer_source_scope(manifest, number=None):
    """Each additional producer is admitted only for its exact new source.

    Selecting that source's qualified frozen package is the explicit registry
    opt-in. Previously qualified producers and their registries are unchanged.
    Never mutate an already imported registry to add a row retrospectively.
    """
    scoped = {SOURCE465_PRODUCER: (465, 'PRB_ARCTIC_REGISTRY_SOURCE465'),
              SOURCE456_PRODUCER: (456, 'PRB_ARCTIC_REGISTRY_SOURCE456'),
              SOURCE457_PRODUCER: (457, 'PRB_ARCTIC_REGISTRY_SOURCE457'),
              SOURCE410_PRIMARY_PRODUCER: (410, 'PRB_ARCTIC_REGISTRY_PRIMARY410')}
    scope = scoped.get(manifest['producer_commit'])
    if scope is None:
        return {}
    exact, flag = scope
    if number is not None and number != exact:
        raise ValueError(f'Source{exact} producer cannot replace another source producer')
    loaded = sys.modules.get('arctic_grab_registry')
    if loaded is not None and exact not in loaded.SUPPORTED:
        raise ValueError(f'Source{exact} registry opt-in requires a fresh interpreter')
    if exact == 410 and loaded is not None and 410 not in getattr(loaded, 'PRIMARY_OBJECT_IDS', ()):
        raise ValueError('Primary source410 registry opt-in requires a fresh interpreter')
    return {flag: '1'}


def artifact(path):
    path = Path(path).resolve(strict=True)
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def read(path):
    return json.loads(Path(path).read_text())


def checked(record):
    if artifact(record['path']) != record:
        raise ValueError('Frozen route artifact changed: ' + record['path'])


def verify_producer(manifest_path, expected_sha):
    if artifact(manifest_path)['sha256'] != expected_sha:
        raise ValueError('Frozen producer manifest changed')
    manifest = read(manifest_path)
    root = Path(manifest['producer_root']).resolve(strict=True)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    if revision not in APPROVED_PRODUCERS or revision != manifest['producer_commit']:
        raise ValueError('Producer revision has not been admitted for this route')
    if subprocess.run(['git', 'diff', 'HEAD', '--quiet'], cwd=root).returncode:
        raise ValueError('Approved producer checkout has changed')
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().split('\0')
    required = {name for name in tracked if name.endswith(('.py', '.kit'))}
    if not required.issubset(manifest['files']):
        raise ValueError('Producer manifest omits tracked Python/Kit code')
    # This small bootstrap is itself part of the approved Git revision. Do not
    # use an import loader that might execute an unverified timestamp-valid pyc.
    path = root / 'scripts/arctic_frozen_control_launcher.py'
    record = manifest['files']['scripts/arctic_frozen_control_launcher.py']
    checked(record)
    if record['path'] != str(path):
        raise ValueError('Frozen bootstrap origin differs')
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != record['sha256']:
        raise ValueError('Frozen bootstrap changed before compilation')
    helper = types.ModuleType('_verified_arctic_frozen_bootstrap')
    helper.__file__ = str(path)
    exec(compile(source, str(path), 'exec', dont_inherit=True), helper.__dict__)
    helper.read_manifest(manifest_path, expected_sha)
    return manifest, helper


def verify_origins(manifest, helper, path, *, required):
    receipt = read(path)
    if (receipt.get('producer_root') != manifest['producer_root']
            or receipt.get('bytecode_policy') != 'compile_verified_source_bytes_no_pyc'
            or not set(required).issubset(receipt.get('modules', {}))
            or set(receipt.get('executed_source_sha256', {})) != set(receipt.get('modules', {}))):
        raise ValueError('Frozen route executed-source receipt is incomplete')
    names = helper.module_paths(manifest)
    root = Path(manifest['producer_root'])
    for name, record in receipt['modules'].items():
        if (name not in names or helper.artifact(names[name]) != record
                or manifest['files'][str(names[name].relative_to(root))] != record
                or receipt['executed_source_sha256'][name] != record['sha256']):
            raise ValueError('Actual executed module differs from approved producer')
    return receipt


def select(prepared, controls, runtime, current_root=ROOT):
    """Return None for legacy controls; an identified frozen package must pass."""
    controls = Path(controls).resolve()
    package_path = controls.parent.parent / 'package.json'
    if not package_path.is_file():
        return None
    package = read(package_path)
    if package.get('schema_version') != 'arctic.frozen_control_package/1':
        return None
    manifest_record = package['producer_manifest']
    manifest, helper = verify_producer(manifest_record['path'], manifest_record['sha256'])
    if runtime.record() != manifest['runtime']:
        raise ValueError('Selected runtime differs from requalified controls')
    if Path(package['candidate']).resolve() != Path(prepared).resolve():
        raise ValueError('Frozen package belongs to another prepared scene')
    dispatch = read(controls.parent / 'dispatch.json')
    if dispatch.get('status') != 'PASS_FRESH_SOURCE_SPECIFIC_CONTROLS':
        raise ValueError('Fresh immutable control sequence has not passed')
    if dispatch['package'] != artifact(package_path):
        raise ValueError('Control execution binds another package')
    checked(dispatch['executed_producer_proof'])
    proof = read(dispatch['executed_producer_proof']['path'])
    if (proof.get('status') != 'VERIFIED_EXECUTED_FROZEN_PRODUCER'
            or proof.get('producer_manifest') != manifest_record
            or len(proof['controls']) != 3
            or {row['mode'] for row in proof['controls']} != {'positive', 'no_action', 'wrong_action'}):
        raise ValueError('Fresh controls lack complete executed-producer proof')
    rows = read(controls)
    if len(rows) != 3:
        raise ValueError('Three fresh control references are required')
    sys.path.insert(0, str(Path(current_root) / 'scripts'))
    from arctic_grasp_quality import quality_contract_sha256
    current_quality = quality_contract_sha256()
    expected = {row['mode']: row for row in package['comparisons']}
    observed = set()
    for row in rows:
        job = read(Path(row['job']) / 'job.json')
        mode = job['mode']
        if mode in observed or mode not in expected or str(Path(row['job']).resolve()) != package['jobs'][mode]:
            raise ValueError('Frozen control mode/job differs')
        observed.add(mode)
        if expected[mode]['fresh_job'] != artifact(Path(row['job']) / 'job.json'):
            raise ValueError('Control differs from unchanged-condition proof')
        origin = next(item['receipt'] for item in proof['controls'] if item['mode'] == mode)
        checked(origin)
        helper.verify_receipt(manifest, origin['path'], job)
        result = read(Path(row['episode']) / 'verification.json')
        if result.get('physical_quality', {}).get('contract_sha256') != current_quality:
            raise ValueError('Current physical-quality criteria differ from the requalified controls')
        guard = read(row['guard']); command = guard['command']
        for flag, value in (('--manifest', manifest_record['path']), ('--manifest-sha256', manifest_record['sha256']),
                            ('--origin-receipt', origin['path']), ('--worker', str(Path(manifest['producer_root'])/'scripts/arctic_g1_grasp_run.py'))):
            if command.count(flag) != 1 or command[command.index(flag)+1] != value:
                raise ValueError('Guard does not bind the verified frozen invocation')
    # Current source identity and checker bytes remain authoritative; mutable
    # planner implementation paths are deliberately absent from this check.
    sys.path.insert(0, str(Path(current_root) / 'scripts'))
    candidate = read(Path(prepared) / 'g1_candidate.json')
    os.environ.update(producer_source_scope(manifest, candidate['number']))
    from arctic_control_relocation import exact_source
    exact = exact_source(candidate, Path(current_root))
    return dict(schema_version='arctic.unified_frozen_producer/1', producer_root=manifest['producer_root'],
                producer_commit=manifest['producer_commit'], manifest=manifest_record,
                package=artifact(package_path), controls_manifest=artifact(controls),
                executed_producer_proof=dispatch['executed_producer_proof'],
                current_exact_source=exact, current_quality_contract_sha256=current_quality,
                adapter=artifact(__file__))


def command(runtime, selection, role, receipt, arguments, *, wrapped):
    if role not in MODULES:
        raise ValueError('Unknown frozen producer role')
    args = [Path(__file__).resolve(), '--manifest', selection['manifest']['path'],
            '--manifest-sha256', selection['manifest']['sha256'], '--role', role,
            '--origin-receipt', receipt, '--', *arguments]
    return runtime.command(args) if wrapped else [str(runtime.python), *map(str, args)]


def verify_job_origins(selection, receipt, role, job=None):
    manifest, helper = verify_producer(selection['manifest']['path'], selection['manifest']['sha256'])
    result = verify_origins(manifest, helper, receipt, required=[MODULES[role]])
    if job is not None:
        helper.verify_receipt(manifest, receipt, read(Path(job) / 'contract.json'))
    checked(selection['adapter'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--role', choices=MODULES, required=True)
    parser.add_argument('--origin-receipt', type=Path, required=True)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    manifest, helper = verify_producer(args.manifest, args.manifest_sha256)
    root = Path(manifest['producer_root'])
    if (str(Path(sys.executable).absolute()) != manifest['runtime']['python']
            or artifact(sys.executable) != manifest['runtime_files'][0]):
        raise ValueError('Interpreter differs from the requalified runtime')
    excluded = [ROOT, Path(manifest['original_mutable_root'])]
    sys.path[:] = [str(root/'scripts'), str(root), *[path for path in sys.path if path
        and not any(Path(path).resolve().is_relative_to(folder) for folder in excluded)]]
    recorder = helper.OriginRecorder(manifest, args.origin_receipt)
    helper.reject_preloaded(recorder)
    sys.meta_path.insert(0, helper.OriginFinder(recorder))
    # Match the declared selector in the approved control preparer/dispatcher.
    os.environ['PRB_ARCTIC_REGISTRY_B05'] = '1'
    os.environ.update(producer_source_scope(manifest))
    module = importlib.import_module(MODULES[args.role])
    arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    sys.argv = [str(root/'scripts'/(MODULES[args.role]+'.py')), *arguments]
    result = module.main()
    verify_origins(manifest, helper, args.origin_receipt, required=[MODULES[args.role]])
    return result


if __name__ == '__main__':
    raise SystemExit(main())
