"""CPU-only, immutable source413 checker-retention view of an existing archive.

The original PARTIAL archive and outcomes remain unchanged. Executed native
sources, static upstream dependencies, and original-config provenance have
distinct evidence scopes. No checker, model, or simulator is executed here.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

NATIVE = "208d70f8efc18366d4c17597027f3c98f14dad71"
FRONTEND = "4ac9b5b787ba0b3f9282fa0449b59d98534d08b2"
SOURCE = "s07/laptop_grab_01"
SCHEMA = "arctic.laptop_checker_retention/1"
REQUIRED_MODULES = {
    "arctic_persona20_laptop_model_worker", "arctic_persona20_laptop_cross_part",
    "arctic_grasp_measurements", "arctic_grasp_quality",
    "arctic_persona20_laptop_model_sensors", "arctic_g1_grasp_sensors",
}
UPSTREAM = (
    "preprocessing/__init__.py", "preprocessing/prepare.py",
    "preprocessing/validation.py", "preprocessing/measurement_reader.py",
    "preprocessing/stable_grasp.py", "rules/__init__.py",
    "rules/test_stable_grasp.py", "task_registry.py", "tools/__init__.py",
    "tools/json_io.py",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def artifact(path):
    p = Path(path).resolve()
    return dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p))


def child(root, relative):
    p = Path(relative)
    require(not p.is_absolute() and p.parts and ".." not in p.parts,
            "Unsafe archive relative path")
    result = Path(root) / p
    require(result.resolve().is_relative_to(Path(root).resolve()), "Archive symlink escape")
    return result


class Capture:
    """Metadata parsing and hashing use the same captured bytes."""
    def __init__(self):
        self.refs = {}

    def read(self, path, expected=None):
        p = Path(path).resolve()
        data = p.read_bytes()
        ref = dict(path=str(p), bytes=len(data), sha256=digest(data))
        if expected is not None:
            require(ref['sha256'] == expected['sha256'] and
                    ref['bytes'] == expected.get('bytes', ref['bytes']), "Bound input changed: " + str(p))
        if str(p) in self.refs:
            require(self.refs[str(p)] == ref, "Input changed between reads")
        self.refs[str(p)] = ref
        return data

    def json(self, path, expected=None):
        return json.loads(self.read(path, expected))

    def recheck(self):
        for ref in self.refs.values():
            require(artifact(ref['path']) == ref, "Bound input changed before publication")


def check_payload(row, archive_root):
    source = Path(row['original_path'])
    stored = child(archive_root, row['archive_relative'])
    require(source.stat().st_size == row['source_bytes'] and sha(source) == row['source_sha256'],
            "Original source bytes changed: " + str(source))
    require(stored.stat().st_size == row['stored_bytes'] and sha(stored) == row['stored_sha256'],
            "Stored archive bytes changed: " + str(stored))


def identity(plan_path, old_path):
    cap = Capture()
    plan_path, old_path = Path(plan_path).resolve(), Path(old_path).resolve()
    plan = cap.json(plan_path)
    require(plan['source'] == 413 and plan['source_id'] == SOURCE and
            plan['producer_commit'] == FRONTEND, "Only exact source413 frontend is admitted")
    launch = cap.json(plan_path.parent / 'launch_receipt.json')
    require(launch['plan'] == cap.refs[str(plan_path)], "Launch does not bind this plan")
    old = cap.json(old_path)
    require(old['schema_version'] == 'v2d-action-archive/1' and old['clip_id'] == 413 and old['status'] == 'PARTIAL' and
            set(old['missing_evidence']) == {'task_checker', 'criteria'} and
            len(old['missing_evidence']) == 2, "Only exact checker/criteria omission may be supplemented")
    run_dir = Path(old['source_run_dir']).resolve()
    require(run_dir.parent == Path(plan['output_root']).resolve() and
            old['code']['commit'] == FRONTEND, "Foreign source run/archive")
    batch = cap.json(run_dir.parent / 'batch.json')
    require(len(batch['runs']) == 1, "Expected one actual source episode")
    entry = batch['runs'][0]
    require(entry['clip_id'] == 413 and Path(entry['run_dir']).resolve() == run_dir and
            Path(entry['archive']['manifest_path']).resolve() == old_path, "Archive is not the original batch archive")
    files = {r['source_relative']: r for r in old['files']}
    require(len(files) == len(old['files']) < 1000 and
            len({r['archive_relative'] for r in old['files']}) == len(files), "Duplicate or oversized archive inventory")
    for name, row in files.items():
        expected_source = run_dir / name
        if name == 'supplemental/runner.log':
            expected_source = run_dir.with_suffix('.log')
        require(Path(row['original_path']).resolve() == expected_source.resolve(), "Foreign archive source path")
        child(old_path.parent, row['archive_relative'])

    def original(name):
        row = files[name]
        return cap.json(row['original_path'], dict(sha256=row['source_sha256'], bytes=row['source_bytes']))

    run = original('run.json')
    require(entry['report_sha256'] == files['run.json']['source_sha256'] and
            run['clip_id'] == 413 and run['status'] == 'COMPLETED' and run['valid_executions'] == 1,
            "Original episode is not one completed valid source413 execution")
    for key in ('task_success', 'persona_success', 'physical_quality', 'valid_executions'):
        require(old[key] == run[key], "Original outcome differs: " + key)
    frozen = original('arctic/frozen_producer.json')
    pins = {x['path']: x for x in plan['inputs']}
    prepared = cap.json(plan['prepared_frozen_receipt'], pins[plan['prepared_frozen_receipt']])
    for key in ('producer_root', 'producer_commit', 'manifest', 'package', 'current_exact_source', 'current_quality_contract_sha256'):
        require(frozen[key] == prepared[key], "Actual native source differs from prelaunch: " + key)
    require(frozen['producer_commit'] == NATIVE, "Foreign native producer")
    manifest = cap.json(frozen['manifest']['path'], frozen['manifest'])
    root = Path(frozen['producer_root']).resolve()
    require(manifest['producer_root'] == str(root) and manifest['producer_commit'] == NATIVE,
            "Native manifest identity differs")
    exact = frozen['current_exact_source']
    require(exact['identity']['number'] == 413 and exact['identity']['sample_id'] == SOURCE and
            exact['identity']['user_id'] == 's07', "Foreign exact source")
    worker = original('arctic/worker_executed_modules.json')
    require(worker['producer_root'] == str(root) and worker['bytecode_policy'] == 'compile_verified_source_bytes_no_pyc' and
            REQUIRED_MODULES <= set(worker['modules']), "Missing actual native checker origins")
    contract = original('arctic/job/contract.json')
    verification = original('arctic/episode/verification.json')
    require(contract['number'] == verification['number'] == 413 and contract['cross_part_laptop_v2'] is True,
            "Foreign or non-cross-part actual contract")
    require(verification['contract']['sha256'] == files['arctic/job/contract.json']['source_sha256'],
            "Verification does not bind original contract")
    require(verification['physical_execution_completed'] is True and
            verification['trace_file'] == 'trace.jsonl.gz' and
            files['arctic/episode/trace.jsonl.gz']['source_sha256'] == verification['trace_sha256'],
            "Missing or foreign original measured trace")
    require(set(verification['checker']) == {'selected', 'opposing'}, "Missing original dual-relation checker")
    for value in verification['checker'].values():
        require(value['bound_config']['sample'] == {'dataset': 'arctic', 'sample_id': SOURCE},
                "Foreign original checker sample")
    sources = {x['path']: x for x in contract['worker_sources']}
    additions = []

    def add(ref, relative, scope, roles, module=None):
        cap.read(ref['path'], ref)
        additions.append(dict(ref=cap.refs[str(Path(ref['path']).resolve())], relative=relative,
                              scope=scope, roles=roles, module=module))

    for module, ref in sorted(worker['modules'].items()):
        relative = str(Path(ref['path']).relative_to(root))
        require(manifest['files'][relative] == ref and
                worker['executed_source_sha256'][module] == ref['sha256'], "Observed module differs from frozen source")
        if ref['path'] in sources:
            require(sources[ref['path']] == ref, "Observed source differs from actual contract")
        add(ref, 'native/' + relative, 'ACTUAL_WORKER_OBSERVED_SOURCE', ['task_checker'], module)
    for relative in UPSTREAM:
        key = 'success_check/' + relative
        ref = manifest['files'][key]
        require(Path(ref['path']).resolve() == root / key, "Foreign upstream dependency")
        add(ref, 'native/' + key, 'FROZEN_STATIC_SUBPROCESS_DEPENDENCY_NOT_PER_MODULE_OBSERVED', ['task_checker'])

    # The original native manifest omitted group JSON. Bind the native Git
    # commit to the independently prelaunch-pinned frontend copy, explicitly.
    frontend_root = Path(plan['producer_root']).resolve()
    groups = sorted((k, v) for k, v in pins.items() if Path(k).is_relative_to(frontend_root / 'success_check/configs/task_group_configs'))
    require(groups, "Missing prelaunch upstream registry configuration closure")
    expected_groups = {str(Path(k).relative_to(frontend_root)) for k, _ in groups}
    actual_groups = {str(p.relative_to(root)) for p in (root / 'success_check/configs/task_group_configs').glob('*/*.json')}
    require(expected_groups == actual_groups, "Native registry configuration inventory differs from prelaunch closure")
    group_proofs = []
    for path, ref in groups:
        relative = str(Path(path).relative_to(frontend_root))
        require(relative.endswith('.json'), "Unexpected group dependency")
        data = cap.read(path, ref)
        native_path = root / relative
        native_data = cap.read(native_path, ref)
        git_data = subprocess.check_output(['git', 'show', NATIVE + ':' + relative], cwd=root)
        require(data == native_data == git_data, "Native Git/config/prelaunch equivalence failed")
        native_ref = cap.refs[str(native_path)]
        add(native_ref, 'native/' + relative, 'STATIC_CONFIG_NATIVE_GIT_AND_PRELAUNCH_FRONTEND_EQUAL_NOT_OBSERVED', ['task_checker'])
        group_proofs.append(dict(native=native_ref, frontend=ref, git_commit=NATIVE, git_path=relative))

    checker_key = 'success_check/configs/task_configs/arctic/' + SOURCE + '.json'
    native_checker = manifest['files'][checker_key]
    for label, ref in [('native_target', native_checker), ('frontend_target', exact['target_checker']), ('original_target', exact['original_checker'])]:
        data = cap.read(ref['path'], ref)
        require(ref['sha256'] == native_checker['sha256'] and
                json.loads(data)['sample'] == {'dataset': 'arctic', 'sample_id': SOURCE}, "Original target checker identity differs")
        add(ref, 'provenance/' + label + '.json', 'ORIGINAL_TARGET_CONFIGURATION_PROVENANCE_NOT_EXECUTED_MODULE', ['task_checker'])
    for name, path in [('producer_manifest.json', frozen['manifest']['path']), ('prelaunch_plan.json', plan_path),
                       ('launch_receipt.json', plan_path.parent / 'launch_receipt.json'),
                       ('original_batch.json', run_dir.parent / 'batch.json'),
                       ('original_archive_manifest.json', old_path)]:
        add(cap.refs[str(Path(path).resolve())], 'provenance/' + name, 'RETENTION_BINDING', ['supporting_evidence'])
    cap.read(__file__)
    add(cap.refs[str(Path(__file__).resolve())], 'provenance/retention_helper.py', 'RETENTION_HELPER_NOT_EPISODE_EXECUTION', ['supporting_evidence'])
    require(len({a['relative'] for a in additions}) == len(additions), "Duplicate retained dependency")
    return cap, old, additions, group_proofs


def retained_row(item):
    ref = item['ref']
    return dict(source_relative='_checker_retention/' + item['relative'], original_path=ref['path'],
                archive_relative='checker_retention/' + item['relative'], source_sha256=ref['sha256'],
                stored_sha256=ref['sha256'], decoded_sha256=ref['sha256'], source_bytes=ref['bytes'],
                stored_bytes=ref['bytes'], decoded_bytes=ref['bytes'], encoding='identity', roles=item['roles'],
                retention_scope=item['scope'], observed_module=item['module'])


def expected_view(cap, old, additions, group_proofs, plan_path, old_path):
    result = copy.deepcopy(old)
    result['files'] += [retained_row(x) for x in additions]
    result['missing_evidence'] = ['criteria']
    result['role_counts'] = dict(collections.Counter(role for row in result['files'] for role in row['roles']))
    result['checker_retention'] = dict(schema=SCHEMA, status='SAME_EPISODE_CHECKER_RETENTION_ONLY',
        original_archive=cap.refs[str(Path(old_path).resolve())], original_archive_status=old['status'],
        original_missing_evidence=old['missing_evidence'], plan=cap.refs[str(Path(plan_path).resolve())],
        original_archive_rewritten=False, original_outcomes_changed=False, new_model_calls=0, new_simulations=0,
        native_static_config_equivalence=group_proofs,
        coverage='Observed native checker modules plus exact frozen upstream subprocess dependency closure; upstream per-module execution origins unavailable; target configuration is provenance only.',
        helper=artifact(__file__))
    return result


def copy_checked(source, target, expected_sha, expected_bytes):
    require(sha(source) == expected_sha and Path(source).stat().st_size == expected_bytes, "Copy source changed")
    target.parent.mkdir(parents=True, exist_ok=True)
    with Path(source).open('rb') as src, target.open('xb') as dst:
        shutil.copyfileobj(src, dst, 1024 * 1024)
    require(sha(target) == sha(source) == expected_sha and target.stat().st_size == expected_bytes,
            "Copy mutation detected")


def verify(view_path, original_archive_path, plan_path):
    view_path, original_archive_path, plan_path = map(lambda p: Path(p).resolve(),
                                                     (view_path, original_archive_path, plan_path))
    cap, old, additions, groups = identity(plan_path, original_archive_path)
    view = cap.json(view_path)
    require(view == expected_view(cap, old, additions, groups, plan_path, original_archive_path),
            "Retention view metadata or coverage changed")
    for row in old['files']:
        check_payload(row, original_archive_path.parent)
    for row in view['files']:
        check_payload(row, view_path.parent)
    index = old['actions_index']
    for base in (original_archive_path.parent, view_path.parent):
        require(sha(child(base, index['path'])) == index['sha256'], "Original action index changed")
    cap.recheck()
    return view_path


def create(plan_path, original_archive_path, out):
    plan_path, original_archive_path, out = map(lambda p: Path(p).resolve(),
                                               (plan_path, original_archive_path, out))
    require(not out.exists(), "Fresh retention output required")
    cap, old, additions, groups = identity(plan_path, original_archive_path)
    require(not out.is_relative_to(original_archive_path.parent) and
            not out.is_relative_to(Path(old['source_run_dir'])), "Output must not mutate an original evidence tree")
    result = expected_view(cap, old, additions, groups, plan_path, original_archive_path)
    for row in old['files']:
        check_payload(row, original_archive_path.parent)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=out.name + '.incomplete-', dir=out.parent))
    try:
        for row in old['files']:
            copy_checked(child(original_archive_path.parent, row['archive_relative']),
                         child(temporary, row['archive_relative']), row['stored_sha256'], row['stored_bytes'])
        for item in additions:
            row = retained_row(item)
            copy_checked(row['original_path'], child(temporary, row['archive_relative']), row['stored_sha256'], row['stored_bytes'])
        index = old['actions_index']
        original_index = child(original_archive_path.parent, index['path'])
        copy_checked(original_index, child(temporary, index['path']), index['sha256'], original_index.stat().st_size)
        cap.recheck()
        for row in old['files']:
            check_payload(row, original_archive_path.parent)
        (temporary / 'manifest.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        verify(temporary / 'manifest.json', original_archive_path, plan_path)
        require(not out.exists(), "Output appeared during retention")
        temporary.rename(out)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return out / 'manifest.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--verify', type=Path)
    args = parser.parse_args()
    require(bool(args.out) != bool(args.verify), 'Choose --out or --verify')
    result = verify(args.verify, args.archive, args.plan) if args.verify else create(args.plan, args.archive, args.out)
    print(json.dumps(dict(manifest=artifact(result), new_model_calls=0, new_simulations=0)))
