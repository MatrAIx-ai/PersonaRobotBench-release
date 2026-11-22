"""Compile an explicit model snapshot and unchanged qualified native modules.

Each module has one allowed origin and source hash. Model-only additions may not
replace native physics/reset/sensors/scoring. The receipt concerns executed bytes,
not inference counts; model usage is proved separately by broker receipts.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib
import importlib.abc
import importlib.util
import json
from pathlib import Path, PurePosixPath
import sys
import types

NEW = {'arctic_g1_cycle_policy', 'arctic_g1_cycle_motor', 'arctic_g1_cycle_session',
       'arctic_g1_cycle_qualification', 'arctic_g1_cycle_job', 'arctic_g1_cycle_loader',
       'arctic_g1_cycle_run', 'arctic_g1_cycle_episode', 'audit_arctic_g1_cycle'}
SUPPORT = {'astra_broker', 'astra_provider', 'astra_process', 'astra_prompt',
           'astra_capabilities', 'v2d_autonomous_policy', 'v2d_contact_astra_policy',
           'v2d_profile_handoff', 'audit_arctic_inference', 'audit_autonomous_astra'}
CONTEXT = None
DIRECT_FILES = {'persona_robot_bench/external_controller.py'}


def artifact(path):
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def checked(record):
    if artifact(record['path']) != record:
        raise ValueError('Frozen source/runtime input changed: ' + record['path'])
    return record


def compiled(record, name):
    checked(record)
    raw = Path(record['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record['sha256']:
        raise ValueError('Source changed before exact compilation')
    module = types.ModuleType(name)
    module.__file__ = record['path']
    module.__package__ = ''
    sys.modules[name] = module
    exec(compile(raw, record['path'], 'exec', dont_inherit=True), module.__dict__)
    return module


def source_map(manifest, contract):
    result = {}
    root = Path(manifest['producer_root']).resolve(strict=True)
    for relative, record in manifest['files'].items():
        if not relative.endswith('.py'):
            continue
        path = PurePosixPath(relative)
        if path.is_absolute() or '..' in path.parts or Path(record['path']) != root / relative:
            raise ValueError('Native module path escapes its qualified producer')
        parts = list(path.with_suffix('').parts)
        if parts[-1] == '__init__':
            parts.pop()
        if parts:
            result['.'.join(parts)] = record
            if parts[0] == 'scripts' and len(parts) > 1:
                result['.'.join(parts[1:])] = record
    expected = {'scripts/' + name + '.py' for name in NEW | SUPPORT} | DIRECT_FILES
    if set(contract['model_sources']) != expected:
        raise ValueError('Unreviewed model source override inventory')
    for relative, record in contract['model_sources'].items():
        if relative in DIRECT_FILES:
            if any(record[key] != manifest['files'][relative][key] for key in ('bytes','sha256')):
                raise ValueError('Direct validator differs from qualified native source')
            continue
        name = PurePosixPath(relative).stem
        if name in NEW and name in result:
            raise ValueError('New model module would replace qualified native producer')
        for key in (name, 'scripts.' + name):
            result[key] = record
    return result


class Recorder:
    def __init__(self, sources, receipt, contract):
        self.sources = sources
        self.receipt = Path(receipt)
        if self.receipt.exists():
            raise FileExistsError(self.receipt)
        self.receipt.parent.mkdir(parents=True, exist_ok=True)
        self.data = dict(schema_version='arctic.authored402_model_executed_origins/1',
            contract=contract, modules={}, executed_source_sha256={},
            direct_executed_files={},
            bytecode_policy='compile_verified_source_bytes_no_pyc',
            model_usage='NOT_INSPECTED_BY_IMPORT_RECEIPT', source_use_outcome='NOT_VALIDATED')

    def record(self, name, source):
        expected = checked(self.sources[name])
        if hashlib.sha256(source).hexdigest() != expected['sha256']:
            raise ImportError('Executed model/native bytes differ: ' + name)
        self.data['modules'][name] = expected
        self.data['executed_source_sha256'][name] = expected['sha256']
        temporary = self.receipt.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.data, indent=2) + '\n')
        temporary.replace(self.receipt)

    def direct_exec(self, code, records):
        """Observe direct spec-loader execution without replacing its behavior.

        The broker deliberately imports this one helper by file path. Normal
        meta-path import hooks cannot see it. The Python exec audit event does,
        and the actual code object must equal compilation of the checked bytes.
        """
        record = records.get(code.co_filename)
        if record is None:
            return
        checked(record)
        source = Path(record['path']).read_bytes()
        if hashlib.sha256(source).hexdigest()!=record['sha256'] or code != compile(source,record['path'],'exec',dont_inherit=True):
            raise ImportError('Direct broker validator code differs from verified source')
        self.data['direct_executed_files'][record['path']] = dict(artifact=record,
            executed_source_sha256=record['sha256'],code_object_matches_verified_source=True)
        temporary=self.receipt.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.data,indent=2)+'\n');temporary.replace(self.receipt)


class Loader(importlib.abc.Loader):
    def __init__(self, recorder, name):
        self.recorder, self.name = recorder, name

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        record = checked(self.recorder.sources[self.name])
        if Path(module.__file__).resolve() != Path(record['path']):
            raise ImportError('Wrong bound module origin')
        source = Path(record['path']).read_bytes()
        if hashlib.sha256(source).hexdigest() != record['sha256']:
            raise ImportError('Module changed before exact compilation')
        exec(compile(source, record['path'], 'exec', dont_inherit=True), module.__dict__)
        self.recorder.record(self.name, source)


class Finder(importlib.abc.MetaPathFinder):
    def __init__(self, recorder):
        self.recorder = recorder

    def find_spec(self, fullname, path=None, target=None):
        record = self.recorder.sources.get(fullname)
        if record is None:
            return None
        return importlib.util.spec_from_file_location(fullname, record['path'],
            loader=Loader(self.recorder, fullname),
            submodule_search_locations=[str(Path(record['path']).parent)]
            if Path(record['path']).name == '__init__.py' else None)


def configure(job, expected_sha, receipt, role):
    global CONTEXT
    if CONTEXT is not None:
        raise ValueError('Frozen loader may be configured only once')
    job = Path(job).resolve(strict=True)
    contract_record = artifact(job / 'contract.json')
    if contract_record['sha256'] != expected_sha:
        raise ValueError('Explicit model contract hash changed')
    contract = json.loads((job / 'contract.json').read_text())
    if contract['schema_version'] != 'arctic.full_g1_authored402_model_job/1':
        raise ValueError('Only separate authored402 model contracts are supported')
    if artifact(__file__) != contract['model_sources']['scripts/arctic_g1_cycle_loader.py']:
        raise ValueError('Run the loader from this job immutable source snapshot')
    checked(contract['native_manifest'])
    manifest = json.loads(Path(contract['native_manifest']['path']).read_text())
    helper = compiled(manifest['files']['scripts/arctic_frozen_control_launcher.py'], '_cycle_native_closure_verifier')
    helper.read_manifest(contract['native_manifest']['path'], contract['native_manifest']['sha256'])
    for relative, record in contract['model_sources'].items():
        if Path(record['path']) != job / 'source_snapshot' / relative:
            raise ValueError('Model source snapshot escaped its job')
        checked(record)
    if contract['runtime'] != manifest['runtime'] or contract['runtime_files'] != manifest['runtime_files']:
        raise ValueError('Qualified runtime differs')
    if (str(Path(sys.executable).absolute()) != contract['runtime']['python']
            or artifact(sys.executable) != contract['runtime_files'][0]):
        raise ValueError('Explicit native402 dynamic interpreter required')
    sources = source_map(manifest, contract)
    if any(name in sources for name in sys.modules):
        raise ImportError('Preloaded repository module lacks executed-byte proof')
    # All repository modules below are supplied by the finder. Remove mutable
    # checkout paths so an undeclared helper cannot silently enter from it.
    mutable = Path(contract['original_mutable_root']).resolve()
    native_root = Path(manifest['producer_root']).resolve()
    sys.path[:] = [str(native_root / 'scripts'), str(native_root),
        *[p for p in sys.path if p and not Path(p).resolve().is_relative_to(mutable)
          and not Path(p).resolve().is_relative_to(job / 'source_snapshot')]]
    recorder = Recorder(sources, receipt, contract_record)
    if role in ('worker', 'broker') and Path(receipt).resolve() != job / 'executed_modules' / (role + '.json'):
        raise ValueError('Worker/broker receipt must use its frozen job role path')
    recorder.data.update(role=role, entrypoint=artifact(__file__),
        executable=artifact(sys.executable), executable_argument=str(Path(sys.executable).absolute()),
        argv=list(sys.argv), cwd=str(Path.cwd()))
    sys.meta_path.insert(0, Finder(recorder))
    # This verified script is also the importable context holder. Ordinary
    # imports have CONTEXT=None and cannot admit a native model worker.
    sys.modules['arctic_g1_cycle_loader'] = sys.modules[__name__]
    recorder.record('arctic_g1_cycle_loader', Path(__file__).read_bytes())
    direct = {contract['model_sources'][relative]['path']:contract['model_sources'][relative] for relative in DIRECT_FILES}
    def observe_exec(event, arguments):
        if event == 'exec':
            recorder.direct_exec(arguments[0], direct)
    sys.addaudithook(observe_exec)
    CONTEXT = dict(job=job, contract=contract_record, role=role, recorder=recorder)
    return contract, recorder


def require_context(job, roles):
    if (CONTEXT is None or CONTEXT['job'] != Path(job).resolve()
            or CONTEXT['role'] not in roles or CONTEXT['contract'] != artifact(Path(job) / 'contract.json')):
        raise RuntimeError('Authenticated frozen cycle loader context required')
    return CONTEXT


def verify_execution_receipts(job, contract):
    """Both actual processes must prove the exact compiled repository bytes."""
    job = Path(job).resolve(strict=True)
    require_context(job, ('worker', 'audit'))
    manifest = json.loads(Path(contract['native_manifest']['path']).read_text())
    sources = source_map(manifest, contract)
    required = dict(worker={'arctic_g1_cycle_run', 'arctic_g1_cycle_session', 'arctic_g1_cycle_motor',
        'arctic_g1_cycle_policy', 'arctic_g1_articulation_run', 'arctic_g1_box_use_sensors',
        'arctic_g1_reset', 'arctic_grasp_physx', 'arctic_articulation_cycle', 'prepare_arctic_g1_sources'},
        broker={'astra_broker', 'astra_provider', 'astra_process', 'astra_prompt', 'astra_capabilities'})
    evidence = []
    for role in ('worker', 'broker'):
        path = job / 'executed_modules' / (role + '.json')
        value = json.loads(path.read_text())
        if (value['schema_version'] != 'arctic.authored402_model_executed_origins/1'
                or value['role'] != role or value['contract'] != artifact(job / 'contract.json')
                or value['entrypoint'] != contract['model_sources']['scripts/arctic_g1_cycle_loader.py']
                or value['executable'] != contract['runtime_files'][0]
                or value['executable_argument'] != contract['runtime']['python']
                or value['bytecode_policy'] != 'compile_verified_source_bytes_no_pyc'
                or not required[role].issubset(value['modules'])
                or set(value['modules']) != set(value['executed_source_sha256'])):
            raise ValueError('Incomplete or unbound actual ' + role + ' import receipt')
        argv = value['argv']
        front = argv[:argv.index('--')] if '--' in argv else argv
        for name, expected in (('--job', str(job)), ('--contract-sha256', artifact(job / 'contract.json')['sha256']),
                               ('--role', role), ('--origin-receipt', str(path))):
            if front.count(name) != 1 or front[front.index(name) + 1] != expected:
                raise ValueError('Actual loader command differs from frozen model binding')
        if Path(argv[0]).resolve() != Path(value['entrypoint']['path']):
            raise ValueError('Executed loader command uses another entrypoint')
        for name, record in value['modules'].items():
            if name not in sources or record != sources[name] or checked(record)['sha256'] != value['executed_source_sha256'][name]:
                raise ValueError('Actual module was not compiled from frozen native/model bytes')
        if role == 'broker':
            for relative in DIRECT_FILES:
                record=contract['model_sources'][relative]
                expected=dict(artifact=record,executed_source_sha256=record['sha256'],code_object_matches_verified_source=True)
                if value.get('direct_executed_files',{}).get(record['path']) != expected:
                    raise ValueError('Broker direct-path schema validator lacks executed-source proof')
        evidence.append(artifact(path))
    return evidence


def validate_arguments(role, arguments, job):
    job = Path(job).resolve(strict=True)
    if role == 'preflight':
        if arguments:
            raise ValueError('Preflight does not execute a native/model command')
        return
    required = {'--job': str(job)} if role != 'broker' else {
        '--host': 'local', '--remote-spool': str(job / 'spool'), '--work': str(job / 'inference'),
        '--reasoning-effort': 'medium', '--workers': '1', '--task-filter': 'v2d_clip402_full_g1_authored_cycle',
        '--prompt-policy': 'v1', '--max-requests': '10', '--drain-file': str(job / 'broker.drain')}
    for name, expected in required.items():
        if arguments.count(name) != 1 or arguments[arguments.index(name) + 1] != expected:
            raise ValueError('Model process command differs from exact job binding: ' + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--contract-sha256', required=True)
    parser.add_argument('--origin-receipt', type=Path, required=True)
    parser.add_argument('--role', choices=('preflight', 'episode', 'worker', 'broker', 'audit'), required=True)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    configure(args.job, args.contract_sha256, args.origin_receipt, args.role)
    arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    validate_arguments(args.role, arguments, args.job)
    if args.role == 'preflight':
        import arctic_g1_cycle_job
        arctic_g1_cycle_job.load_job(args.job)
        print(json.dumps(dict(status='FROZEN_AUTHORED402_MODEL_PREFLIGHT_PASS', model_calls=0, native_executions=0)))
        return 0
    name = dict(episode='arctic_g1_cycle_episode', worker='arctic_g1_cycle_run', broker='astra_broker', audit='audit_arctic_g1_cycle')[args.role]
    module = importlib.import_module(name)
    sys.argv = [module.__file__, *arguments]
    return module.main()


if __name__ == '__main__':
    raise SystemExit(main())
