"""Exact-source admission and snapshot preparation for native food controls.

The original food producer and checkers stay unchanged. This helper binds their
three measured controls, copied producer bytes and explicit engineering scope.
The default binding remains121; the123 entrypoint supplies its immutable source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

SCHEMA = 'native_food121_qualification.v1'
PRODUCER_COMMIT = '5a712c0e91bf648f4fb17105c5c14235ca22d1e6'
DIAGNOSTIC_SHA256 = 'f13e3a5d7afb159ca9622b5a56325b363a0dbc413b2233ca1ba06355e6202c37'
SOURCE = dict(number=121, dataset='actionsense', sample_id='S02_split2_label002',
              key='actionsense/S02_split2_label002', action='Peel a cucumber', user_id='S02', playback=None)
NATIVE_ARGS = ['--g1-tool-offset-m', '0.0', '0.3', '0.0', '--g1-clear-workholding',
               '--g1-retract-clearance-m', '0.04', '--g1-peel-radial-offset-m', '0.0015',
               '--g1-velocity-feedforward', '--g1-solver-iterations', '128', '8',
               '--g1-max-sim-seconds', '300']
ROLES = {'positive': 'reference', 'no_action': 'no-action', 'wrong_action': 'wrong-action'}
INPUT_TREES = ('motion_player/task_models/groups/peel_cucumber', 'motion_player/task_models/shared',
               'supply_rack/assets/vendor/Isaac/Robots/Unitree/G1')
INPUT_FILES = ('success_check/configs/task_configs/actionsense/S02_split2_label002.json',
               'success_check/configs/task_group_configs/actionsense/peel_cucumber.json')


@dataclass(frozen=True)
class SourceSpecification:
    """Exact reviewed source binding; this is not general clip admission."""
    number: int
    sample_id: str
    action: str
    task_group: str

    @property
    def source(self):
        return dict(number=self.number, dataset='actionsense', sample_id=self.sample_id,
            key='actionsense/'+self.sample_id, action=self.action, user_id='S02', playback=None)

    @property
    def schema(self):
        return f'native_food{self.number}_qualification.v1'

    @property
    def input_trees(self):
        return (f'motion_player/task_models/groups/{self.task_group}', 'motion_player/task_models/shared',
            'supply_rack/assets/vendor/Isaac/Robots/Unitree/G1')

    @property
    def input_files(self):
        return (f'success_check/configs/task_configs/actionsense/{self.sample_id}.json',
            f'success_check/configs/task_group_configs/actionsense/{self.task_group}.json')


CUCUMBER121 = SourceSpecification(121, 'S02_split2_label002', 'Peel a cucumber', 'peel_cucumber')
POTATO123 = SourceSpecification(123, 'S02_split2_label020', 'Peel a potato', 'peel_potato')


def source_specification(spec=None):
    spec = CUCUMBER121 if spec is None else spec
    if spec not in (CUCUMBER121, POTATO123):
        raise ValueError('Unsupported exact native food source specification')
    return spec


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def relative_file(root, name):
    logical = PurePosixPath(name)
    if logical.is_absolute() or '..' in logical.parts or not logical.parts:
        raise ValueError('Invalid frozen relative path')
    return Path(root) / name


def verify_files(root, inventory):
    if not inventory:
        raise ValueError('Empty frozen file inventory')
    for name, expected in inventory.items():
        if sha(relative_file(root, name)) != expected:
            raise ValueError('Frozen file changed: ' + name)


def input_inventory(root, *, spec=None):
    spec = source_specification(spec)
    root = Path(root)
    paths = [root / name for name in (INPUT_FILES if spec == CUCUMBER121 else spec.input_files)]
    for name in (INPUT_TREES if spec == CUCUMBER121 else spec.input_trees):
        folder = root / name
        if not folder.is_dir():
            raise ValueError('Native food input directory unavailable: ' + name)
        paths.extend(p for p in folder.rglob('*') if p.is_file())
    for name in ('persona_robot_bench', 'success_check', 'motion_player'):
        paths.extend(p for p in (root / name).rglob('*.py') if p.is_file())
    return {str(p.relative_to(root)): sha(p) for p in sorted(set(paths))}


def control_arguments(command, role, *, spec=None):
    """Accept only the measured profile plus its declared auxiliary timing."""
    spec = source_specification(spec)
    if command[:2] != ['python', 'scripts/components_food_g1.py']:
        raise ValueError('Unexpected native food control entrypoint')
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument('--clip', type=int)
    parser.add_argument('--mode')
    parser.add_argument('--out')
    parser.add_argument('--persona')
    parser.add_argument('--g1-tool-offset-m', nargs=3, type=float)
    parser.add_argument('--g1-clear-workholding', action='store_true')
    parser.add_argument('--g1-retract-clearance-m', type=float)
    parser.add_argument('--g1-peel-radial-offset-m', type=float)
    parser.add_argument('--g1-velocity-feedforward', action='store_true')
    parser.add_argument('--g1-solver-iterations', nargs=2, type=int)
    parser.add_argument('--g1-max-sim-seconds', type=float, default=300.)
    parser.add_argument('--g1-control-prehold-s', type=float)
    parser.add_argument('--g1-control-horizon-s', type=float, default=0.)
    args, unknown = parser.parse_known_args(command[2:])
    if (unknown or args.clip != spec.number or args.mode != ROLES[role] or args.out != 'evidence'
            or args.persona != 'A' or args.g1_tool_offset_m != [0., .3, 0.]
            or not args.g1_clear_workholding or args.g1_retract_clearance_m != .04
            or args.g1_peel_radial_offset_m != .0015 or not args.g1_velocity_feedforward
            or args.g1_solver_iterations != [128, 8] or args.g1_max_sim_seconds != 300.):
        raise ValueError('Control differs from the qualified native food profile')
    if role == 'positive':
        if args.g1_control_prehold_s != 3. or args.g1_control_horizon_s != 0.:
            raise ValueError('Positive control timing differs')
    elif (args.g1_control_prehold_s != 3. or not math.isfinite(args.g1_control_horizon_s)
          or args.g1_control_horizon_s <= 0):
        raise ValueError('Negative control lacks the matched measured horizon')
    return args


def control_record(directory, role, diagnostics, *, spec=None):
    spec = source_specification(spec)
    directory = Path(directory).resolve()
    job, episode = directory / 'job', directory / 'job/evidence'
    candidate, prepared = read(directory / 'candidate.json'), read(job / 'prepared.json')
    execution, result = read(directory / 'execution.json'), read(episode / 'verification.json')
    audit = read(directory / 'mechanism_audit_v2.json')
    args = control_arguments(prepared['simulation_command'], role, spec=spec)
    if (candidate['clip_id'] != spec.number or candidate['mode'] != ROLES[role]
            or candidate['new_model_calls'] != 0 or candidate['original_source_motion_modified'] is not False
            or candidate['prepared_sha256'] != sha(job / 'prepared.json')
            or prepared['source_sample'] != spec.source or result['source_sample'] != spec.source
            or prepared['base_commit'] != PRODUCER_COMMIT or prepared['persona'] != 'A'
            or result['parameters']['mode'] != ROLES[role]
            or result['parameters']['clip'] != spec.number or result['parameters']['persona'] != 'A'
            or execution['returncode'] != 0 or execution.get('error') or execution['new_model_calls'] != 0
            or result['status'] != 'EXECUTED' or result.get('error') or result.get('terminal_scoring_error')
            or result['robot_embodiment'] != 'native_43dof_fixed_base_G1'
            or result['physics_validation'] != 'PASS' or result['physics_health']['runaway_dynamics'] is not False
            or result['task_checker']['outcome'] != ('PASS' if role == 'positive' else 'FAIL')
            or audit['status'] != 'PASS' or not audit['checks'] or not all(audit['checks'].values())
            or audit['criterion_sha256'] != DIAGNOSTIC_SHA256
            or audit['task_outcome_unchanged'] != result['task_checker']['outcome']
            or list((job / 'spool').glob('*/requests/*.json'))):
        raise ValueError('Missing or failed exact-source native control: ' + role)
    expected_command = ([candidate['runtime']['wrapper']] if candidate['runtime']['wrapper'] else [])
    expected_command += [candidate['runtime']['python'], *prepared['simulation_command'][1:]]
    if candidate['command'] != expected_command:
        raise ValueError('Actual control command differs from prepared command')
    verify_files(job, prepared['source_files'])
    verify_files(episode, audit['evidence_sha256'])
    verify_files(episode, audit['fullpath_tracking']['evidence_sha256'])
    if sha(diagnostics) != DIAGNOSTIC_SHA256:
        raise ValueError('Native diagnostic v2 changed')
    names = ['candidate.json', 'execution.json', 'mechanism_audit_v2.json', 'job/prepared.json',
             'job/source_user.json', 'job/evidence/verification.json', 'job/evidence/scene.json',
             'job/evidence/initial.usda', 'job/evidence/initial_flattened.usda',
             'job/evidence/trace.json', 'job/evidence/measurements.json', 'job/evidence/execution_events.json',
             'job/evidence/joint_break_events.json', 'job/evidence/' + result['fullrate_observation']['path']]
    return dict(role=role, directory=str(directory), mode=ROLES[role],
        files={name: sha(directory / name) for name in names},
        producer_files={name: digest for name, digest in prepared['source_files'].items() if name != 'source_user.json'},
        generated_source_user_sha256=prepared['source_files']['source_user.json'],
        input_files=input_inventory(job, spec=spec), runtime=candidate['runtime'],
        final_sim_seconds=result['final_sim_seconds'], auxiliary_horizon_s=args.g1_control_horizon_s,
        task_outcome=result['task_checker']['outcome'], physics_outcome=result['physics_validation'],
        mechanism_outcome=audit['status'], source_persona='N/A')


def producer_root(manifest, *, spec=None):
    spec = source_specification(spec)
    return Path(os.environ.get(f'PRB_FOOD{spec.number}_PRODUCER_ROOT', manifest['producer']['root'])).expanduser().resolve()


def validate_producer(root, record):
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    if commit != PRODUCER_COMMIT or record['commit'] != PRODUCER_COMMIT:
        raise ValueError('Native food producer commit differs')
    if subprocess.run(['git', 'diff', 'HEAD', '--quiet'], cwd=root).returncode:
        raise ValueError('Native food producer has tracked changes')
    tracked = set(subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().split('\0'))
    if not set(record['files']) <= tracked or not set(record['input_files']) <= tracked:
        raise ValueError('Native food producer dependency is not part of its pinned commit')
    verify_files(root, record['files'])
    verify_files(root, record['input_files'])
    return Path(root)


def recompute_control_audit(producer, row, diagnostics):
    """Independently rerun the pinned CPU auditor; never start a simulator."""
    from components_runtime import Runtime
    record = row['runtime']
    runtime = Runtime(**{key: (Path(value) if value is not None and key in
        ('root', 'python', 'wrapper', 'deps', 'lock_path') else value)
        for key, value in record.items() if key != 'process_thread_limits'})
    with tempfile.TemporaryDirectory(prefix='food121-qualification-audit-') as folder:
        output = Path(folder) / 'audit.json'
        result = subprocess.run([str(runtime.python), str(Path(producer)/'scripts/audit_native_food_control.py'),
            '--episode', str(Path(row['directory'])/'job/evidence'), '--contract', str(diagnostics), '--out', str(output)],
            cwd=producer, env=runtime.environment(producer), stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, timeout=300)
        if result.returncode or not output.is_file():
            raise ValueError('Independent native control audit failed: '+row['role'])
        if read(output) != read(Path(row['directory'])/'mechanism_audit_v2.json'):
            raise ValueError('Independent native control audit differs: '+row['role'])


def build_manifest(producer, controls, diagnostics, *, recompute=True, spec=None):
    spec = source_specification(spec)
    if set(controls) != set(ROLES):
        raise ValueError('Exactly three native food control roles are required')
    producer, diagnostics = Path(producer).resolve(), Path(diagnostics).resolve()
    rows = [control_record(controls[role], role, diagnostics, spec=spec) for role in ROLES]
    positive = rows[0]
    for row in rows[1:]:
        for name in ('producer_files', 'input_files', 'runtime', 'generated_source_user_sha256'):
            if row[name] != positive[name]:
                raise ValueError('Control native inputs/runtime differ: ' + name)
        if (not math.isclose(row['final_sim_seconds'], positive['final_sim_seconds'], abs_tol=1/480, rel_tol=0)
                or not math.isclose(row['auxiliary_horizon_s'], positive['final_sim_seconds'], abs_tol=1/480, rel_tol=0)):
            raise ValueError('Negative native controls do not match the positive horizon')
    record = dict(root=str(producer), commit=PRODUCER_COMMIT,
                  files=positive['producer_files'], input_files=positive['input_files'])
    validate_producer(producer, record)
    if recompute:
        for row in rows:
            recompute_control_audit(producer, row, diagnostics)
    return dict(schema=spec.schema, status='QUALIFIED_EXACT_SOURCE_NATIVE_CONTROLS', clip_id=spec.number,
        source_sample=spec.source, producer=record, runtime=positive['runtime'], native_arguments=NATIVE_ARGS,
        model_budget=dict(max_requests=15, max_actions=65, max_sim_seconds=300),
        diagnostics=dict(path=str(diagnostics), sha256=DIAGNOSTIC_SHA256), controls=rows,
        source_persona='N/A', authored_persona_scope='Separate designed A/B preferences; measured qualification controls use A',
        scope='Authored fixed-base G1 with rigid left-palm peeler; original food task and runaway gate plus scoped v2 mechanism diagnostics. No grasp acquisition, human trajectory, balance, food-realism or full collision certificate.',
        new_model_calls=0, original_source_motion_modified=False)


def validate_manifest(path, *, runtime=None, source=None, spec=None):
    spec = source_specification(spec)
    path = Path(path).resolve()
    value = read(path)
    if (value.get('schema') != spec.schema or value.get('status') != 'QUALIFIED_EXACT_SOURCE_NATIVE_CONTROLS'
            or value.get('clip_id') != spec.number or value.get('source_sample') != spec.source
            or value.get('native_arguments') != NATIVE_ARGS
            or value.get('model_budget') != dict(max_requests=15, max_actions=65, max_sim_seconds=300)
            or value.get('source_persona') != 'N/A' or value.get('new_model_calls') != 0
            or value.get('original_source_motion_modified') is not False
            or (source is not None and source != spec.source)):
        raise ValueError(f'Unsupported native food{spec.number} qualification manifest')
    if runtime is not None and runtime.record() != value['runtime']:
        raise ValueError('Selected native food runtime differs from measured controls')
    diagnostics = Path(value['diagnostics']['path'])
    if value['diagnostics']['sha256'] != DIAGNOSTIC_SHA256 or sha(diagnostics) != DIAGNOSTIC_SHA256:
        raise ValueError('Native food diagnostic binding changed')
    rows = value['controls']
    if len(rows) != 3 or {r['role'] for r in rows} != set(ROLES):
        raise ValueError('Native food qualification needs all three control roles')
    for row in rows:
        verify_files(row['directory'], row['files'])
        if control_record(row['directory'], row['role'], diagnostics, spec=spec) != row:
            raise ValueError('Native food control evidence no longer matches qualification')
    current = build_manifest(producer_root(value, spec=spec), {r['role']: r['directory'] for r in rows}, diagnostics, recompute=False, spec=spec)
    # Relocation changes only the discovery root, never a file identity/hash.
    current['producer']['root'] = value['producer']['root']
    if current != value:
        raise ValueError('Native food qualification changed after measured controls')
    return value


def prepare_qualified(path, destination, runtime, persona='A', *, source=None, spec=None):
    spec = source_specification(spec)
    value = validate_manifest(path, runtime=runtime, spec=spec)
    producer = producer_root(value, spec=spec)
    source = spec.source if source is None else source
    extra_input = None
    if source != spec.source:
        if spec == POTATO123:
            from native_potato_source_equivalence import validate_target
        else:
            from native_food_source_equivalence import validate_target
        extra_input = validate_target(value, source)
    destination = Path(destination).resolve()
    if persona not in ('A', 'B'):
        raise ValueError('Unknown authored food preference')
    command = [str(runtime.python), str(producer / 'scripts/prepare_component_astra.py'),
               '--clip', str(source['number']), '--out', str(destination), '--persona', persona]
    subprocess.run(command, cwd=producer, env=runtime.environment(producer), check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180)
    prepared = read(destination / 'prepared.json')
    expected = value['producer']['files']
    actual = {n: d for n, d in prepared['source_files'].items() if n != 'source_user.json'}
    if actual != expected or prepared['source_sample'] != source:
        raise ValueError('Prepared food producer/source differs from qualified snapshot')
    verify_files(destination, expected)
    verify_files(destination, value['producer']['input_files'])
    prepared['source_files'].update(value['producer']['input_files'])
    # Preserve the legacy shared criterion catalog as a pinned input as well as
    # the actual per-task configs. This is metadata only; controls/physics stay
    # bound to their original manifest. The immutable producer was verified above.
    catalog = 'motion_player/success_criteria.json'
    committed = subprocess.check_output(['git', 'show', PRODUCER_COMMIT + ':' + catalog], cwd=producer)
    if (hashlib.sha256(committed).hexdigest() != sha(producer / catalog)
            or sha(destination / catalog) != sha(producer / catalog)):
        raise ValueError('Prepared shared criterion catalog differs from immutable producer')
    prepared['source_files'][catalog] = sha(destination / catalog)
    if extra_input:
        if sha(destination / extra_input) != sha(producer / extra_input):
            raise ValueError('Prepared target food criterion differs from frozen producer')
        prepared['source_files'][extra_input] = sha(destination / extra_input)
    prepared.update(component_implementation=f'native_food{spec.number}_qualified_v1', embodiment='native_43dof_fixed_base_G1',
        scope=value['scope'], native_food_qualification=dict(manifest_sha256=sha(path), producer_commit=PRODUCER_COMMIT,
            producer_root=str(producer), source_persona='N/A', scope=value['scope']))
    command = prepared['simulation_command']
    command[1] = 'scripts/components_food_g1.py'
    command.extend(NATIVE_ARGS)
    if command[command.index('--mode')+1] != 'astra' or any(n.startswith('--g1-control-') for n in command):
        raise ValueError('Auxiliary controls cannot enter model execution')
    if prepared['broker_command'][prepared['broker_command'].index('--max-requests')+1] != '15':
        raise ValueError('Native food model request budget changed')
    for name, source_path in (('native_food_qualification.json', path),
                              ('native_food_diagnostics.json', value['diagnostics']['path'])):
        shutil.copyfile(source_path, destination / name)
        prepared['source_files'][name] = sha(destination / name)
    (destination / 'prepared.json').write_text(json.dumps(prepared, indent=2, allow_nan=False)+'\n')
    return prepared, value


def audit_actual(job, output, runtime):
    """Use the job's pinned observer/auditor after actual model execution."""
    job, output = Path(job), Path(output)
    command = [str(runtime.python), str(job / 'scripts/audit_native_food_control.py'),
               '--episode', str(job / 'evidence'), '--contract', str(job / 'native_food_diagnostics.json'),
               '--out', str(output)]
    with output.with_suffix('.log').open('x') as log:
        result = subprocess.run(command, cwd=job, env=runtime.environment(job), stdout=log,
                                stderr=subprocess.STDOUT, timeout=300)
    if not output.is_file():
        raise ValueError('Native food mechanism audit did not produce a report')
    audit = read(output)
    if result.returncode not in (0, 1) or audit.get('status') not in ('PASS', 'FAIL'):
        raise ValueError('Native food mechanism audit failed')
    if audit['criterion_sha256'] != DIAGNOSTIC_SHA256:
        raise ValueError('Actual native food audit used a different criterion')
    return audit


def main(*, spec=None):
    spec = source_specification(spec)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--producer-root', type=Path, required=True)
    for role in ROLES:
        parser.add_argument('--'+role.replace('_', '-'), type=Path, required=True)
    parser.add_argument('--diagnostics', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    value = build_manifest(args.producer_root, {r: getattr(args, r) for r in ROLES}, args.diagnostics, spec=spec)
    write_new(args.out, value)
    print(json.dumps(dict(status=value['status'], sha256=sha(args.out), clip_id=spec.number, new_model_calls=0)))


if __name__ == '__main__':
    main()
