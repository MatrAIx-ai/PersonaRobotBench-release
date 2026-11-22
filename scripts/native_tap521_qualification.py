"""Exact-source admission for three measured native521 flow controls.

Only orchestration and input relocation are new. The qualified worker, PBD
builder, controller and original checker are copied without editing their code.
"""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'native_tap521_qualification.v1'
FAMILY = 'native_tap521'
PLAN_SHA256 = '3bfec82d39462070ca89a768bb52ca32e61519c89f2ed6df2dd90cc2720935d3'
PRODUCER_COMMIT = '49f19cda2236b350b9169e401023c47ee749b77d'
SOURCE = dict(number=521, dataset='epic_kitchens', sample_id='P01_13_19',
              key='epic_kitchens/P01_13_19', action='turn-off tap', user_id='P01', playback=None)
ROLES = ('positive', 'no_action', 'wrong_action')
SCOPE = ('Exact521 authored fixed-base43DOF G1 with rigid mounted gate and original PBD flow checker; '
         'no grasp acquisition, source-room/motion reconstruction, fluid calibration or source-persona claim')
BUDGET = dict(max_requests=4, max_actions=16, absolute_horizon_s=12., initial_settle_s=1.,
              completion_hold_s=1., action_deadline_step=2636, physics_hz=240)
TERMINATION = 'native521_measured_task_or_model_done_or_budget_with_original_completion_hold_v1'
EXTRAS = ('native_tap521_qualification.py', 'components_tap521_g1_astra.py', 'audit_native_tap521.py', 'native_tap521_portable_probe.py')


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_new(path, value):
    with Path(path).open('x') as f: json.dump(value, f, indent=2, allow_nan=False); f.write('\n')
def relative(root, name):
    part = PurePosixPath(name)
    if part.is_absolute() or '..' in part.parts or not part.parts: raise ValueError('Unsafe frozen path')
    return Path(root)/name
def verify_files(root, files):
    if not files: raise ValueError('Missing frozen inventory')
    for name, digest in files.items():
        if sha(relative(root, name)) != digest: raise ValueError('Frozen native input changed: '+name)
def core_ast(path):
    nodes = [n for n in ast.parse(Path(path).read_text()).body
             if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in ('build', 'NativeTap')]
    if [n.name for n in nodes] != ['build', 'NativeTap']: raise ValueError('Native core definitions missing')
    return hashlib.sha256(ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False).encode()).hexdigest()


def control_record(row, role, plan, *, recompute=False):
    manifest_path = Path(row['manifest']); package = manifest_path.parent
    if row['mode'] != role or sha(manifest_path) != row['sha256']: raise ValueError('Control launch binding changed')
    manifest = read(manifest_path); root = Path(manifest['producer_root'])
    if (manifest.get('schema') != 'native_tap521.auxiliary_launch/1' or manifest.get('clip_id') != 521
            or manifest.get('mode') != role or manifest.get('new_model_calls') != 0
            or manifest.get('automatic_followups') != 0
            or manifest.get('producer_state', {}).get('commit') != PRODUCER_COMMIT
            or manifest['producer_state'].get('working_tree_dirty') is not False):
        raise ValueError('Control source, mode or producer differs')
    expected = 'PASS' if role == 'positive' else 'FAIL'
    if manifest.get('expected_task') != expected: raise ValueError('Wrong expected original task')
    guard = read(package/'guard01/guard.json')
    if (guard.get('status') != 'exited' or guard.get('child_exit_code') != 0 or guard.get('launcher_exit') != 0
            or guard.get('stop_reason') is not None or guard.get('cleanup_errors') or guard.get('cleanup', {}).get('remaining')
            or guard.get('command') != manifest['command'][manifest['command'].index('--')+1:]
            or guard.get('cwd') != str(root)):
        raise ValueError('Native control did not exit cleanly under its frozen guard')
    for item in manifest['input_files']:
        path = Path(item['path'])
        if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']: raise ValueError('Control input changed')
    ev = package/(role+'01'); report = read(ev/'verification.json')
    flow_path = package/'raw_audit/audit.json'; body_path = package/'raw_audit/body_audit.json'
    flow, body = read(flow_path), read(body_path)
    if (report.get('status') != 'AUXILIARY_NATIVE_CONTROL_COMPLETED' or report.get('error')
            or report.get('finalization_errors') or report.get('model_calls') != 0
            or report.get('valid_executions') != 1 or report.get('clip_id') != 521
            or report.get('source_sample') != SOURCE or report.get('mode') != role
            or report.get('task_checker', {}).get('outcome') != expected
            or report.get('original_criteria_changed') is not False or report.get('source_motion_changed') is not False):
        raise ValueError('Incomplete or mismatched native control')
    if (flow.get('manifest_sha256') != sha(manifest_path) or flow.get('mode') != role
            or flow.get('native_control_task') != expected or flow.get('task_checker') != report['task_checker']
            or flow.get('expected_control_outcome_met') is not True
            or flow.get('unintended_rigid_contact_events') != 0 or flow.get('native_steps') != 1368
            or flow.get('original_flow_frames') != 342 or flow.get('particle_count') != 8820
            or flow.get('raw_accounting_checks') != dict(original_particle_crossings_reproduced=True,
                original_checker_reproduced=True, complete43joint_targets_read_back=True, complete240hz_native_trace=True)):
        raise ValueError('Original flow/native accounting did not qualify')
    if (body.get('analyzer_sha256') != sha(plan['body_auditor']) or body.get('manifest_sha256') != sha(manifest_path)
            or body.get('flow_audit_sha256') != sha(flow_path) or body.get('source_sample') != SOURCE
            or body.get('steps') != 1368 or body.get('body_count') != 47 or body.get('task') != expected
            or body.get('checks') != dict(complete_native_body_shapes=True, finite_native_body_state=True,
                unit_body_quaternions=True, original_native_command_limits=True)):
        raise ValueError('Native body audit did not qualify')
    verify_files(ev, flow['evidence_sha256'])
    scene = read(ev/'scene.json')
    if scene.get('number') != 521 or scene.get('source_sample') != SOURCE: raise ValueError('Control scene source changed')
    if abs(report['final_sim_seconds']-5.7) > 1e-8: raise ValueError('Matched control duration differs')
    if recompute:
        with tempfile.TemporaryDirectory(prefix='tap521-control-audit-') as temporary:
            folder = Path(temporary)/'flow'
            env = dict(__import__('os').environ, PYTHONPATH=manifest['runtime']['deps'], OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
            for command in ([manifest['runtime']['python'], plan['flow_auditor'], '--package', str(package),
                    '--manifest-sha256', row['sha256'], '--out', str(folder)],
                    [manifest['runtime']['python'], plan['body_auditor'], '--package', str(package),
                    '--flow-audit', str(folder/'audit.json'), '--out', str(folder/'body.json')]):
                subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=180, check=True)
            if read(folder/'audit.json') != flow or read(folder/'body.json') != body:
                raise ValueError('Independent exact control raw audit differs')
    return dict(role=role, package=str(package), manifest_sha256=row['sha256'],
        guard_sha256=sha(package/'guard01/guard.json'),
        physics_environment={key:guard['environment_overrides'][key] for key in
            ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','CUDA_VISIBLE_DEVICES','ISAAC_GPU_INDEX')},
        evidence_sha256=flow['evidence_sha256'], flow_audit_sha256=sha(flow_path), body_audit_sha256=sha(body_path),
        task_outcome=expected, final_sim_seconds=report['final_sim_seconds'], native_steps=flow['native_steps'],
        maximum_tool_position_error_m=body['maximum_tool_position_error_m'])


def build_manifest(plan_path, *, recompute=True):
    plan_path = Path(plan_path).resolve()
    if sha(plan_path) != PLAN_SHA256:
        raise ValueError('Only the reviewed exact521 matched-control plan is admitted')
    plan = read(plan_path)
    for key in ('dispatcher', 'executor'):
        if sha(plan[key]['path']) != plan[key]['sha256']:
            raise ValueError('Frozen521 control orchestrator changed')
    state = read(plan_path.parent/'execution.json')
    if (state.get('status') != 'TWO_MATCHED_NEGATIVES_RAW_REVIEWED_NO_MODEL_ADMISSION'
            or state.get('active') is not None or state.get('new_model_calls') != 0
            or state.get('automatic_followups') != 0
            or [r['mode'] for r in state.get('results', [])] != ['no_action', 'wrong_action']):
        raise ValueError('Both own521 matched negative raw gates must complete')
    plan['controls'] = [plan['positive'], *plan['negatives']]
    if [r['mode'] for r in plan['controls']] != list(ROLES):
        raise ValueError('Exactly own521 positive/no_action/wrong_action required')
    producer = Path(plan['producer_root'])
    plan['flow_auditor'] = str(producer/'reports/v2d_native_tap_close_repair_20261113/audit521_flow.py')
    plan['body_auditor'] = str(producer/'reports/v2d_native_tap_close_repair_20261113/audit521_native_body.py')
    for name, digest in plan['positive_gate']['input_sha256'].items():
        if sha(name) != digest: raise ValueError('Own521 positive evidence changed')
    controls = [control_record(row, role, plan, recompute=recompute) for role, row in zip(ROLES, plan['controls'])]
    packages = [Path(row['package']) for row in controls]
    manifests = [read(p/'manifest.json') for p in packages]
    first = manifests[0]
    for package, role in zip(packages, ROLES):
        result = read(package/'execution.json')
        if (result.get('status') != 'ONE_CONTROL_RAW_REVIEWED_NO_MODEL_ADMISSION'
                or result.get('mode') != role or result.get('model_calls') != 0
                or result.get('task') != ('PASS' if role == 'positive' else 'FAIL')
                or result.get('inputs_unchanged') is not True
                or result.get('flow_audit_sha256') != sha(package/'raw_audit/audit.json')
                or result.get('body_audit_sha256') != sha(package/'raw_audit/body_audit.json')):
            raise ValueError('Own521 executed control/raw closure differs')
    for row, package in zip(state['results'], packages[1:]):
        for field, name in (('execution_sha256','execution.json'),('flow_audit_sha256','raw_audit/audit.json'),('body_audit_sha256','raw_audit/body_audit.json')):
            if row[field] != sha(package/name): raise ValueError('Matched negative result changed')
    if any(m['runtime'] != first['runtime'] or m['producer_root'] != str(producer) for m in manifests):
        raise ValueError('Own521 runtime/producer differs')
    if any(row['physics_environment'] != controls[0]['physics_environment'] for row in controls[1:]):
        raise ValueError('Actual native control process environments differ')
    for name in ('worker.py','resource_guard.py','candidate/candidate.usda','candidate/native_binding.json','candidate/preflight.json'):
        if len({sha(p/name) for p in packages}) != 1:
            raise ValueError('Own521 control reset or implementation differs')
    inputs = [{str(Path(x['path']).relative_to(producer)):x['sha256'] for x in m['input_files']
               if Path(x['path']).is_relative_to(producer)} for m in manifests]
    if any(files != inputs[0] for files in inputs[1:]): raise ValueError('Control producer inputs differ')
    if (subprocess.check_output(['git','rev-parse','HEAD'], cwd=producer, text=True).strip() != PRODUCER_COMMIT
            or subprocess.check_output(['git','status','--porcelain'], cwd=producer)):
        raise ValueError('Qualified own521 producer must remain clean and exact')
    retained = dict(inputs[0])
    for directory in ('success_check','persona_robot_bench','supply_rack/assets/vendor/Isaac/Robots/Unitree/G1','motion_player/task_models/shared'):
        for path in (producer/directory).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                retained[str(path.relative_to(producer))] = sha(path)
    tracked = set(subprocess.check_output(['git','ls-files','-z'], cwd=producer).decode().split('\0'))
    if not set(retained) <= tracked: raise ValueError('Untracked521 native dependency cannot be qualified')
    scenes = [read(p/(role+'01')/'scene.json') for p, role in zip(packages, ROLES)]
    if any(scene != scenes[0] for scene in scenes[1:]): raise ValueError('Own521 physics/reset/criteria differ')
    if (scenes[0]['source_sample'] != SOURCE or scenes[0]['task_group'] != 'turn_off_tap'
            or read(packages[0]/'candidate/preflight.json')['original_fixture_reset'] != {'drive_X':.055}):
        raise ValueError('Own521 original open reset/source differs')
    return dict(schema=SCHEMA,status='QUALIFIED_EXACT_SOURCE_NATIVE_CONTROLS',clip_id=521,source_sample=SOURCE,
        scope=SCOPE,source_persona='N/A',plan=str(plan_path),plan_sha256=PLAN_SHA256,
        execution_sha256=sha(plan_path.parent/'execution.json'),controls=controls,runtime=first['runtime'],
        producer=dict(root=str(producer),commit=PRODUCER_COMMIT,files=retained,
            worker=str(packages[0]/'worker.py'),worker_sha256=sha(packages[0]/'worker.py'),
            core_ast_sha256=core_ast(packages[0]/'worker.py'),candidate=str(packages[0]/'candidate'),
            flow_auditor=plan['flow_auditor'],body_auditor=plan['body_auditor']),
        original_config=scenes[0]['config'],model_budget=BUDGET,termination_contract=TERMINATION,
        physics_environment=controls[0]['physics_environment'],new_model_calls=0,original_source_motion_modified=False)


def validate_manifest(path, *, runtime=None, source=None):
    value = read(path)
    if (value.get('schema') != SCHEMA or value.get('source_sample') != SOURCE
            or (source is not None and source != SOURCE)):
        raise ValueError('Unknown native521 qualification or source')
    if runtime is not None and value.get('runtime') != runtime.record(): raise ValueError('Qualified native521 runtime differs')
    if build_manifest(value['plan'], recompute=False) != value: raise ValueError('Native521 qualification changed')
    return value


def copy_file(source, destination, root):
    """Materialize just the target path; never write through producer symlinks."""
    source, destination, root = Path(source), Path(destination), Path(root)
    current = root
    for part in destination.relative_to(root).parts[:-1]:
        current /= part
        if current.is_symlink():
            original = current.resolve(); current.unlink(); current.mkdir()
            for child in original.iterdir(): (current/child.name).symlink_to(child, target_is_directory=child.is_dir())
        else: current.mkdir(exist_ok=True)
    if destination.is_symlink(): destination.unlink()
    shutil.copy2(source, destination)


def materialize_archive_inputs(job, producer):
    """Preserve leftover input files as pinned bytes, without following directory links."""
    job, producer = Path(job).resolve(), Path(producer).resolve()
    records = {}
    for link in sorted(job.rglob('*')):
        if not link.is_symlink() or link.is_dir(): continue
        target = link.resolve(strict=True)
        if not target.is_relative_to(producer): raise ValueError('Unbound native input symlink: '+str(link))
        relative = target.relative_to(producer).as_posix()
        original = subprocess.run(['git', '-C', str(producer), 'show', PRODUCER_COMMIT+':'+relative],
            capture_output=True, check=True).stdout
        digest = hashlib.sha256(original).hexdigest()
        if sha(target) != digest: raise ValueError('Untracked or changed native archive input: '+relative)
        name = link.relative_to(job).as_posix()
        records[name] = dict(source_relative=relative, source_commit=PRODUCER_COMMIT, sha256=digest)
        link.unlink(); link.write_bytes(original)
    return records


def flattened(path):
    from pxr import Usd
    stage = Usd.Stage.Open(str(path))
    if stage is None: raise ValueError('Missing candidate stage')
    layer = stage.Flatten(); layer.documentation = ''
    return layer.ExportToString()


def relocate_candidate(original, destination, job, producer):
    original, destination, job = Path(original), Path(destination), Path(job)
    shutil.copytree(original, destination)
    old = str(Path(producer)/'motion_player/task_models/shared/environment.usda')
    text = (original/'candidate.usda').read_text()
    if text.count('@'+old+'@') != 1: raise ValueError('Unexpected native candidate asset reference')
    # Control packages are read-only. Only these two new derived copies are
    # writable; the archived original candidate/proof remain byte-identical.
    for name in ('candidate.usda','preflight.json'): (destination/name).chmod(0o600)
    (destination/'candidate.usda').write_text(text.replace('@'+old+'@', '@../motion_player/task_models/shared/environment.usda@'))
    proof = read(original/'preflight.json'); proof['candidate_sha256'] = sha(destination/'candidate.usda')
    (destination/'preflight.json').write_text(json.dumps(proof, indent=2)+'\n')
    if flattened(original/'candidate.usda') != flattened(destination/'candidate.usda'):
        raise ValueError('Asset relocation changed composed geometry or physics')
    return dict(schema='native_tap521_asset_reference_relocation.v1', original_candidate_sha256=sha(original/'candidate.usda'),
        relocated_candidate_sha256=sha(destination/'candidate.usda'), original_preflight_sha256=sha(original/'preflight.json'),
        relocated_preflight_sha256=sha(destination/'preflight.json'), flattened_usd_equal=True,
        flattened_sha256=hashlib.sha256(flattened(destination/'candidate.usda').encode()).hexdigest(),
        only_asset_reference_and_derived_candidate_hash_changed=True, model_calls=0, simulations=0)


def simulation_command():
    return ['python', 'scripts/components_tap521_g1_astra.py', '--clip', '521', '--mode', 'astra',
        '--candidate', 'candidate', '--out', 'evidence', '--planner-spool', 'spool',
        '--qualification', 'native_tap521_qualification.json', '--max-decisions', '4']


def prepare_qualified(path, destination, runtime):
    value = validate_manifest(path, runtime=runtime); producer = Path(value['producer']['root']); destination = Path(destination).resolve()
    command = [str(runtime.python), str(producer/'scripts/prepare_component_astra.py'), '--clip', '521', '--out', str(destination)]
    subprocess.run(command, cwd=producer, env=runtime.environment(producer), capture_output=True, text=True, timeout=180, check=True)
    prepared = read(destination/'prepared.json')
    for name, digest in value['producer']['files'].items():
        if name.startswith('scripts/') and prepared['source_files'].get(name) != digest: raise ValueError('Prepared native code differs')
        copy_file(producer/name, destination/name, destination); prepared['source_files'][name] = digest
    for name in EXTRAS:
        if name in {Path(n).name for n in value['producer']['files']}: raise ValueError('Model helper would overwrite qualified code')
        shutil.copy2(ROOT/'scripts'/name, destination/'scripts'/name)
    shutil.copy2(value['producer']['worker'], destination/'scripts/native_tap521_core.py')
    shutil.copy2(value['producer']['flow_auditor'], destination/'scripts/native_tap521_control_flow_audit.py')
    shutil.copytree(value['producer']['candidate'], destination/'qualified_original/candidate')
    relocation = relocate_candidate(value['producer']['candidate'], destination/'candidate', destination, producer)
    write_new(destination/'native_tap521_relocation.json', relocation)
    write_new(destination/'native_tap521_qualification.json', value)
    catalog = 'motion_player/success_criteria.json'; copy_file(producer/catalog, destination/catalog, destination)
    archive_inputs = materialize_archive_inputs(destination, producer)
    prepared['materialized_archive_inputs'] = archive_inputs
    for name, record in archive_inputs.items(): prepared['source_files'][name] = record['sha256']
    prepared.update(component_implementation='native_tap521_qualified_v1', embodiment='native_43dof_fixed_base_G1', scope=SCOPE,
        model_admitted=True, simulation_command=simulation_command(), model_budget=BUDGET, termination_contract=TERMINATION,
        physics_environment=value['physics_environment'],
        native_tap521_qualification=dict(schema=SCHEMA, manifest_sha256=sha(destination/'native_tap521_qualification.json'),
            producer_commit=PRODUCER_COMMIT, scope=SCOPE),
        supplemental_archive_files={catalog:dict(sha256=sha(destination/catalog), source_commit=PRODUCER_COMMIT)})
    prepared['broker_command'][prepared['broker_command'].index('--max-requests')+1] = '4'
    additions = [destination/'scripts'/n for n in (*EXTRAS, 'native_tap521_core.py', 'native_tap521_control_flow_audit.py')]
    additions += [p for folder in ('candidate', 'qualified_original') for p in (destination/folder).rglob('*') if p.is_file()]
    additions += [destination/n for n in ('native_tap521_relocation.json', 'native_tap521_qualification.json', catalog)]
    for target in additions: prepared['source_files'][str(target.relative_to(destination))] = sha(target)
    (destination/'prepared.json').write_text(json.dumps(prepared, indent=2)+'\n')
    with (destination/'portable_cpu_probe.log').open('x') as log:
        subprocess.run([str(runtime.python), str(destination/'scripts/native_tap521_portable_probe.py'),
            '--job', str(destination), '--out', str(destination/'native_tap521_cpu_proof.json')],
            cwd=destination, env=runtime.environment(destination), stdout=log, stderr=subprocess.STDOUT, timeout=180, check=True)
    prepared['source_files']['native_tap521_cpu_proof.json'] = sha(destination/'native_tap521_cpu_proof.json')
    (destination/'prepared.json').write_text(json.dumps(prepared, indent=2)+'\n')
    verify_job(destination, runtime=runtime)
    return prepared, value


def verify_job(job, *, runtime=None):
    job = Path(job); prepared = read(job/'prepared.json'); value = validate_manifest(job/'native_tap521_qualification.json', runtime=runtime)
    if (prepared.get('source_sample') != SOURCE or prepared.get('clip_id') != 521
            or prepared.get('simulation_command') != simulation_command() or prepared.get('model_budget') != BUDGET
            or prepared.get('termination_contract') != TERMINATION or prepared.get('persona') is not None
            or prepared.get('physics_environment') != value['physics_environment']
            or prepared.get('component_implementation') != 'native_tap521_qualified_v1'
            or prepared.get('model_admitted') is not True):
        raise ValueError('Prepared native521 identity, budget or dispatch differs')
    broker = prepared['broker_command']
    if (broker[broker.index('--max-requests')+1] != '4'
            or broker[broker.index('--task-filter')+1] != 'v2d_clip521_contact_components'
            or prepared['native_tap521_qualification']['manifest_sha256'] != sha(job/'native_tap521_qualification.json')):
        raise ValueError('Native521 broker budget/source or qualification binding changed')
    verify_mechanics(job,value,prepared)
    if read(job/'task_config.json') != value['original_config'] or read(job/'source_sample.json') != SOURCE:
        raise ValueError('Native521 source/checker binding differs')
    from component_source_context import load_context
    load_context(job, 521)
    return prepared, value


def verify_mechanics(job,value,prepared):
    """Shared immutable physics/asset closure; callers separately bind source metadata."""
    job=Path(job)
    verify_files(job, prepared['source_files']); verify_files(job, value['producer']['files'])
    for name, record in prepared.get('materialized_archive_inputs', {}).items():
        if (record.get('source_commit') != PRODUCER_COMMIT
                or prepared['source_files'].get(name) != record.get('sha256')
                or relative(job, name).is_symlink()
                or sha(relative(value['producer']['root'], record['source_relative'])) != record['sha256']):
            raise ValueError('Native archive input provenance differs: '+name)
    proof = read(job/'native_tap521_cpu_proof.json')
    if (proof.get('schema') != 'native_tap521_portable_cpu.v1' or proof.get('status') != 'EXACT_CORE_AND_RELOCATED_SCENE_CPU_VERIFIED'
            or proof.get('source_sample') != SOURCE or proof.get('model_calls') != 0 or proof.get('simulator_calls') != 0
            or proof.get('model_budget') != BUDGET or proof.get('termination_contract') != TERMINATION
            or proof.get('qualification_sha256') != sha(job/'native_tap521_qualification.json')
            or proof.get('core_byte_sha256') != value['producer']['worker_sha256']
            or proof.get('core_ast_sha256') != value['producer']['core_ast_sha256']
            or proof.get('real_frozen_policy_budget_result', {}).get('status') != 'decision_budget_exhausted'):
        raise ValueError('Native521 portability/budget proof changed')
    verify_files(job/'scripts', proof['implementation_sha256'])
    if (sha(job/'scripts/native_tap521_core.py') != value['producer']['worker_sha256']
            or core_ast(job/'scripts/native_tap521_core.py') != value['producer']['core_ast_sha256']):
        raise ValueError('Qualified native class/build changed')
    original = job/'qualified_original/candidate'; candidate = job/'candidate'
    proof = read(candidate/'preflight.json'); expected = read(original/'preflight.json')
    expected['candidate_sha256'] = sha(candidate/'candidate.usda')
    old = str(Path(value['producer']['root'])/'motion_player/task_models/shared/environment.usda')
    if (proof != expected or (candidate/'candidate.usda').read_text() !=
            (original/'candidate.usda').read_text().replace('@'+old+'@', '@../motion_player/task_models/shared/environment.usda@')
            or sha(candidate/'native_binding.json') != sha(original/'native_binding.json')
            or flattened(candidate/'candidate.usda') != flattened(original/'candidate.usda')):
        raise ValueError('Candidate relocation differs from reviewed composed scene')


def audit_actual(job, output, runtime):
    command = [str(runtime.python), str(Path(job)/'scripts/audit_native_tap521.py'), '--evidence', str(Path(job)/'evidence'), '--out', str(output)]
    subprocess.run(command, cwd=job, env=runtime.environment(job), capture_output=True, text=True, timeout=240, check=True)
    return read(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', type=Path); mode.add_argument('--verify-job', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.verify_job:
        prepared, value = verify_job(args.verify_job)
        print(json.dumps(dict(prepared=prepared, qualification=value), allow_nan=False)); return
    if args.out is None: parser.error('--out is required with --plan')
    value = build_manifest(args.plan)
    write_new(args.out, value); print(json.dumps(dict(status=value['status'], sha256=sha(args.out), model_calls=0)))


if __name__ == '__main__': main()
