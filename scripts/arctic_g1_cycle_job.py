"""Freeze a distinct authored-cycle model job after matched native controls.

The original zero-model control job is read only as qualification evidence. Its
plan is never installed in the model worker; only declared physical conditions
and frozen numeric single-goal helpers cross that boundary.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from arctic_g1_cycle_qualification import artifact, checked, read, read_control, check_records, SCHEMA as CONTROL_SCHEMA

VERSION = 'arctic.full_g1_authored402_model_job/1'
ROOT = Path(__file__).resolve().parents[1]
NEW_MODULES = ('arctic_g1_cycle_policy', 'arctic_g1_cycle_motor', 'arctic_g1_cycle_session',
    'arctic_g1_cycle_qualification', 'arctic_g1_cycle_job', 'arctic_g1_cycle_loader',
    'arctic_g1_cycle_run', 'arctic_g1_cycle_episode', 'audit_arctic_g1_cycle')
# These are broker/profile/provenance modules, never native mechanics modules.
MODEL_SUPPORT = ('astra_broker', 'astra_provider', 'astra_process', 'astra_prompt',
    'astra_capabilities', 'v2d_autonomous_policy', 'v2d_contact_astra_policy',
    'v2d_profile_handoff', 'audit_arctic_inference', 'audit_autonomous_astra')
DIRECT_FILES = ('persona_robot_bench/external_controller.py',)
MODEL_FILES = tuple('scripts/' + name + '.py' for name in NEW_MODULES + MODEL_SUPPORT) + DIRECT_FILES


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def validate_qualification(path):
    value = read(path)
    if (value.get('schema_version') != CONTROL_SCHEMA
            or value.get('status') != 'QUALIFIED_AUTHORED402_CYCLE_CONTROLS'
            or value.get('roles') != dict(positive='PASS', no_action='FAIL', wrong_action='FAIL')
            or value.get('model_calls') != 0 or value.get('new_simulations') != 0
            or value.get('source_use_outcome') != 'NOT_VALIDATED'
            or value.get('source_persona_outcome') != 'NOT_VALIDATED'):
        raise ValueError('Completed matched authored402 qualification required')
    references = [dict(role=row['role'], handoff=row['handoff']) for row in value['controls']]
    rows = [read_control(reference) for reference in references]
    check_records(rows)
    if value['condition'] != rows[0]['condition']:
        raise ValueError('Qualified native physical conditions changed')
    by_role = {row['role']: row for row in rows}
    if len(value['fresh_raw_audits']) != 3 or {r['role'] for r in value['fresh_raw_audits']} != set(by_role):
        raise ValueError('Missing independent pinned CPU re-audits')
    for recorded in value['controls']:
        expected = {k: v for k, v in by_role[recorded['role']].items()
                    if k not in ('condition', 'command', 'environment_overrides')}
        if recorded != expected:
            raise ValueError('Qualification evidence differs from actual terminal controls')
    for row in value['fresh_raw_audits']:
        checked(row['audit'])
        fresh, original = read(row['audit']['path']), read(by_role[row['role']]['raw_audit']['path'])
        if (fresh['status'] != 'RAW_NATIVE_CONTROL_RECHECK_PASS'
                or fresh['raw_score'] != original['raw_score']
                or fresh['trace'] != original['trace'] or fresh['task'] != by_role[row['role']]['task']
                or not fresh['checks'] or not all(v is True for v in fresh['checks'].values())):
            raise ValueError('Independent raw re-audit does not match original measurements')
    return value, by_role


def prepare(qualification, profile_file, output, *, source_root=ROOT):
    import arctic_g1_cycle_policy as policy
    from arctic_g1_cycle_session import physics_binding
    from v2d_profile_handoff import load_public_handoff
    source_root = Path(source_root).resolve(strict=True)
    qualified, roles = validate_qualification(qualification)
    positive = roles['positive']
    native_manifest = read(positive['manifest']['path'])
    native_job = read(positive['job']['path'])
    candidate = read(native_job['candidate_spec']['path'])
    profile, raw = load_public_handoff(profile_file, 402, source_root)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'profile_policy_input.json').write_bytes(raw)
    binding = output / 'profile_binding'
    index = read(source_root / 'motion_player/index.json')
    source = read(source_root / 'manifests/arctic.json')
    save(binding / 'motion_player/index.json', dict(samples=[r for r in index['samples'] if r['number'] == 402]))
    identity = candidate['source']['source_sample']['sample_id']
    save(binding / 'manifests/arctic.json', dict(samples=[r for r in source['samples'] if r['sample_id'] == identity]))
    snapshots = {}
    for relative in MODEL_FILES:
        # The unchanged broker also loads this validator directly relative to
        # its own script. Keep a byte-identical native copy at that path;
        # canonical native imports still come from the qualified producer.
        origin = (Path(native_manifest['producer_root']) if relative in DIRECT_FILES else source_root) / relative
        before = artifact(origin)
        if relative in DIRECT_FILES and before != native_manifest['files'][relative]:
            raise ValueError('Native direct-path broker validator changed')
        target = output / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, target)
        copied = artifact(target)
        if artifact(origin) != before or any(copied[k] != before[k] for k in ('bytes', 'sha256')):
            raise ValueError('Model source changed during immutable capture')
        snapshots[relative] = copied
    contract = dict(schema_version=VERSION, number=402, implementation=policy.IMPLEMENTATION,
        qualification=artifact(qualification), native_control_evidence=positive['job'],
        native_manifest=positive['manifest'], physics_binding=physics_binding(native_job),
        runtime=native_manifest['runtime'], runtime_files=native_manifest['runtime_files'],
        numeric_helpers=native_manifest['feedback_adapter'], material_diagnostic=native_manifest['material_diagnostic'],
        profile=artifact(output / 'profile_policy_input.json'),
        profile_binding_files=[artifact(p) for p in sorted(binding.rglob('*.json'))],
        model_sources=snapshots, original_mutable_root=str(source_root),
        model=policy.MODEL, reasoning_effort=policy.EFFORT, prompt_policy='v1', hints='disabled',
        budget=dict(max_decisions=policy.MAX_DECISIONS, max_actions=policy.MAX_ACTIONS, max_sim_seconds=policy.MAX_SIM_SECONDS),
        model_scope='One separately declared authored hinge cycle. No original source-use/persona or grasp outcome.',
        source_use_outcome='NOT_VALIDATED', source_persona_outcome='NOT_VALIDATED', designed_persona_outcome='N/A',
        model_private_engineering_plans='excluded_from_task_observations_spool_and_inference_directory')
    save(output / 'contract.json', contract)
    save(output / 'public_task.json', policy.build_task(candidate, positive['original_contract'], profile, artifact(output / 'contract.json')['sha256']))
    save(output / 'response_schema.json', policy.response_schema())
    for name in ('spool', 'inference'):
        (output / name).mkdir()
    return contract


def load_job(folder):
    """Called through the frozen loader before SimulationApp initialization."""
    from arctic_g1_cycle_loader import require_context
    require_context(folder, ('preflight', 'episode', 'worker', 'audit'))
    import arctic_g1_cycle_policy as policy
    from arctic_g1_cycle_session import physics_binding
    from v2d_profile_handoff import load_public_handoff
    import arctic_g1_articulation_run as native_worker
    folder = Path(folder).resolve(strict=True)
    contract = read(folder / 'contract.json')
    if (contract['schema_version'] != VERSION or contract['number'] != 402
            or contract['implementation'] != policy.IMPLEMENTATION
            or contract['model'] != policy.MODEL or contract['reasoning_effort'] != policy.EFFORT
            or contract['prompt_policy'] != 'v1' or contract['hints'] != 'disabled'):
        raise ValueError('Explicit authored402 model contract differs')
    if contract['budget'] != dict(max_decisions=policy.MAX_DECISIONS, max_actions=policy.MAX_ACTIONS, max_sim_seconds=policy.MAX_SIM_SECONDS):
        raise ValueError('Frozen model decision/action/time budget differs')
    if any(contract[key] != 'NOT_VALIDATED' for key in ('source_use_outcome', 'source_persona_outcome')):
        raise ValueError('Model job imports an original source success claim')
    if set(contract['model_sources']) != set(MODEL_FILES):
        raise ValueError('Model source closure differs')
    for relative, record in contract['model_sources'].items():
        if Path(record['path']) != folder / 'source_snapshot' / relative:
            raise ValueError('Model code is not inside its frozen source snapshot')
        checked(record)
    for record in [contract['qualification'], contract['native_manifest'], contract['native_control_evidence'],
                   contract['profile'], *contract['profile_binding_files'], *contract['runtime_files']]:
        checked(record)
    _, roles = validate_qualification(contract['qualification']['path'])
    anchor = roles['positive']
    if contract['native_manifest'] != anchor['manifest'] or contract['native_control_evidence'] != anchor['job']:
        raise ValueError('Model binds another qualified positive')
    native_job, candidate, frozen = native_worker.load_job(Path(anchor['job']['path']).parent, inspect_usd=False)
    if contract['physics_binding'] != physics_binding(native_job):
        raise ValueError('Model scene/reset/sensors/criteria differ from controls')
    manifest = read(contract['native_manifest']['path'])
    for relative in DIRECT_FILES:
        if any(contract['model_sources'][relative][key] != manifest['files'][relative][key] for key in ('bytes','sha256')):
            raise ValueError('Direct-path broker validator differs from unchanged native bytes')
    for key, native_key in [('runtime', 'runtime'), ('runtime_files', 'runtime_files'),
                            ('numeric_helpers', 'feedback_adapter'), ('material_diagnostic', 'material_diagnostic')]:
        if contract[key] != manifest[native_key]:
            raise ValueError('Model native runtime/helper/material observer changed')
    profile, _ = load_public_handoff(folder / 'profile_policy_input.json', 402, folder / 'profile_binding')
    task = policy.build_task(candidate, frozen, profile, artifact(folder / 'contract.json')['sha256'])
    if read(folder / 'public_task.json') != task or read(folder / 'response_schema.json') != policy.response_schema():
        raise ValueError('Frozen public model task/profile/schema differs')
    return contract, candidate, frozen, task, native_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qualification', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    contract = prepare(args.qualification, args.profile, args.out)
    print(json.dumps(dict(status='FROZEN_AUTHORED402_MODEL_JOB_NOT_EXECUTED', number=contract['number'], model_calls=0)))


if __name__ == '__main__':
    main()
