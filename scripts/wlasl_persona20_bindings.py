"""Export the original first-ten WLASL execution bindings; never launch a job."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path('/home/haichao/code/PersonaRobotBench-source-adapter-repair-20261113')
STAGING = Path('/home/haichao/code/persona_pilot_staging/validation_runs')
IDS = [313, 314, 317, 319, 320, 322, 329, 333, 335, 339]
COMMIT = '79a51979912287f4d30ce2cd5276bce867962c1d'


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Inputs:
    def __init__(self):
        self.hashes = {}

    def artifact(self, path, expected=None):
        path = Path(path).resolve()
        raw = path.read_bytes()
        value = hashlib.sha256(raw).hexdigest()
        require(expected is None or value == expected, 'Changed bound input: ' + str(path))
        require(str(path) not in self.hashes or self.hashes[str(path)] == value, 'Input changed while reading')
        self.hashes[str(path)] = value
        return {'path': str(path), 'sha256': value}

    def read(self, path, expected=None):
        ref = self.artifact(path, expected)
        raw = Path(ref['path']).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == ref['sha256'], 'Input changed before JSON parse')
        return json.loads(raw)

    def bound(self, ref):
        return self.artifact(ref['path'], ref['sha256']) if ref else None

    def verify(self):
        for path, value in list(self.hashes.items()):
            self.artifact(path, value)


def command_template(command):
    """Only relocate new outputs; historical output directories remain immutable."""
    result = list(command)
    for flag, token in [('--output-root', '{FRESH_OUTPUT_ROOT}'), ('--archive-root', '{FRESH_ARCHIVE_ROOT}')]:
        require(result.count(flag) == 1, 'Missing or duplicate output flag')
        result[result.index(flag) + 1] = token
    return result


def export(base, out):
    base, out = Path(base).resolve(), Path(out).resolve()
    require(not out.exists(), 'Fresh binding output required')
    inputs = Inputs()
    selection_path = ROOT / 'reports/v2d_persona20_20261114/wlasl/official10_selection01.json'
    selection = inputs.read(selection_path)
    require(selection['selected_ids'] == IDS and selection['historical_selected20'][:10] == IDS,
            'Official selection is not the original first ten')
    rows = []
    producer = None
    for number in IDS:
        package = STAGING / 'wlasl314_persona_pilot_20261114_run02' if number == 314 else base / f'clip{number}_run01'
        frozen_copy = ROOT / f'reports/v2d_persona20_20261114/wlasl/frozen_inputs01/clip{number}/plan.json'
        original_plan = inputs.artifact(frozen_copy)
        plan = inputs.read(package / 'plan.json', original_plan['sha256'])
        require(plan['clip_id'] == number and plan['producer_commit'] == COMMIT, 'Wrong plan source/producer')
        if producer is None:
            producer = Path(plan['producer'])
        require(Path(plan['producer']) == producer, 'Mixed producers')
        cases_ref = inputs.artifact(package / 'cases.json')
        cases = inputs.read(cases_ref['path'])['cases']
        require(len(cases) == 1 and cases[0]['clip_id'] == number, 'Foreign or multiple cases')
        case = cases[0]
        pinned = plan.get('input_hashes', {r['path']: r['sha256'] for r in plan.get('inputs', [])})
        require(pinned.get(cases_ref['path']) == cases_ref['sha256'], 'Cases are not pinned by the plan')
        profile = inputs.bound(plan['public_input'])
        require(case['profile_handoff'] == profile['path'], 'Case does not consume the planned profile')
        criteria = inputs.bound(plan.get('criteria', plan.get('private_criteria')))
        calibration = inputs.bound(plan['calibration'])
        cal = inputs.read(calibration['path'], calibration['sha256'])
        prepared = package / 'prepare' / ('001_' + case['name'])
        protocol_path = prepared / 'sign/protocol.json'
        protocol = inputs.read(protocol_path)
        require(protocol['clip_id'] == number and protocol['source_state']['commit'] == COMMIT,
                'Prepared source/producer differs')
        require(protocol['profile_handoff']['sha256'] == profile['sha256'], 'Prepared profile differs')
        inputs.artifact(prepared / 'public_context.json', profile['sha256'])
        task_contract = inputs.artifact(producer / case['contract'], protocol['contract_sha256'])
        require(task_contract['path'] == protocol['contract_source_path'], 'Prepared task contract differs')
        source_contract = inputs.read(task_contract['path'], task_contract['sha256'])
        require(source_contract['source_condition'] == plan['source_condition'], 'Source condition differs')
        command = plan.get('command', plan.get('actual_command'))
        require(command[command.index('--cases') + 1] == cases_ref['path'], 'Command substitutes cases')
        require(protocol['mode'] == 'astra' and protocol['max_model_requests'] == 6
                and plan['identity_retries'] == 0 and protocol['reasoning_effort'] == 'medium'
                and protocol['model'] == 'gpt-6-astra', 'Model scope differs')
        reference_path = Path(cal['reference']['path']) if 'reference' in cal else Path(cal['episode']).parent / 'protocol.json'
        reference_pin = cal.get('reference', {}).get('sha256') or cal['input_hashes'][str(reference_path)]
        reference = inputs.read(reference_path, reference_pin)
        require(reference['mode'] == 'positive', 'Reference is not the fixed positive control')
        qualification = inputs.bound(cal.get('qualification'))
        scene = inputs.artifact(reference_path.parent / 'episode/scene.json',
                                cal['input_hashes'][str(reference_path.parent / 'episode/scene.json')])
        request_ref = inputs.artifact(package / 'cpu_actor_request.json', pinned[str(package / 'cpu_actor_request.json')])
        request = inputs.read(request_ref['path'], request_ref['sha256'])
        public = inputs.read(profile['path'], profile['sha256'])
        require(request['profile_memory_context'] == public
                and request['source_conditioning_instruction'] == public['personalized_instruction'],
                'CPU actor request does not consume the exact public context')
        modules = {name: inputs.artifact(prepared / 'sign/job/scripts' / name,
                    protocol['frozen_source_hashes']['scripts/' + name]) for name in (
                    'components_sign_humanoid.py', 'components_sign_humanoid_scene.py',
                    'components_sign_humanoid_kinematics.py', 'components_sign_humanoid_metrics.py')}
        rows.append(dict(
            clip_id=number, dataset='wlasl', user_id='4', source_condition=plan['source_condition'],
            original_plan=inputs.artifact(package / 'plan.json'), retained_plan_copy=original_plan,
            cases=cases_ref, case_configuration=case, profile_handoff=profile,
            task_contract=task_contract, source_persona_criteria=criteria, private_calibration=calibration,
            persona_criterion_scope='PROSPECTIVE_DEVELOPMENT_SOURCE_HISTORY_CONSISTENCY',
            prepared_native_protocol=inputs.artifact(protocol_path),
            prepared_run=inputs.artifact(prepared / 'run.json'), cpu_actor_request=request_ref,
            scene_definition=dict(native_modules=modules, native_signature=cal['native_signature'],
                canonical_scene_sha256=cal['scene_sha256'], measured_reference_scene=scene,
                original_task_scene=source_contract.get('scene'),
                note='Fresh scene is authored by the pinned native builder and task contract; canonical geometry equality was checked at original preparation.'),
            controls=dict(reference_protocol=inputs.artifact(reference_path, reference_pin),
                reference_source=cal['reference_source'], reference_audit=inputs.bound(cal.get('reference_audit')),
                full_original_suite_qualification=qualification,
                scope='FULL_ORIGINAL_SUITE_WITH_FIXED_POSITIVE_REFERENCE' if qualification else
                      'EXPLICIT_ZERO_MODEL_POSITIVE_REFERENCE_ONLY; no full-negative qualification claimed',
                original_roles=source_contract['controls_required']),
            runtime=protocol['runtime'], max_model_requests=6, identity_retries=0,
            active_timeout_s=plan['active_timeout_s'], shared_lock=plan['shared_lock'],
            historical_actual_directory=plan['actual_directory'], reused_prior_trial=number == 314,
            historical_command=command, future_command_template=command_template(command),
            execution_route=dict(kind='SPECIFIED_FROZEN_PRODUCER', cwd=str(producer), commit=COMMIT,
                current_root_bridge_directly_verified=False,
                reason='All ten were prepared/executed with this clean immutable producer. Current-root bridge equivalence has not been asserted.',
                env={'PRB_ISAAC_LOCK': plan['shared_lock'], 'PYTHONDONTWRITEBYTECODE': '1',
                     **protocol['runtime']['process_thread_limits']}),
            future_scoring=dict(original_criterion_and_calibration_unchanged=True,
                historical_plan_is_single_use=True,
                requirement='Create a fresh derived execution/score plan for the new output path; retain every input pin and use the same private criterion/calibration. Do not run execute against the historical plan or overwrite its score directory.',
                original_worker=inputs.artifact(package / 'frozen_worker.py', pinned[str(package / 'frozen_worker.py')]) if number != 314 else
                    inputs.artifact(ROOT / 'scripts/wlasl_persona_pilot.py', pinned[str(ROOT / 'scripts/wlasl_persona_pilot.py')]))))
    require(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=producer, text=True).strip() == COMMIT,
            'Frozen producer commit changed')
    require(not subprocess.check_output(['git', 'status', '--porcelain'], cwd=producer, text=True),
            'Frozen producer is dirty')
    inputs.artifact(__file__)
    inputs.verify()
    result = dict(schema='wlasl.official10.execution_bindings.v1', selected_ids=IDS,
        official_selection=inputs.artifact(selection_path), producer=dict(root=str(producer), commit=COMMIT),
        rows=rows, verified_named_input_hashes=inputs.hashes, new_model_calls=0, new_simulations=0,
        scope='Binding export only. Future command templates require fresh output paths and a full original-plan input recheck; no actor or native job was started.')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    return {'path': str(out), 'sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
            'rows': len(rows), 'verified_named_inputs': len(inputs.hashes)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.base, args.out), indent=2))
