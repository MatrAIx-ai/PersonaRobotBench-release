"""Existing unified sign lifecycle with explicit qualified task-equivalence admission."""
import json
from pathlib import Path

import components_sign_humanoid_run as native
from components_sign_run import sha, write_json
from sign_source_equivalence import anchor_contract, kind_for, pin_native, validate_qualification, verify_cpu_equivalence

ROOT = Path(__file__).resolve().parents[1]
_prepare, _verify = native.prepare, native.verify


def prepare(args, out, runtime, root=ROOT):
    contract = json.loads(args.contract.read_text())
    validate_qualification(contract, root)
    if args.number != contract['native_adapter']['clip_id'] or args.mode != 'astra':
        raise ValueError('Source equivalence requires the exact opted-in target and Astra mode')
    job, manifest = _prepare(args, out, runtime, root)
    pin = pin_native(contract, root, job, manifest['external_hand_asset']['path'], manifest['robot_body_asset']['path'], runtime)
    write_json(job / 'source_equivalence_pin.json', pin)
    anchor = job / 'source_equivalence_anchor_contract.json'
    write_json(anchor, anchor_contract(root, kind_for(args.number)))
    target = job / 'configs/tasks' / args.contract.name
    admission = verify_cpu_equivalence(job, manifest, runtime, anchor, target)
    write_json(job / 'source_equivalence_admission.json', admission)
    for name in pin['modules']:
        manifest['frozen_source_hashes']['scripts/' + name] = sha(job / 'scripts' / name)
    for relative in ('source_equivalence_pin.json', 'source_equivalence_anchor_contract.json', 'source_equivalence_admission.json',
                     'source_equivalence_cpu_anchor/receipt.json', 'source_equivalence_cpu_target/receipt.json',
                     'source_equivalence_cpu_anchor/initial.usda', 'source_equivalence_cpu_target/initial.usda'):
        manifest['frozen_source_hashes'][relative] = sha(job / relative)
    old = str(job / 'scripts/components_sign_humanoid.py')
    if manifest['driver_command'].count(old) != 1:
        raise ValueError('Unexpected native sign command')
    manifest['driver_command'] = [str(job / 'scripts/components_sign_source_equivalence_astra.py') if token == old else token
                                  for token in manifest['driver_command']]
    manifest['qualified_source_equivalence_native'] = pin
    manifest['source_task_mechanics_admission'] = admission
    if contract.get('evaluation_scope') is not None:
        manifest['evaluation_scope'] = contract['evaluation_scope']
    manifest['source_persona_success'] = contract['source_persona_evaluation']
    write_json(job / 'prepared.json', manifest); write_json(out / 'protocol.json', manifest)
    return job, manifest


def verify(job, manifest):
    result = _verify(job, manifest)
    record = manifest['qualified_source_equivalence_native']['target_source_video']
    try:
        intact = sha(record['path']) == record['sha256']
    except OSError:
        intact = False
    result['exact_target_source_video'] = dict(intact=intact, changed_or_missing_paths=[] if intact else [record['path']])
    return result


def main():
    native.prepare, native.verify = prepare, verify
    native.main()


if __name__ == '__main__':
    main()
