"""Explicit CRY Astra launch with qualified mechanics and fresh CPU equality proof."""
import json
from pathlib import Path
import shutil

import components_sign_humanoid_run as native
from components_sign_run import sha, write_json
from sign_cry_qualification import (base_path, pin_native, validate_qualification, verify_cpu_equivalence)

ROOT = Path(__file__).resolve().parents[1]
_prepare, _verify = native.prepare, native.verify


def prepare(args, out, runtime, root=ROOT):
    contract = json.loads(args.contract.read_text())
    validate_qualification(contract, root)
    if args.number != contract['native_adapter']['clip_id'] or args.mode != 'astra':
        raise ValueError('Qualified CRY bridge requires exact opted-in target and Astra mode')
    job, manifest = _prepare(args, out, runtime, root)
    pin = pin_native(contract, root, job, manifest['external_hand_asset']['path'], manifest['robot_body_asset']['path'], runtime)
    write_json(job / 'cry_native_pin.json', pin)
    anchor = job / 'cry_anchor_control_contract.json'
    shutil.copy2(base_path(root, 255), anchor)
    target = job / 'configs/tasks' / args.contract.name
    admission = verify_cpu_equivalence(job, manifest, runtime, anchor, target)
    write_json(job / 'cry_task_mechanics_admission.json', admission)
    for name in pin['modules']:
        manifest['frozen_source_hashes']['scripts/' + name] = sha(job / 'scripts' / name)
    for relative in ('cry_native_pin.json', 'cry_anchor_control_contract.json', 'cry_task_mechanics_admission.json',
                     'cry_cpu_anchor/receipt.json', 'cry_cpu_target/receipt.json',
                     'cry_cpu_anchor/initial.usda', 'cry_cpu_target/initial.usda'):
        manifest['frozen_source_hashes'][relative] = sha(job / relative)
    old = str(job / 'scripts/components_sign_humanoid.py')
    if manifest['driver_command'].count(old) != 1:
        raise ValueError('Unexpected native CRY command')
    manifest['driver_command'] = [str(job / 'scripts/components_sign_cry_astra.py') if token == old else token
                                  for token in manifest['driver_command']]
    manifest['qualified_cry_native'] = pin
    manifest['cry_task_mechanics_admission'] = admission
    manifest['evaluation_scope'] = contract['evaluation_scope']
    manifest['source_persona_success'] = contract['source_persona_evaluation']
    write_json(job / 'prepared.json', manifest)
    write_json(out / 'protocol.json', manifest)
    return job, manifest


def verify(job, manifest):
    result = _verify(job, manifest)
    record = manifest['qualified_cry_native']['target_source_video']
    try:
        intact = sha(record['path']) == record['sha256']
    except OSError:
        intact = False
    result['cry_exact_source_video'] = dict(intact=intact, changed_or_missing_paths=[] if intact else [record['path']])
    return result


def main():
    native.prepare, native.verify = prepare, verify
    native.main()


if __name__ == '__main__':
    main()
