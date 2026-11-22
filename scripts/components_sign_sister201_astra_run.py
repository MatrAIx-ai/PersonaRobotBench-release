"""Use the existing native launcher with a pinned SISTER201 Astra entrypoint."""
import json
from pathlib import Path

import components_sign_humanoid_run as native
from components_sign_run import sha, write_json
from sign_sister201_qualification import pin_native, validate_qualification

ROOT = Path(__file__).resolve().parents[1]
_prepare, _verify = native.prepare, native.verify


def prepare(args, out, runtime, root=ROOT):
    contract = json.loads(args.contract.read_text())
    validate_qualification(contract, root)
    if args.number != 201 or args.mode != 'astra':
        raise ValueError('Trusted SISTER201 bridge launcher requires exact clip201 Astra mode')
    job, manifest = _prepare(args, out, runtime, root)
    pin = pin_native(contract, root, job, manifest['external_hand_asset']['path'], manifest['robot_body_asset']['path'], runtime)
    write_json(job / 'sister201_native_pin.json', pin)
    for name in pin['modules']:
        manifest['frozen_source_hashes']['scripts/' + name] = sha(job / 'scripts' / name)
    manifest['frozen_source_hashes']['sister201_native_pin.json'] = sha(job / 'sister201_native_pin.json')
    old = str(job / 'scripts/components_sign_humanoid.py')
    if manifest['driver_command'].count(old) != 1:
        raise ValueError('Unexpected native command')
    manifest['driver_command'] = [str(job / 'scripts/components_sign_sister201_astra.py') if token == old else token
                                  for token in manifest['driver_command']]
    manifest['qualified_sister201_native'] = pin
    manifest['evaluation_scope'] = contract['evaluation_scope']
    manifest['source_persona_success'] = 'N/A'
    write_json(job / 'prepared.json', manifest)
    write_json(out / 'protocol.json', manifest)
    return job, manifest


def verify(job, manifest):
    return _verify(job, manifest)


def main():
    native.prepare, native.verify = prepare, verify
    native.main()


if __name__ == '__main__':
    main()
