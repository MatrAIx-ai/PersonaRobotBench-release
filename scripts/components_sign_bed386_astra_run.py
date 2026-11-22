"""Existing sign lifecycle with a qualified exact386 placement worker."""
import copy
import json
from pathlib import Path
import subprocess

import components_sign_humanoid_run as native
from components_sign_run import sha, write_json
from sign_bed386_qualification import pin_native, validate_qualification

ROOT = Path(__file__).resolve().parents[1]
_prepare, _verify = native.prepare, native.verify


def prepare(args, out, runtime, root=ROOT):
    contract = json.loads(args.contract.read_text())
    q = validate_qualification(contract, root)
    if args.number != 386 or args.mode != 'astra':
        raise ValueError('Qualified BED route requires exact386 Astra mode')
    args = copy.copy(args)
    for field,label in (('hand_asset','external_hand_asset'),('g1_asset','robot_body_asset')):
        expected = q['native_signature']['assets'][label]['path']
        supplied = getattr(args, field, None)
        if supplied is not None:
            asset = q['native_signature']['assets'][label]
            supplied = Path(supplied).resolve()
            actual = {str(p.relative_to(supplied.parent)): sha(p)
                      for p in supplied.parent.rglob('*') if p.is_file()}
            if sha(supplied) != asset['entrypoint_sha256'] or actual != asset['directory_file_hashes']:
                raise ValueError('Qualified BED asset override differs')
        setattr(args, field, Path(expected))
    job, manifest = _prepare(args, out, runtime, root)
    pin = pin_native(contract, root, job, manifest, runtime)
    write_json(job / 'bed386_native_pin.json', pin)
    for name,h in pin['files'].items(): manifest['frozen_source_hashes']['scripts/' + name] = h
    manifest['frozen_source_hashes']['bed386_native_pin.json'] = sha(job / 'bed386_native_pin.json')
    old = str(job / 'scripts/components_sign_humanoid.py')
    if manifest['driver_command'].count(old) != 1: raise ValueError('Unexpected BED driver command')
    worker = job / 'scripts/components_sign_bed386_astra.py'
    manifest['driver_command'] = [str(worker) if v == old else v for v in manifest['driver_command']]
    manifest['qualified_bed386_native'] = dict(qualification=pin['qualification'], files=pin['files'], modules=pin['modules'])
    manifest['source_persona_success'] = 'N/A'
    write_json(job / 'prepared.json', manifest)
    with (job / 'bed386_cpu_preflight.log').open('x') as log:
        subprocess.run([str(runtime.python), '-B', str(worker), '--preflight', '--cpu-out', str(job / 'bed386_cpu')],
            cwd=job, env=runtime.environment(job), stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
    for relative in ('bed386_cpu/receipt.json', 'bed386_cpu/initial.usda'):
        manifest['frozen_source_hashes'][relative] = sha(job / relative)
    write_json(job / 'prepared.json', manifest); write_json(out / 'protocol.json', manifest)
    return job, manifest


def verify(job, manifest):
    result = _verify(job, manifest)
    item = json.loads((Path(job) / 'bed386_native_pin.json').read_text())['source_video']
    try: intact = sha(item['path']) == item['sha256']
    except OSError: intact = False
    result['exact_bed386_source_video'] = dict(intact=intact, changed_or_missing_paths=[] if intact else [item['path']])
    return result


def main():
    native.prepare, native.verify = prepare, verify
    native.main()


if __name__ == '__main__': main()
