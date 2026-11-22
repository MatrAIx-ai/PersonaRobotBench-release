"""Freeze one SISTER201 development control; use the shared native runtime/lock."""
import argparse
import json
from pathlib import Path
import signal

import components_sign_humanoid_run as native
from components_sign_sister201 import MODES
from components_runtime import resolve_runtime
from components_sign_run import request_stop, sha, write_json
from sign_sister201 import validate_contract

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = ROOT / 'configs/tasks/development/autsl_sister_humanoid_clip201_manual_v1.json'
_prepare, _verify = native.prepare, native.verify


def prepare(args, out, runtime, root=ROOT):
    contract = json.loads(args.contract.read_text())
    validate_contract(contract)
    if args.number != 201 or args.mode not in MODES:
        raise ValueError('Only exact clip201 development controls are admitted')
    external = []
    for record in [contract['source_video'], *contract['evidence_bindings']]:
        path = Path(record['path'])
        if not path.is_absolute():
            path = Path(root) / path
        if sha(path) != record['sha256']:
            raise ValueError(f'Changed source/evidence: {path}')
        external.append({'path': str(path.resolve()), 'sha256': record['sha256']})
    job, manifest = _prepare(args, out, runtime, root)
    old = str(job / 'scripts/components_sign_humanoid.py')
    if manifest['driver_command'].count(old) != 1:
        raise ValueError('Unexpected native driver command')
    manifest['driver_command'] = [str(job / 'scripts/components_sign_sister201.py') if token == old else token
                                  for token in manifest['driver_command']]
    manifest['sister201_external_evidence'] = external
    manifest['scope'] = contract['scope']
    manifest['evaluation_scope'] = contract['evaluation_scope']
    manifest['source_persona_success'] = 'N/A'
    write_json(job / 'prepared.json', manifest)
    write_json(out / 'protocol.json', manifest)
    return job, manifest


def verify(job, manifest):
    result = _verify(job, manifest)
    changed = []
    for record in manifest['sister201_external_evidence']:
        try:
            intact = sha(record['path']) == record['sha256']
        except OSError:
            intact = False
        if not intact:
            changed.append(record['path'])
    result['sister201_external_evidence'] = {'intact': not changed, 'changed_or_missing_paths': changed}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--number', type=int, choices=[201], default=201)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--contract', type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument('--instruction-mode', choices=['described'], default='described')
    parser.add_argument('--hand-asset', type=Path)
    parser.add_argument('--g1-asset', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    native.prepare, native.verify = prepare, verify
    if args.prepare_only:
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
        job, manifest = prepare(args, out, resolve_runtime(ROOT))
        integrity = verify(job, manifest)
        write_json(out / 'cpu_preparation.json', dict(status='PREPARED_NOT_EXECUTED', new_model_calls=0,
                                                    input_integrity=integrity))
        return 0 if all(row['intact'] for row in integrity.values()) else 1
    return native.execute(args)


if __name__ == '__main__':
    raise SystemExit(main())
