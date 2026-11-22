"""Run original HEAVY task controls on pinned mechanics, never an Astra episode."""
import argparse
import json
from pathlib import Path
import signal

import components_sign_humanoid_run as native
from bind_sign_source_contracts import IMMUTABLE_FIELDS
from components_runtime import resolve_runtime
from components_sign_run import request_stop, sha, write_json
from sign_history_amplitude_qualification import pin_qualified_native

ROOT = Path(__file__).resolve().parents[1]
BASE = 'configs/tasks/development/autsl_heavy_humanoid_v1_clip253.json'
REFERENCE = 'configs/tasks/persona_candidates/autsl_heavy_humanoid_v1_clip253_history_amplitude_v2_qualified.json'
REFERENCE_SHA256 = 'd610e20800ecaec49b600b6f51d2e90599170a539127e24384b0c895a8204720'
BASE_SHA256 = '47cecdd277e7864fa0f55a88a7f32223c2591dfc4a0ab565dedc839652087c79'
MODES = ('positive', 'positive_palms_toward_body_first', 'no_action', 'static_high', 'starts_low', 'raised_instead',
         'small_drop', 'lowered_and_raised_again', 'palms_down', 'wrong_handshape_s', 'sideways_instead', 'right_hand_only')
_prepare, _verify = native.prepare, native.verify


def prepare(args, out, runtime, root=ROOT):
    root = Path(root)
    if args.number != 253 or args.mode not in MODES or sha(args.contract) != BASE_SHA256:
        raise ValueError('Only exact-source253 original auxiliary task controls are admitted')
    contract = json.loads(args.contract.read_text())
    reference_path = root / REFERENCE
    if sha(reference_path) != REFERENCE_SHA256:
        raise ValueError('Pinned HEAVY253 native reference changed')
    reference = json.loads(reference_path.read_text())
    if any((k in contract) != (k in reference) or contract.get(k) != reference.get(k) for k in IMMUTABLE_FIELDS):
        raise ValueError('HEAVY task mechanics differ from retained qualified producer')
    job, manifest = _prepare(args, out, runtime, root)
    pin = pin_qualified_native(reference, root, job, manifest['external_hand_asset']['path'], manifest['robot_body_asset']['path'], runtime)
    pin.update(control_source_condition=contract['source_condition'], control_clip_id=253,
               scope='Native mechanics reuse only; no history candidate is installed and no source-persona score is inherited.')
    write_json(job / 'heavy_task_native_pin.json', pin)
    for name, digest in pin['modules'].items():
        manifest['frozen_source_hashes']['scripts/' + name] = digest
    manifest['frozen_source_hashes']['heavy_task_native_pin.json'] = sha(job / 'heavy_task_native_pin.json')
    old = str(job / 'scripts/components_sign_humanoid.py')
    if manifest['driver_command'].count(old) != 1:
        raise ValueError('Unexpected native HEAVY command')
    manifest['driver_command'] = [str(job / 'scripts/components_sign_heavy_task_control.py') if token == old else token for token in manifest['driver_command']]
    manifest['heavy_task_native_pin'] = pin
    manifest['source_persona_success'] = contract['source_persona_evaluation']
    write_json(job / 'prepared.json', manifest)
    write_json(out / 'protocol.json', manifest)
    return job, manifest


def verify(job, manifest):
    result = _verify(job, manifest)
    changed = [name for name, digest in manifest['heavy_task_native_pin']['modules'].items()
               if sha(Path(manifest['heavy_task_native_pin']['source_job']) / 'scripts' / name) != digest]
    result['retained_native_mechanics'] = dict(intact=not changed, changed_or_missing_paths=changed)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--number', type=int, choices=[253], default=253)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--contract', type=Path, default=ROOT / BASE)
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
        write_json(out / 'cpu_preparation.json', dict(status='PREPARED_NOT_EXECUTED', new_model_calls=0, input_integrity=integrity))
        return 0 if all(row['intact'] for row in integrity.values()) else 1
    return native.execute(args)


if __name__ == '__main__':
    raise SystemExit(main())
