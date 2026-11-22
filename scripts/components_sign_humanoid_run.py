"""Freeze and execute one source-bound G1 + Sharpa sign control or Astra Medium episode.

Same lifecycle as components_sign_run.py: immutable output directory, frozen
scripts/contract/manifest, shared Isaac lock, broker drain and input-integrity
checks. Controls never call the model and are not Astra trials.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import traceback

from v2d_model_config import selected_identity
from astra_process import terminate_group
from component_assets import resolve_hand_asset
from components_runtime import resolve_runtime, source_state
from components_sign_humanoid import (CONTACT_CONTROL_NAMES, CONTROLS, MOTION_CONTROL_NAMES, SEQUENCE_CONTROL_NAMES, SITE_CONTROL_NAMES,
                                      STROKE_CONTROL_NAMES, SWING_CONTROL_NAMES, TWIST_CONTROL_NAMES,
                                       OPENING_CONTROL_NAMES, SHAKE_CONTROL_NAMES, CIRCLE_CONTROL_NAMES, LOCATION_HOLD_CONTROL_NAMES,
                                      FACE_STROKE_CONTROL_NAMES, REST_CONTROL_NAMES,
                                      TWO_CIRCLE_CONTROL_NAMES, ORBIT_CONTROL_NAMES,
                                      DEPART_CONTROL_NAMES, FOREARM_CONTROL_NAMES, ALTERNATE_CONTROL_NAMES, FOREARM_REST_CONTROL_NAMES,
                                      HIGH_REST_CONTROL_NAMES, PALM_STROKE_CONTROL_NAMES, ARC_MEET_CONTROL_NAMES,
                                      TURN_AWAY_CONTROL_NAMES, HANDSHAPE_FACE_STROKE_CONTROL_NAMES, SQUEEZE_CONTROL_NAMES,
                                      LATERAL_SHAKE_CONTROL_NAMES, PALM_OFFER_CONTROL_NAMES, LOWER_CONTROL_NAMES, SITE_CARRY_CONTROL_NAMES,
                                      POINT_STROKE_CONTROL_NAMES, WRIST_CROSS_CONTROL_NAMES, SIGN_LANGUAGES, HISTORY_AMPLITUDE_CONTROL_NAMES)
from components_sign_humanoid_scene import G1_ASSET, HAND_ASSET
from components_sign_run import StopRequested, request_stop, sha, verify_inputs, write_json

ROOT = Path(__file__).resolve().parents[1]
MODES = tuple(dict.fromkeys((*CONTROLS, *CONTACT_CONTROL_NAMES, *SEQUENCE_CONTROL_NAMES, *STROKE_CONTROL_NAMES, *MOTION_CONTROL_NAMES, *SITE_CONTROL_NAMES, *SWING_CONTROL_NAMES, *TWIST_CONTROL_NAMES,
                     *OPENING_CONTROL_NAMES, *SHAKE_CONTROL_NAMES, *CIRCLE_CONTROL_NAMES, *LOCATION_HOLD_CONTROL_NAMES,
                     *FACE_STROKE_CONTROL_NAMES, *REST_CONTROL_NAMES, *TWO_CIRCLE_CONTROL_NAMES,
                     *ORBIT_CONTROL_NAMES, *DEPART_CONTROL_NAMES, *FOREARM_CONTROL_NAMES, *ALTERNATE_CONTROL_NAMES,
                     *FOREARM_REST_CONTROL_NAMES, *HIGH_REST_CONTROL_NAMES, *PALM_STROKE_CONTROL_NAMES, *ARC_MEET_CONTROL_NAMES,
                     *TURN_AWAY_CONTROL_NAMES, *HANDSHAPE_FACE_STROKE_CONTROL_NAMES, *SQUEEZE_CONTROL_NAMES,
                     *LATERAL_SHAKE_CONTROL_NAMES, *PALM_OFFER_CONTROL_NAMES, *LOWER_CONTROL_NAMES, *SITE_CARRY_CONTROL_NAMES,
                     *POINT_STROKE_CONTROL_NAMES, *WRIST_CROSS_CONTROL_NAMES, *HISTORY_AMPLITUDE_CONTROL_NAMES, 'astra')))
SIGN_DATASETS = tuple(SIGN_LANGUAGES)  # the released sign datasets the driver runs (WLASL, AUTSL)
CONTRACT = 'configs/tasks/wlasl_yes_humanoid_v2.json'


def task_key(number, gloss='yes'):
    return f'v2d_clip{number}_sign_{gloss}_humanoid'


def default_contract(number):
    """Clip 358 uses the base contract; other clips use their derived contract."""
    return ROOT / (CONTRACT if number == 358 else f'configs/tasks/wlasl_yes_humanoid_v2_clip{number}.json')


TASK_KEY = task_key(358)
MAX_REQUESTS = 6
DRIVER_TIMEOUT_S = 1800
BROKER_DRAIN_TIMEOUT_S = 60


def prepare(args, out, runtime, root=ROOT):
    """Snapshot code/config and attest input identity before starting processes."""
    root = Path(root).resolve()
    contract = args.contract.expanduser().resolve()
    contract_value = json.loads(contract.read_text())
    gloss = contract_value['source_condition']['semantic_action']
    if contract_value.get('source_persona_candidate') is not None:
        from sign_history_amplitude import validate_candidate
        validate_candidate(contract_value, root, verify_sources=True)
    hand = resolve_hand_asset(args.hand_asset or HAND_ASSET, root=root)
    g1 = Path(args.g1_asset or G1_ASSET).resolve()
    index = root / 'motion_player/index.json'
    sample = next((s for s in json.loads(index.read_text())['samples'] if s['number'] == args.number), None)
    if sample is None:
        raise ValueError(f'Clip {args.number} is missing from the source index')
    if sample['dataset'] not in SIGN_DATASETS:
        raise ValueError(f"Clip {args.number} is a {sample['dataset']} sample; this runner takes {sorted(SIGN_DATASETS)} signs")
    source_manifest = root / f"manifests/{sample['dataset']}.json"  # the released manifest of the clip's own dataset
    json.loads(source_manifest.read_text())
    resources = [name for name in ('motion_player', 'persona_robot_bench', 'data') if (root / name).is_dir()]

    job = out / 'job'
    job.mkdir(exist_ok=False)
    (job / 'scripts').mkdir()
    for source in sorted((root / 'scripts').glob('*.py')):
        shutil.copy2(source, job / 'scripts' / source.name)
    native_pin = None
    if contract_value.get('source_persona_candidate', {}).get('primary_score_opt_in'):
        from sign_history_amplitude_qualification import pin_qualified_native
        native_pin = pin_qualified_native(contract_value, root, job, hand, g1, runtime)
    for name in resources:
        (job / name).symlink_to(os.path.relpath(root / name, job), target_is_directory=True)
    frozen_contract = job / 'configs/tasks' / contract.name
    frozen_contract.parent.mkdir(parents=True)
    shutil.copy2(contract, frozen_contract)
    frozen_manifest = job / 'manifests' / source_manifest.name
    frozen_manifest.parent.mkdir()
    shutil.copy2(source_manifest, frozen_manifest)
    write_json(job / 'source_sample.json', sample)
    profile_record, frozen_profile = None, None
    if getattr(args, 'profile_handoff', None):
        # Bound to this clip's released user and query before anything runs (lead's validator, contact route).
        from v2d_profile_handoff import load_public_handoff
        data, raw = load_public_handoff(args.profile_handoff, args.number, root)
        frozen_profile = job / 'profile_policy_input.json'
        frozen_profile.write_bytes(raw)
        profile_record = {'file': frozen_profile.name, 'source_path': str(Path(args.profile_handoff).resolve()),
                          'sha256': hashlib.sha256(raw).hexdigest(), 'support_count': len(data['support']),
                          'scope': 'Public source context added to every model request; private criteria never enter the job'}

    frozen = {str(p.relative_to(job)): sha(p) for p in sorted((job / 'scripts').glob('*.py'))}
    for path in (frozen_contract, frozen_manifest, job / 'source_sample.json', *([frozen_profile] if frozen_profile else [])):
        frozen[str(path.relative_to(job))] = sha(path)
    input_code = {str(p.relative_to(root)): sha(p) for name in ('persona_robot_bench', 'motion_player')
                  for p in sorted((root / name).rglob('*.py')) if p.is_file()}
    assets = {}
    for label, entry in (('hand', hand), ('g1', g1)):
        assets[label] = {'path': str(entry), 'entrypoint_sha256': sha(entry), 'directory': str(entry.parent),
                         'directory_file_hashes': {str(p.relative_to(entry.parent)): sha(p) for p in sorted(entry.parent.rglob('*')) if p.is_file()}}
    driver = [str(job / 'scripts/components_sign_humanoid.py'), '--number', str(args.number), '--mode', args.mode,
              '--out', str(out / 'episode'), '--contract', str(frozen_contract), '--instruction-mode', args.instruction_mode,
              '--hand-asset', str(hand), '--g1-asset', str(g1)]
    if frozen_profile:
        driver += ['--profile-handoff', str(frozen_profile)]
    model, effort = selected_identity()
    broker = None
    if args.mode == 'astra':
        driver += ['--planner-spool', str(out / 'spool')]
        broker = [str(runtime.python), str(job / 'scripts/astra_broker.py'), '--host', 'local', '--remote-spool', str(out / 'spool'),
                  '--work', str(out / 'inference'), '--reasoning-effort', effort, '--workers', '1', '--task-filter', task_key(args.number, gloss),
                  '--prompt-policy', 'v1', '--max-requests', str(MAX_REQUESTS), '--drain-file', str(out / 'broker.drain')]
    manifest = {
        'schema_version': 1, 'status': 'PREPARED_NOT_EXECUTED', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'clip_id': args.number, 'task_key': task_key(args.number, gloss), 'mode': args.mode, 'instruction_mode': args.instruction_mode,
        'model': model if args.mode == 'astra' else None, 'reasoning_effort': effort if args.mode == 'astra' else None,
        'trial_count': 1, 'max_model_requests': MAX_REQUESTS if args.mode == 'astra' else 0,
        'driver_timeout_seconds': DRIVER_TIMEOUT_S, 'source_persona_success': 'NOT_EVALUATED' if profile_record else 'N/A',
        'designed_persona': None, 'profile_handoff': profile_record,
        'source_sample': sample, 'source_index_path': str(index), 'source_index_sha256': sha(index),
        'source_state': source_state(root), 'source_root': str(root), 'frozen_source_hashes': frozen,
        'linked_input_code_hashes': input_code, 'contract_source_path': str(contract), 'contract_sha256': sha(frozen_contract),
        'source_manifest_path': str(source_manifest), 'source_manifest_sha256': sha(frozen_manifest),
        'external_hand_asset': assets['hand'], 'robot_body_asset': assets['g1'],
        'resource_symlinks': {name: str(root / name) for name in resources},
        'runtime': runtime.record(), 'driver_command': runtime.command(driver), 'broker_command': broker,
        'scope': (f"Single scoped {sample['dataset'].upper()} {gloss.upper()} humanoid component episode; "
                  'no source-persona or complete sign-recognition claim.'),
        'notes': ['Controls never invoke the model and are not counted as Astra trials.',
                  'All model responses and physics/checker failures are retained without reference fallback.',
                  'No source identity/style attributes are inferred from appearance or recording conditions.'],
    }
    if native_pin is not None:
        manifest['qualified_native_implementation'] = native_pin
        manifest['new_source_persona_criterion'] = dict(schema=contract_value['source_persona_candidate']['schema'],
            criterion_sha256=contract_value['source_persona_candidate']['criterion_sha256'],
            qualification=contract_value['source_persona_candidate']['qualification'],
            scope='New whole-recording history-amplitude criterion; original persona rules remain pending.')
    write_json(job / 'prepared.json', manifest)
    write_json(out / 'protocol.json', manifest)
    return job, manifest


def verify(job, manifest):
    result = verify_inputs(job, manifest)
    body = manifest['robot_body_asset']
    changed = []
    for name, expected in body['directory_file_hashes'].items():
        try:
            intact = sha(Path(body['directory']) / name) == expected
        except OSError:
            intact = False
        if not intact:
            changed.append(str(Path(body['directory']) / name))
    result['robot_body_asset_files'] = {'intact': not changed, 'changed_or_missing_paths': changed}
    return result


def execute(args):
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = {'status': 'PREPARING', 'mode': args.mode, 'clip_id': args.number, 'driver_exit': None, 'broker_exit': None,
              'model_requested': args.mode == 'astra'}
    driver_process = broker_process = None
    job = manifest = None
    cleanup_errors = []
    exit_code = 1
    try:
        runtime = resolve_runtime(ROOT)
        job, manifest = prepare(args, out, runtime, root=ROOT)
        environment = runtime.environment(job)
        with runtime.lock():
            with (out / 'physics.log').open('x') as physics_log:
                broker_log = None
                try:
                    if args.mode == 'astra':
                        broker_log = (out / 'broker.log').open('x')
                        broker_process = subprocess.Popen(manifest['broker_command'], cwd=job, env=environment,
                                                          stdout=broker_log, stderr=subprocess.STDOUT, start_new_session=True)
                        time.sleep(.5)
                        if broker_process.poll() is not None:
                            raise RuntimeError('Astra broker exited during startup')
                    report['status'] = 'RUNNING'
                    driver_process = subprocess.Popen(manifest['driver_command'], cwd=job, env=environment,
                                                      stdout=physics_log, stderr=subprocess.STDOUT, start_new_session=True)
                    driver_process.wait(timeout=DRIVER_TIMEOUT_S)
                finally:
                    if driver_process is not None:
                        try:
                            terminate_group(driver_process)
                        except Exception as exc:
                            cleanup_errors.append(f'Driver cleanup: {type(exc).__name__}: {exc}')
                        report['driver_exit'] = driver_process.returncode
                    if broker_process is not None:
                        (out / 'broker.drain').touch()
                        try:
                            broker_process.wait(timeout=BROKER_DRAIN_TIMEOUT_S)
                        except subprocess.TimeoutExpired:
                            report['broker_drain_timed_out'] = True
                        finally:
                            try:
                                terminate_group(broker_process)
                            except Exception as exc:
                                cleanup_errors.append(f'Broker cleanup: {type(exc).__name__}: {exc}')
                            report['broker_exit'] = broker_process.returncode
                    if broker_log is not None:
                        broker_log.close()
        execution_ok = (report['driver_exit'] == 0 and (broker_process is None or report['broker_exit'] == 0)
                        and not report.get('broker_drain_timed_out') and not cleanup_errors)
        report['status'] = 'EXECUTED_CHECK_CHECKER_OUTPUT' if execution_ok else 'EXECUTION_FAILED'
        exit_code = 0 if execution_ok else 1
    except BaseException as exc:
        report['status'] = 'INTERRUPTED' if isinstance(exc, (KeyboardInterrupt, StopRequested)) else 'EXECUTION_FAILED'
        report['error'] = f'{type(exc).__name__}: {exc}'
        report['traceback'] = traceback.format_exc()
        exit_code = (128 + exc.signum if isinstance(exc, StopRequested) else 130 if isinstance(exc, KeyboardInterrupt) else 1)
    finally:
        if manifest is not None:
            report['input_integrity'] = verify(job, manifest)
            if not all(item['intact'] for item in report['input_integrity'].values()):
                report['status'] = 'INVALID_INPUT_MUTATION'
                exit_code = 1
        report['cleanup_errors'] = cleanup_errors
        report['wall_seconds'] = time.monotonic() - start
        report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        report['launcher_exit'] = exit_code
        report['note'] = 'Launcher success means execution finished; task success requires the episode checker output.'
        write_json(out / 'execution.json', report)
    print(json.dumps({'status': report['status'], 'output': str(out), 'launcher_exit': exit_code}))
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--number', type=int, default=358)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--contract', type=Path, help='Default: the base contract for 358, else wlasl_yes_humanoid_v2_clip<number>.json')
    parser.add_argument('--instruction-mode', choices=['described', 'gloss'], default='described')
    parser.add_argument('--profile-handoff', type=Path,
                        help='Public persona_bridge V2D policy_input.json for this clip (build_v2d_handoff.py); frozen into the job')
    parser.add_argument('--hand-asset', type=Path)
    parser.add_argument('--g1-asset', type=Path)
    signal.signal(signal.SIGTERM, request_stop)
    args = parser.parse_args()
    args.contract = args.contract or default_contract(args.number)
    raise SystemExit(execute(args))


if __name__ == '__main__':
    main()
