"""Freeze and execute one scripted control or one Astra Medium episode of the fixed-base G1 dribble (v2d_dribble_g1.py).

Same lifecycle as components_sign_humanoid_run.py: an immutable output folder; the scripts, the task contract, the source
manifest and sample and the public profile handoff frozen into job/ and hashed; the scene, its build record, the criteria and
the robot asset (read through job/motion_player and the asset folder) hashed before and verified after the run; the shared
Isaac lock; for an episode, the Astra broker on this job's spool, drained at the end. Controls never call the model and are
not Astra trials.

usage: v2d_dribble_g1_run.py --number N --mode positive|<negative>|astra --out NEW_DIR [--profile-handoff policy_input.json]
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

from astra_process import terminate_group
from components_runtime import resolve_runtime, source_state
from components_sign_run import StopRequested, request_stop, sha, write_json
import v2d_dribble_g1 as dribble

ROOT = Path(__file__).resolve().parents[1]
MAX_REQUESTS = 8
DRIVER_TIMEOUT_S = 1800
BROKER_DRAIN_TIMEOUT_S = 60
ROBOT_ASSET = ROOT / 'supply_rack/assets/vendor/Isaac/Robots/Unitree/G1/g1.usd'


def task_key(number):
    return f'v2d_clip{number}_bounce_ball_g1'


def prepare(args, out, runtime, root=ROOT):
    """Snapshot code and inputs and attest their identity before any process starts."""
    root = Path(root).resolve()
    index = root / 'motion_player/index.json'
    sample = next((s for s in json.loads(index.read_text())['samples'] if s['number'] == args.number), None)
    if sample is None or sample['dataset'] != 'ntu120' or sample['action'] != 'bounce ball' or args.number not in dribble.CLIPS:
        raise ValueError(f'Clip {args.number} is not an NTU120 bounce ball clip of this route')
    contract = root / 'configs/tasks/ntu120_bounce_ball_g1_v1.json'
    source_manifest = root / 'manifests/ntu120.json'
    resources = [name for name in ('motion_player', 'persona_robot_bench', 'data') if (root / name).is_dir()]
    job = out / 'job'
    job.mkdir(exist_ok=False)
    (job / 'scripts').mkdir()
    for source in sorted((root / 'scripts').glob('*.py')):
        shutil.copy2(source, job / 'scripts' / source.name)
    for name in resources:
        (job / name).symlink_to(os.path.relpath(root / name, job), target_is_directory=True)
    frozen_contract = job / 'configs/tasks' / contract.name
    frozen_contract.parent.mkdir(parents=True)
    shutil.copy2(contract, frozen_contract)
    frozen_manifest = job / 'manifests' / source_manifest.name
    frozen_manifest.parent.mkdir()
    shutil.copy2(source_manifest, frozen_manifest)
    write_json(job / 'source_sample.json', sample)
    profile_record = frozen_profile = None
    if getattr(args, 'profile_handoff', None):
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
    scene_dir = dribble.SCENE_DIR.relative_to(dribble.ROOT)
    linked = {str(p): sha(root / p) for p in (scene_dir / 'initial.usda', scene_dir / 'build.json',
              dribble.SOURCE_GROUP.relative_to(dribble.ROOT) / 'initial.usda', dribble.SOURCE_GROUP.relative_to(dribble.ROOT) / 'scene.json',
              dribble.CRITERIA_PATH.relative_to(dribble.ROOT), Path('motion_player/task_models/shared/environment.usda'))}
    linked.update({str(p.relative_to(root)): sha(p) for name in ('persona_robot_bench',) for p in sorted((root / name).rglob('*.py'))})
    asset = {str(p.relative_to(ROBOT_ASSET.parent)): sha(p) for p in sorted(ROBOT_ASSET.parent.rglob('*')) if p.is_file()}
    driver = [str(job / 'scripts/v2d_dribble_g1.py'), 'run', '--number', str(args.number), '--mode', args.mode,
              '--out', str(out / 'episode')]
    if frozen_profile:
        driver += ['--profile-handoff', str(frozen_profile)]
    broker = None
    if args.mode == 'astra':
        driver += ['--planner-spool', str(out / 'spool')]
        broker = [str(runtime.python), str(job / 'scripts/astra_broker.py'), '--host', 'local', '--remote-spool', str(out / 'spool'),
                  '--work', str(out / 'inference'), '--reasoning-effort', 'medium', '--workers', '1', '--task-filter', task_key(args.number),
                  '--prompt-policy', 'v1', '--max-requests', str(MAX_REQUESTS), '--drain-file', str(out / 'broker.drain')]
    manifest = {
        'schema_version': 1, 'status': 'PREPARED_NOT_EXECUTED', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'clip_id': args.number, 'task_key': task_key(args.number), 'mode': args.mode, 'instruction_mode': 'described',
        'model': 'gpt-6-astra' if args.mode == 'astra' else None, 'reasoning_effort': 'medium' if args.mode == 'astra' else None,
        'trial_count': 1, 'max_model_requests': MAX_REQUESTS if args.mode == 'astra' else 0, 'driver_timeout_seconds': DRIVER_TIMEOUT_S,
        'source_persona_success': 'NOT_EVALUATED' if profile_record else 'N/A', 'designed_persona': None,
        'profile_handoff': profile_record, 'source_sample': sample, 'source_index_path': str(index), 'source_index_sha256': sha(index),
        'source_state': source_state(root), 'source_root': str(root), 'frozen_source_hashes': frozen,
        'linked_input_hashes': linked, 'contract_source_path': str(contract), 'contract_sha256': sha(frozen_contract),
        'source_manifest_path': str(source_manifest), 'source_manifest_sha256': sha(frozen_manifest),
        'robot_body_asset': {'path': str(ROBOT_ASSET), 'entrypoint_sha256': sha(ROBOT_ASSET), 'directory': str(ROBOT_ASSET.parent),
                             'directory_file_hashes': asset},
        'resource_symlinks': {name: str(root / name) for name in resources},
        'runtime': runtime.record(), 'driver_command': runtime.command(driver), 'broker_command': broker,
        'scope': ('Single fixed-base G1 dribble episode in the derived scene (floor restitution combine max, ball released at '
                  'the hand), scored by the unchanged authored object criteria; no source-persona claim.'),
        'notes': ['Controls never invoke the model and are not counted as Astra trials.',
                  'All model responses and physics/checker failures are retained without reference fallback.'],
    }
    write_json(job / 'prepared.json', manifest)
    write_json(out / 'protocol.json', manifest)
    return job, manifest


def verify(job, manifest):
    root = Path(manifest['source_root'])
    asset = manifest['robot_body_asset']
    groups = {'frozen_sources': [(job / k, v) for k, v in manifest['frozen_source_hashes'].items()],
              'linked_inputs': [(root / k, v) for k, v in manifest['linked_input_hashes'].items()],
              'source_index': [(Path(manifest['source_index_path']), manifest['source_index_sha256'])],
              'robot_body_asset_files': [(Path(asset['directory']) / k, v) for k, v in asset['directory_file_hashes'].items()]}
    result = {}
    for name, files in groups.items():
        changed = []
        for path, expected in files:
            try:
                intact = sha(path) == expected
            except OSError:
                intact = False
            if not intact:
                changed.append(str(path))
        result[name] = {'intact': not changed, 'changed_or_missing_paths': changed}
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--number', type=int, choices=dribble.CLIPS, required=True)
    parser.add_argument('--mode', choices=(*dribble.CONTROLS, 'astra'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--profile-handoff', type=Path,
                        help='Public persona_bridge V2D policy_input.json for this clip (build_v2d_handoff.py); frozen into the job')
    signal.signal(signal.SIGTERM, request_stop)
    raise SystemExit(execute(parser.parse_args()))


if __name__ == '__main__':
    main()
