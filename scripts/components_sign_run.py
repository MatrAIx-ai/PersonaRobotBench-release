"""Freeze and execute one bounded WLASL signing control or Astra Medium smoke.

This launcher does not turn a control trajectory into an Astra result. All modes
preserve their own immutable output directory and use the shared Isaac lock.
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
from component_assets import resolve_hand_asset
from components_runtime import resolve_runtime, source_state
import components_sign_generation as generation


ROOT = Path(__file__).resolve().parents[1]
TASK_KEY = 'v2d_clip358_sign_yes'
MODES = ('positive', 'no_action', 'open_hand', 'wrist_static', 'astra')
DRIVER_TIMEOUT_S = 1200
BROKER_DRAIN_TIMEOUT_S = 60


class StopRequested(Exception):
    def __init__(self, signum):
        super().__init__(f'Received signal {signum}')
        self.signum = signum


def request_stop(signum, _frame):
    raise StopRequested(signum)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def prepare(args, out, runtime, root=ROOT):
    """Snapshot code/config and attest input identity before starting processes."""
    root = Path(root).resolve()
    condition = getattr(args, 'generation_condition', None)
    generation.check_mode(args.mode, condition)
    contract = args.contract.expanduser().resolve()
    json.loads(contract.read_text())  # Fail before model inference on invalid JSON.
    source_manifest = root / 'manifests/wlasl.json'
    json.loads(source_manifest.read_text())
    asset = resolve_hand_asset(args.hand_asset, root=root)
    index = root / 'motion_player/index.json'
    sample = next((s for s in json.loads(index.read_text())['samples']
                   if s['number'] == args.number), None)
    if sample is None:
        raise ValueError(f'Clip {args.number} is missing from the source index')
    driver = root / 'scripts/components_sign.py'
    if not driver.is_file():
        raise FileNotFoundError(driver)
    resources = ['motion_player', 'persona_robot_bench']
    if (root / 'data').is_dir():
        resources.append('data')
    for name in resources:
        if not (root / name).is_dir():
            raise FileNotFoundError(root / name)

    job = out / 'job'
    job.mkdir(exist_ok=False)
    (job / 'scripts').mkdir()
    for source in sorted((root / 'scripts').glob('*.py')):
        shutil.copy2(source, job / 'scripts' / source.name)
    for name in resources:
        (job / name).symlink_to(os.path.relpath(root / name, job), target_is_directory=True)
    frozen_contract = job / 'configs/tasks/wlasl_yes_smoke.json'
    frozen_contract.parent.mkdir(parents=True)
    shutil.copy2(contract, frozen_contract)
    frozen_manifest = job / 'manifests/wlasl.json'
    frozen_manifest.parent.mkdir()
    shutil.copy2(source_manifest, frozen_manifest)
    write_json(job / 'source_sample.json', sample)
    generation_record = None
    if condition:
        generation_record = generation.experiment(condition, sha(frozen_contract))
        write_json(job / 'generation_experiment.json', generation_record)

    frozen_files = {str(p.relative_to(job)): sha(p)
                    for p in sorted((job / 'scripts').glob('*.py'))}
    frozen_files[str(frozen_contract.relative_to(job))] = sha(frozen_contract)
    frozen_files[str(frozen_manifest.relative_to(job))] = sha(frozen_manifest)
    frozen_files['source_sample.json'] = sha(job / 'source_sample.json')
    if generation_record:
        frozen_files['generation_experiment.json'] = sha(job / 'generation_experiment.json')
    # Input-only package links retain their actual code hashes. They are checked
    # again at exit; editing a linked dependency invalidates run reproducibility.
    input_code = {str(p.relative_to(root)): sha(p)
                  for name in ('persona_robot_bench', 'motion_player')
                  for p in sorted((root / name).rglob('*.py')) if p.is_file()}
    asset_files = {str(p.relative_to(asset.parent)): sha(p)
                   for p in sorted(asset.parent.rglob('*')) if p.is_file()}
    driver_arguments = [str(job / 'scripts/components_sign.py'),
                        '--number', str(args.number), '--mode', args.mode,
                        '--out', str(out / 'episode'),
                        '--contract', str(frozen_contract),
                        '--instruction-mode', args.instruction_mode,
                        '--hand-asset', str(asset)]
    if condition:
        driver_arguments += ['--generation-condition', condition]
    task_key = generation.TASK_KEY if condition else TASK_KEY
    broker_command = None
    if args.mode == 'astra':
        driver_arguments += ['--planner-spool', str(out / 'spool')]
        broker_command = [str(runtime.python), str(job / 'scripts/astra_broker.py'),
                          '--host', 'local', '--remote-spool', str(out / 'spool'),
                          '--work', str(out / 'inference'),
                          '--reasoning-effort', 'medium', '--workers', '1',
                          '--task-filter', task_key, '--prompt-policy', 'v1',
                          '--max-requests', '6', '--drain-file', str(out / 'broker.drain')]
    manifest = {
        'schema_version': 1, 'status': 'PREPARED_NOT_EXECUTED',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'clip_id': args.number, 'task_key': task_key, 'mode': args.mode,
        'instruction_mode': args.instruction_mode,
        'model': 'gpt-6-astra' if args.mode == 'astra' else None,
        'reasoning_effort': 'medium' if args.mode == 'astra' else None,
        'trial_count': 1, 'max_model_requests': 6 if args.mode == 'astra' else 0,
        'driver_timeout_seconds': DRIVER_TIMEOUT_S,
        'source_persona_success': 'N/A', 'designed_persona': None,
        'source_sample': sample, 'source_index_path': str(index),
        'source_index_sha256': sha(index), 'source_state': source_state(root),
        'source_root': str(root), 'frozen_source_hashes': frozen_files,
        'linked_input_code_hashes': input_code,
        'contract_source_path': str(contract), 'contract_sha256': sha(frozen_contract),
        'source_manifest_path': str(source_manifest),
        'source_manifest_sha256': sha(frozen_manifest),
        'external_hand_asset': {
            'path': str(asset), 'entrypoint_sha256': sha(asset),
            'directory': str(asset.parent), 'directory_file_hashes': asset_files,
            'scope': 'Files in the converted hand asset directory, including local payloads; not a claim about remote USD dependencies.',
        },
        'resource_symlinks': {name: str(root / name) for name in resources},
        'runtime': runtime.record(), 'driver_command': runtime.command(driver_arguments),
        'broker_command': broker_command,
        'scope': 'Single authored WLASL yes-sign component smoke; no source-persona or complete sign-recognition validation claim.',
        'notes': [
            'Controls never invoke the model and are not counted as Astra trials.',
            'All model responses and physics/checker failures are retained without reference fallback.',
            'No source identity/style attributes are inferred from appearance or recording conditions.',
        ],
    }
    if generation_record:
        manifest['generation_experiment'] = generation_record
        manifest['scope'] = 'Matched Astra gesture-prompt generation; fixed YES checker is a private motor diagnostic.'
    write_json(job / 'prepared.json', manifest)
    write_json(out / 'protocol.json', manifest)
    return job, manifest


def verify_inputs(job, manifest):
    root = Path(manifest['source_root'])
    asset_root = Path(manifest['external_hand_asset']['directory'])
    groups = {
        'frozen_sources': [(job / k, v) for k, v in manifest['frozen_source_hashes'].items()],
        'linked_input_code': [(root / k, v) for k, v in manifest['linked_input_code_hashes'].items()],
        'source_index': [(Path(manifest['source_index_path']), manifest['source_index_sha256'])],
        'asset_directory_files': [(asset_root / k, v) for k, v in
                                  manifest['external_hand_asset']['directory_file_hashes'].items()],
    }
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
    report = {'status': 'PREPARING', 'mode': args.mode, 'clip_id': args.number,
              'driver_exit': None, 'broker_exit': None, 'model_requested': args.mode == 'astra'}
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
                        broker_process = subprocess.Popen(
                            manifest['broker_command'], cwd=job, env=environment,
                            stdout=broker_log, stderr=subprocess.STDOUT, start_new_session=True)
                        time.sleep(.5)
                        if broker_process.poll() is not None:
                            raise RuntimeError('Astra broker exited during startup')
                    report['status'] = 'RUNNING'
                    driver_process = subprocess.Popen(
                        manifest['driver_command'], cwd=job, env=environment,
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
        # SimulationApp.close() can terminate with exit 0 after the driver has
        # recorded an exception. The episode report is authoritative for that
        # failure; semantic/motor diagnostic verdicts do not gate execution.
        verification_path = out / 'episode/verification.json'
        verification = json.loads(verification_path.read_text())
        if not isinstance(verification, dict):
            raise ValueError('Episode verification must be a JSON object')
        episode_ok = ('error' not in verification and
                      verification.get('physics_validation') == 'PASS_SCOPED')
        report['episode_verification'] = {
            'path': str(verification_path), 'sha256': sha(verification_path),
            'physics_validation': verification.get('physics_validation'),
            'has_error': 'error' in verification,
        }
        if 'error' in verification:
            report['episode_error'] = verification['error']
        execution_ok = (episode_ok and report['driver_exit'] == 0 and
                        (broker_process is None or report['broker_exit'] == 0) and
                        not report.get('broker_drain_timed_out') and not cleanup_errors)
        report['status'] = 'EXECUTED_CHECK_CHECKER_OUTPUT' if execution_ok else 'EXECUTION_FAILED'
        exit_code = 0 if execution_ok else 1
    except BaseException as exc:
        report['status'] = 'INTERRUPTED' if isinstance(exc, (KeyboardInterrupt, StopRequested)) else 'EXECUTION_FAILED'
        report['error'] = f'{type(exc).__name__}: {exc}'
        report['traceback'] = traceback.format_exc()
        exit_code = (128 + exc.signum if isinstance(exc, StopRequested)
                     else 130 if isinstance(exc, KeyboardInterrupt) else 1)
    finally:
        if manifest is not None:
            report['input_integrity'] = verify_inputs(job, manifest)
            if not all(item['intact'] for item in report['input_integrity'].values()):
                report['status'] = 'INVALID_INPUT_MUTATION'
                exit_code = 1
        report['cleanup_errors'] = cleanup_errors
        report['wall_seconds'] = time.monotonic() - start
        report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        report['launcher_exit'] = exit_code
        report['note'] = ('Launcher success means execution finished. Generation-task success is not evaluated; '
                          'the fixed YES motor checker is a separate diagnostic.'
                          if getattr(args, 'generation_condition', None) else
                          'Launcher success means execution finished; task success requires the episode checker output.')
        write_json(out / 'execution.json', report)
    print(json.dumps({'status': report['status'], 'output': str(out), 'launcher_exit': exit_code}))
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--number', type=int, choices=[358], default=358)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--contract', type=Path, default=ROOT / 'configs/tasks/wlasl_yes_smoke.json')
    parser.add_argument('--instruction-mode', choices=['described', 'gloss'], default='described')
    parser.add_argument('--generation-condition', choices=generation.CONDITIONS,
                        help='Matched Astra prompt experiment; only valid with --mode astra')
    parser.add_argument('--hand-asset', type=Path)
    signal.signal(signal.SIGTERM, request_stop)
    raise SystemExit(execute(parser.parse_args()))


if __name__ == '__main__':
    main()
