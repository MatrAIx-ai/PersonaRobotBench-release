#!/usr/bin/env python3
"""Bounded, serial, zero-model acceptance checks for repaired native adapters.

    python scripts/runtime_smoke.py run --isaac-python /path/to/isaacsim/python.sh \
        --tasks 8,20,23,27,44,56 --out outputs/native_smoke/new_attempt

This is a native API/contact/reset probe, not task-solving evidence or a success
rate. Every selected task uses all its authored personas, seed100, CPU physics,
the public minimal experience and two CPU threads. Failed runs are retained.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import runtime_doctor

GIB = 1024 ** 3
TASKS = (8, 20, 23, 27, 44, 56)
GUARD = ROOT / 'validation/repository_triage_20261017/memory_guard.py'
EXPERIENCE = ROOT / 'scripts/model_physics_minimal.kit'
STARTUP_SECONDS = 90
WALL_SECONDS = 120
SOURCE_FILES = ('scripts/runtime_smoke.py', 'scripts/runtime_doctor.py',
    'persona_robot_bench/sim/startup.py', 'persona_robot_bench/sim/rollout.py',
    'persona_robot_bench/sim/isaac_backend.py', 'persona_robot_bench/control/skills.py',
    'persona_robot_bench/external_controller.py', 'persona_robot_bench/env.py',
    'scripts/setup_task_isaac.py', 'scripts/behavior_task_isaac.py',
    'persona_robot_bench/physics_report.py', 'tasks/laundry_organization/task_logic.py')
REQUIRED_IMPORTS = ('persona_robot_bench.sim.startup', 'persona_robot_bench.sim.rollout',
    'persona_robot_bench.sim.isaac_backend', 'persona_robot_bench.control.skills',
    'persona_robot_bench.env', 'task.native', 'runtime_adapter')


def now(): return datetime.now(timezone.utc).isoformat()


def json_default(value):
    if hasattr(value, 'tolist'): return value.tolist()
    if isinstance(value, Path): return str(value)
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False, default=json_default))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False, default=json_default) + '\n')
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def read(path): return json.loads(Path(path).read_text())


def artifact(path):
    path = Path(path).resolve()
    with path.open('rb') as stream: digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'path': str(path), 'sha256': digest}


def require(condition, message):
    if not condition: raise RuntimeError(message)


def source_manifest(tasks):
    """Bind implementation/configuration and selected scenes; no asset-tree scan."""
    from persona_robot_bench import load_task
    from persona_robot_bench.task_api import scene_path
    files = {ROOT / name for name in SOURCE_FILES} | {EXPERIENCE, GUARD}
    for directory in (ROOT / 'persona_robot_bench', ROOT / 'scripts'):
        files.update(directory.rglob('*.py'))
    for number in tasks:
        task = load_task(number)
        files.update(task.root.glob('*.py')); files.update((task.root / 'config').glob('*.json'))
        files.add(scene_path(task.entry, task.config))
    return {'schema': 'persona_robot_bench.runtime_smoke_source/1', 'root': str(ROOT),
        'files': [artifact(path) for path in sorted(files)], 'created_at': now()}


def verify_source_manifest(path, expected=None):
    if expected is not None: require(artifact(path) == expected, 'Smoke source manifest changed')
    value = read(path)
    require(value.get('schema') == 'persona_robot_bench.runtime_smoke_source/1' and value.get('root') == str(ROOT),
        'Smoke source manifest belongs to another checkout')
    files = {}
    for item in value.get('files', []):
        file = Path(item['path']).resolve()
        require(file.is_relative_to(ROOT) and 'outputs' not in file.relative_to(ROOT).parts and item == artifact(file)
            and str(file) not in files, 'Smoke source/configuration changed during validation')
        files[str(file)] = item
    require(str(Path(__file__).resolve()) in files and str(EXPERIENCE) in files and str(GUARD) in files,
        'Smoke source manifest lacks its worker/experience/guard')
    return files


def verify_worker_sources(worker, expected_manifest, files):
    require(worker.get('source_manifest') == expected_manifest and isinstance(worker.get('imports'), dict)
        and set(REQUIRED_IMPORTS).issubset(worker['imports']), 'Worker lacks bound native import evidence')
    for name, item in worker['imports'].items():
        require(files.get(item.get('path')) == item, 'Worker imported a different source revision')
        if name in REQUIRED_IMPORTS[:5]:
            require(Path(item['path']) == ROOT / (name.replace('.', '/') + '.py'), 'Worker imported a different source module')
    if 'scene' in worker:
        require(files.get(worker['scene'].get('path')) == worker['scene'], 'Worker loaded a different authored scene revision')


def task_numbers(value):
    try: result = [int(v) for v in value.split(',')]
    except ValueError as error: raise argparse.ArgumentTypeError('Expected comma-separated task numbers') from error
    if not result or len(result) != len(set(result)) or any(v not in TASKS for v in result):
        raise argparse.ArgumentTypeError('Select unique task numbers from 8,20,23,27,44,56')
    return result


def official_launcher(path):
    requested = Path(path).expanduser().absolute()
    require(not requested.is_symlink() and requested.name == 'python.sh'
            and '.runtime' not in requested.parts and 'outputs' not in requested.parts,
            'Use the official installed Isaac python.sh, not a benchmark runtime/output wrapper')
    resolved = requested.resolve()
    require(resolved.is_file() and os.access(resolved, os.X_OK)
            and (resolved.parent / 'setup_python_env.sh').is_file(),
            'Official Isaac python.sh and adjacent setup_python_env.sh are required')
    return resolved


def clean_environment(environment=None):
    """No inference provider is imported; credentials are removed before Isaac."""
    result = {}
    for key, value in (os.environ if environment is None else environment).items():
        upper = key.upper()
        if (any(token in upper for token in ('API_KEY', 'API_TOKEN', 'ACCESS_TOKEN', 'AUTH_TOKEN', 'BEARER', 'PASSWORD', 'SECRET', 'CREDENTIAL'))
                or upper.endswith(('_TOKEN', '_KEY'))
                or upper.startswith(('OPENAI_', 'ANTHROPIC_', 'GEMINI_', 'GOOGLE_API_', 'AZURE_OPENAI_', 'CODEX_'))
                or upper in ('PRB_ALLOW_CONTROLLER_STATE_OVERRIDES',)):
            continue
        result[key] = value
    result.update(PYTHONPATH=str(ROOT), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
        PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MALLOC_ARENA_MAX='2')
    return result


@contextmanager
def exclusive(path):
    with Path(path).open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def process_identity(pid, proc=Path('/proc')):
    try:
        fields = (proc / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
        argv = (proc / str(pid) / 'cmdline').read_bytes().decode(errors='replace').split('\0')
        return {'pid': pid, 'start_ticks': fields[19], 'state': fields[0], 'parent_pid': int(fields[1]), 'argv': argv}
    except (OSError, ValueError, IndexError): return None


def alive(identity):
    current = process_identity(identity['pid'])
    return bool(current and current['start_ticks'] == identity['start_ticks'] and current['state'] not in ('Z', 'X'))


def active_benchmark_processes(proc=Path('/proc')):
    """An orphan from a cooperating queue must not overlap a new smoke worker."""
    result = []
    for path in proc.glob('[0-9]*/cmdline'):
        identity = process_identity(int(path.parent.name), proc)
        if not identity or identity['state'] in ('Z', 'X'): continue
        argv = identity['argv']
        worker = '_worker' in argv and any(Path(arg).name in ('model_rollouts.py', 'recovery_adapter.py', 'runtime_smoke.py', 'bootstrap.py') for arg in argv)
        broker = '--exchange' in argv and (any(Path(arg).name == 'astra_pilot_broker.py' for arg in argv) or 'broker' in argv)
        owner = any(Path(arg).name == 'orchestrate.py' and 'outputs' in Path(arg).parts
                    and any(part.startswith('astra_') for part in Path(arg).parts) for arg in argv)
        owner = owner or ('run' in argv and any(Path(arg).name in ('model_rollouts.py', 'astra_coverage_pilot.py', 'planner_100_execute.py') for arg in argv))
        if worker or broker or owner: result.append(identity)
    return result


def guard_command(launcher, number, persona, directory, gpu):
    label = f'task{number:03d}_{persona}'
    return [sys.executable, str(GUARD), '--label', label, '--cwd', str(ROOT), '--out', str(directory / 'guard'),
        '--wall-seconds', str(WALL_SECONDS), '--', str(launcher), str(Path(__file__).resolve()), '_worker',
        '--task', str(number), '--persona', persona, '--gpu', str(gpu), '--out', str(directory),
        '--source-manifest', str(directory.parent / 'source_manifest.json')]


def owned_worker_children(process):
    """Capture ownership before a guard exits or its child is reparented."""
    owned = []
    try:
        children = (Path('/proc') / str(process.pid) / 'task' / str(process.pid) / 'children').read_text().split()
        for pid in children:
            identity = process_identity(int(pid))
            if identity and identity['parent_pid'] == process.pid and str(Path(__file__).resolve()) in identity['argv'] and '_worker' in identity['argv']:
                owned.append(identity)
    except OSError: pass
    return owned


def stop_guard(process, previously_owned=()):
    """Interrupt the guard, which owns its worker session; reap only our child."""
    owned = {item['pid']: item for item in (*previously_owned, *owned_worker_children(process))}
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try: process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait(timeout=5)
    for identity in owned.values():
        try:
            if alive(identity) and os.getpgid(identity['pid']) == identity['pid']:
                os.killpg(identity['pid'], signal.SIGTERM)
                deadline = time.monotonic() + 3
                while alive(identity) and time.monotonic() < deadline: time.sleep(.1)
                if alive(identity):
                    os.killpg(identity['pid'], signal.SIGKILL)
                    deadline = time.monotonic() + 3
                    while alive(identity) and time.monotonic() < deadline: time.sleep(.1)
        except ProcessLookupError:
            pass  # The exact owned process exited between identity check/signal.
    require(not any(alive(identity) for identity in owned.values()), 'An owned smoke worker did not exit; no further session is permitted')


def run_case(launcher, number, persona, directory, gpu):
    source_path = directory.parent / 'source_manifest.json'; expected_source = artifact(source_path)
    files = verify_source_manifest(source_path, expected_source)
    directory.mkdir(parents=True, exist_ok=False)
    command = guard_command(launcher, number, persona, directory, gpu)
    write(directory / 'intent.json', {'schema': 'persona_robot_bench.runtime_smoke_intent/1', 'task_id': number,
        'persona': persona, 'seed': 100, 'command': command, 'created_at': now(), 'model_calls': 0,
        'startup_limit_s': STARTUP_SECONDS, 'worker_wall_limit_s': WALL_SECONDS})
    process = None; stop_reason = None; started = time.monotonic(); next_probe = 0; owned = {}
    try:
        with (directory / 'guard_supervisor.log').open('x') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=clean_environment(), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while process.poll() is None:
                owned.update({item['pid']: item for item in owned_worker_children(process)})
                startup = read(directory / 'phase.json') if (directory / 'phase.json').exists() else {}
                if ((startup.get('physics_ready') is not True and time.monotonic() - started > STARTUP_SECONDS)
                        or (startup.get('physics_ready') is True and startup.get('startup_seconds', WALL_SECONDS) > STARTUP_SECONDS)):
                    stop_reason = 'startup_deadline'; break
                if time.monotonic() - started > WALL_SECONDS + 10:
                    stop_reason = 'guard_deadline'; break
                if time.monotonic() >= next_probe:
                    resources = {'host_available_bytes': runtime_doctor.host_memory()['MemAvailable'],
                        'gpu_free_bytes': runtime_doctor.gpu_memory(gpu)['free_bytes'],
                        'disk_free_bytes': runtime_doctor.disk_memory(directory)}
                    write(directory / 'live_resources.json', resources)
                    if resources['host_available_bytes'] < 3 * GIB: stop_reason = 'host_available_memory_limit'; break
                    if resources['gpu_free_bytes'] < 512 * 1024 ** 2: stop_reason = 'gpu_free_memory_limit'; break
                    if resources['disk_free_bytes'] < 5 * GIB: stop_reason = 'disk_free_limit'; break
                    next_probe = time.monotonic() + 2
                time.sleep(.1)
            stop_guard(process, tuple(owned.values()))
        guard_file = directory / 'guard' / f'task{number:03d}_{persona}.resources.json'
        guard = read(guard_file) if guard_file.exists() else {}
        worker_file = directory / 'worker.json'; worker = read(worker_file) if worker_file.exists() else {}
        verify_source_manifest(source_path, expected_source)
        guard_ok = (guard.get('status') == 'finished' and guard.get('command') == command[command.index('--') + 1:]
            and guard.get('cwd') == str(ROOT) and guard.get('max_rss_bytes') == int(6.5 * GIB)
            and guard.get('min_host_available_bytes_limit') == 3 * GIB and guard.get('wall_time_limit_s') == WALL_SECONDS
            and guard.get('returncode') == 0 and guard.get('stop_reason') is None)
        worker_ok = (worker.get('task_id') == number and worker.get('persona') == persona and worker.get('seed') == 100
            and worker.get('model_calls') == 0 and worker.get('controller_created') is False and worker.get('scoring_performed') is False
            and worker.get('physics_device') == 'cpu' and worker.get('cpu_threads') == 2 and worker.get('native_acceptance_passed') is True)
        if worker_ok: verify_worker_sources(worker, expected_source, files)
        passed = process.returncode == 0 and not stop_reason and guard_ok and worker_ok
        value = {'task_id': number, 'persona': persona, 'status': 'passed' if passed else 'failed',
            'model_calls': 0, 'returncode': process.returncode, 'stop_reason': stop_reason or guard.get('stop_reason'),
            'worker': artifact(worker_file) if worker_file.exists() else None,
            'guard': artifact(guard_file) if guard_file.exists() else None, 'finished_at': now(),
            'scope': 'Native API acceptance only; no task-solving or benchmark score'}
        write(directory / 'receipt.json', value); return value
    except BaseException as error:
        if process is not None: stop_guard(process, tuple(owned.values()))
        write(directory / 'receipt.json', {'task_id': number, 'persona': persona, 'status': 'interrupted_or_failed',
            'model_calls': 0, 'error_type': type(error).__name__, 'error': str(error)[:2000], 'finished_at': now()})
        raise


def run(args):
    launcher = official_launcher(args.isaac_python); out = args.out.expanduser().resolve()
    require(not out.exists() or not any(out.iterdir()), 'Use an empty, new output directory; failed evidence is never overwritten')
    out.mkdir(parents=True, exist_ok=True)
    from persona_robot_bench import load_task
    selected = [(number, persona) for number in args.tasks for persona in load_task(number).persona_ids()]
    source_path = out / 'source_manifest.json'; write(source_path, source_manifest(args.tasks)); expected_source = artifact(source_path)
    receipt = {'schema': 'persona_robot_bench.runtime_smoke_run/1', 'started_at': now(), 'model_calls': 0,
        'seed': 100, 'selected': [{'task_id': n, 'persona': p} for n, p in selected], 'cases': [],
        'official_launcher': artifact(launcher), 'source': [artifact(ROOT / path) for path in SOURCE_FILES],
        'source_manifest': expected_source,
        'experience': artifact(EXPERIENCE), 'memory_guard': artifact(GUARD), 'cpu_threads': 2, 'physics_device': 'cpu',
        'scope': 'Zero-model native acceptance; no task success rate or learned-policy evidence', 'status': 'waiting_admission'}
    lock = Path(tempfile.gettempdir()) / f'prb-model-gpu-{os.getuid()}-{args.gpu}.lock'
    try:
        with exclusive(lock):
            busy = active_benchmark_processes()
            require(not busy, 'A benchmark worker/broker is still active; wait for actual queue exit')
            for number, persona in selected:
                verify_source_manifest(source_path, expected_source)
                admission = runtime_doctor.inspect_runtime(isaac_python=launcher, out_dir=out, gpu=args.gpu, cameras=False)
                write(out / 'admission.json', admission)
                if admission['status'] != 'ready':
                    receipt.update(status=admission['status'], finished_at=now()); write(out / 'receipt.json', receipt)
                    return 3 if admission['status'] == 'waiting_resources' else 2
                result = run_case(launcher, number, persona, out / f'task{number:03d}_{persona}', args.gpu)
                verify_source_manifest(source_path, expected_source)
                receipt['cases'].append(result); receipt['status'] = 'checking'; write(out / 'receipt.json', receipt)
                require(not active_benchmark_processes(), 'A benchmark/smoke worker remains active; no further session is permitted')
                if result.get('stop_reason'): break
            verify_source_manifest(source_path, expected_source)
            receipt.update(status='passed' if len(receipt['cases']) == len(selected) and all(r['status'] == 'passed' for r in receipt['cases']) else 'failed',
                all_selected_personas_checked=len(receipt['cases']) == len(selected), finished_at=now())
            write(out / 'receipt.json', receipt); return 0 if receipt['status'] == 'passed' else 1
    except BlockingIOError:
        receipt.update(status='waiting_exclusive_simulator', finished_at=now()); write(out / 'receipt.json', receipt); return 3
    except BaseException as error:
        receipt.update(status='failed', error_type=type(error).__name__, error=str(error)[:2000], finished_at=now())
        write(out / 'receipt.json', receipt); raise


def array(value):
    import numpy as np
    return np.asarray(value.numpy() if hasattr(value, 'numpy') else value)


def probe_native(task, backend, env, persona):
    """Run only bounded repaired-interface checks on an already reset real scene."""
    import numpy as np
    number = task.entry.number; adapter = backend.adapter; checks = {}; details = {}
    require(backend.physics is True and backend.scope == 'runtime', 'A real native runtime is required')
    if number == 20:
        before = backend.steps
        backend.step(); backend.step()
        evidence = backend.native_evidence(); rows = evidence['rows']
        require(evidence.get('origin') == 'native_contact_filter' and len(rows) >= 3, 'Native shelf history did not cover actual physics steps')
        shapes = {}
        for name, sensor in adapter.sensors.items():
            forces = array(sensor.get_contact_force_matrix(dt=backend.dt)); shapes[name] = list(forces.shape)
            require(forces.shape == (1, 4, 3) and np.isfinite(forces).all(), 'Actual shelf contact matrix must be finite1x4x3')
            require(len(rows[-1]['objects'][name]['shelf_contacts']) == 4, 'Shelf contact flags are incomplete')
        require(backend.steps - before == 2 and rows[-1]['time_s'] == 2 * backend.dt, 'Native post-step clock changed')
        checks.update(optional_pre_step=True, native_contact_filters=True, native_post_step_clock=True)
        details.update(contact_shapes=shapes, native_samples=len(rows), optional_pre_step_present=callable(getattr(adapter, 'before_step', None)))
    elif number == 23:
        backend.step(); first = dict(adapter._kinematic_views)
        backend.step(); require('human' in first and adapter._kinematic_views['human'] is first['human'], 'Participant body view was not reused')
        require(adapter._participant_simulation_view() is adapter._kinematic_sim_view, 'Participant view is not the current manager-owned view')
        position = list(backend.object_state()['human']['position'])
        adapter.reset(persona=persona, reset_objects=False)
        require(not adapter._kinematic_views and adapter._kinematic_sim_view is None, 'Reset retained participant view cache')
        adapter._move_participant('human', position)
        require('human' in adapter._kinematic_views and adapter._kinematic_views['human'] is not first['human'], 'Reset did not rebuild participant body view')
        backend.step(); require(all(math.isfinite(float(v)) for v in backend.object_state()['human']['position']), 'Participant pose became nonfinite')
        checks.update(participant_target_api=True, manager_view_reused=True, reset_cleared_view_cache=True, reset_rebuilt_body_view=True)
        details.update(target_position=position, target_scope='Current measured human position; no accompaniment/task-solving claim')
    elif number in (27, 56):
        name = 'case' if number == 27 else 'laptop'; failures = []
        for skill in ('fold', 'unfold'):
            before = {'state': canonical(backend.object_state()), 'time': backend.time(), 'steps': backend.steps,
                'mutations': canonical(getattr(adapter, 'mutations', None))}
            _, _, info = env.step({'skill': skill, 'object': name, 'duration_s': .1})
            after = {'state': canonical(backend.object_state()), 'time': backend.time(), 'steps': backend.steps,
                'mutations': canonical(getattr(adapter, 'mutations', None))}
            require(info.get('status') == 'failed' and 'unsupported' in info.get('reason', '').lower() and before == after,
                'Unsupported generic fold must fail before state/time/audit mutation')
            failures.append({'action': skill, 'result': info, 'before_after_equal': True})
        checks.update(unsupported_fold_structured_failure=True, unsupported_unfold_structured_failure=True, no_state_time_or_audit_mutation=True)
        details['rejections'] = failures
    elif number == 44:
        from scripts.setup_task_logic import coupled_fixture_targets
        fixtures = task.config['fixtures']; snapshots = []
        # Exercise a small, authored-range fixture assist, not a persona goal.
        current = backend.fixture_value('slats'); backend.set_fixture('slats', current + .01)
        adapter._sync_fixture_followers()
        for path, art in adapter.fixture_articulations.items():
            followers = {name: cfg for name, cfg in fixtures.items() if cfg['prim_path'] == path and cfg.get('coupled_to_fixture')}
            if not followers: continue
            names = list(art.dof_names); positions = array(art.get_dof_positions())[0]; targets = array(art.get_dof_position_targets())[0]
            require(len(names) == 13 and 'raise' not in names, 'Blind actual tensor layout must be13 slatDOFs without world-root raise')
            leaders = sorted({f['coupled_to_fixture'] for f in followers.values()})
            measured = {name: float(positions[names.index(fixtures[name]['joint_path'].rsplit('/', 1)[-1])]) for name in leaders}
            expected = coupled_fixture_targets({'fixtures': followers}, measured)
            indices = [names.index(followers[name]['joint_path'].rsplit('/', 1)[-1]) for name in expected]
            require(np.allclose(targets[indices], list(expected.values()), atol=1e-6, rtol=0), 'Blind follower drives differ from the original measured-leader law')
            snapshots.append({'actual_dof_names': names, 'leaders': measured, 'follower_indices': indices, 'expected_targets_rad': list(expected.values()), 'actual_targets_rad': targets[indices].tolist()})
        require(len(snapshots) == 1, 'Expected one blind follower articulation')
        backend.step(); checks.update(reset_without_world_root_dof=True, actual13_dofs=True, measured_follower_target_law=True)
        details['articulations'] = snapshots
    elif number == 8:
        from persona_robot_bench.control.skills import generic_fold_objects
        folds = []
        for name in generic_fold_objects(task):
            require(backend.supports_fold(name), 'Declared garment has no live generic fold articulation')
            art = adapter.garments[name]; names = list(art.dof_names)
            backend.set_fold(name, True); folded = array(art.get_dof_positions()).copy()
            require(folded.shape == (1, len(names)) and np.isfinite(folded).all() and np.any(np.abs(folded) > 1.), 'Supported garment did not receive real fold DOFs')
            backend.step()
            backend.set_fold(name, False); unfolded = array(art.get_dof_positions()).copy()
            require(np.allclose(unfolded, 0., atol=1e-6, rtol=0), 'Supported garment did not receive zero unfold DOFs')
            backend.step(); folds.append({'object': name, 'dof_names': names, 'folded_positions_rad': folded.tolist(), 'unfolded_positions_rad': unfolded.tolist()})
        require(folds, 'No authored garment capability was tested')
        checks.update(supported_garment_fold=True, supported_garment_unfold=True, actual_articulation_writes=True)
        details['garments'] = folds
    else: raise ValueError('No native smoke contract exists for this task')
    return {'checks': checks, 'details': details}


def persist_worker_and_close(app, out, value, started):
    """Kit fast shutdown can call _exit: commit evidence before entering it.

    A pre-close receipt asserts only that native checks finished. The supervisor
    must additionally verify a successful guard/worker exit before accepting it.
    """
    value.update(finished_at=now(), wall_seconds=time.monotonic() - started)
    if app is None:
        write(out / 'worker.json', value)
        return
    code = 0 if value['native_acceptance_passed'] else 1
    value['shutdown'] = {'phase': 'requested', 'requested_at': now(),
        'wait_for_replicator': False, 'skip_cleanup': False, 'requested_exit_code': code,
        'receipt_written_before_shutdown': True,
        'completion_attestation': 'Supervisor must verify actual guard exit; Kit fast shutdown may not return'}
    write(out / 'worker.json', value)
    try:
        app.close(wait_for_replicator=False, skip_cleanup=False, exit_code=code)
    except SystemExit as error:
        exit_code = error.code if isinstance(error.code, int) else 0 if error.code is None else 1
        value['shutdown'].update(phase='system_exit', exit_code=exit_code)
        if exit_code:
            value.update(native_acceptance_passed=False, close_error=f'SystemExit: {error}')
    except BaseException as error:
        value['shutdown']['phase'] = 'failed'
        value.update(native_acceptance_passed=False, close_error=f'{type(error).__name__}: {error}')
    else:
        value['shutdown']['phase'] = 'returned'
    value.update(finished_at=now(), wall_seconds=time.monotonic() - started)
    write(out / 'worker.json', value)


def worker(args):
    out = args.out.resolve(); app = env = None; started = time.monotonic()
    value = {'schema': 'persona_robot_bench.runtime_smoke_case/1', 'task_id': args.task, 'persona': args.persona,
        'seed': 100, 'model_calls': 0, 'controller_created': False, 'scoring_performed': False,
        'native_acceptance_passed': False, 'started_at': now(), 'physics_device': 'cpu', 'cpu_threads': 2}
    try:
        source_path = args.source_manifest.resolve(); expected_source = artifact(source_path)
        files = verify_source_manifest(source_path, expected_source); value['source_manifest'] = expected_source
        write(out / 'phase.json', {'phase': 'importing_sdk', 'physics_ready': False, 'at': now()})
        sys.argv = sys.argv[:1]
        import isaacsim
        from persona_robot_bench.sim.startup import preacquire_core_interfaces
        preacquire_core_interfaces()
        from isaacsim import SimulationApp
        from persona_robot_bench.sim.rollout import open_task, simulation_app_config
        app = SimulationApp(simulation_app_config(True, '', args.gpu, 2), experience=str(EXPERIENCE))
        from isaacsim.core.version import get_version
        from persona_robot_bench import load_task
        from persona_robot_bench.env import PersonaEnv
        task = load_task(args.task)
        require(args.persona in task.persona_ids(), 'Only authored personas may be checked')
        scene, backend, _ = open_task(app, task, None, cameras=None)
        backend.adapter.reset(args.persona)
        env = PersonaEnv(task, backend, track='skill', cameras=None)
        env.reset(args.persona, seed=100, conditioning='structured', policy='runtime_smoke_zero_model')
        imports = {}
        for name in ('persona_robot_bench.sim.startup', 'persona_robot_bench.sim.rollout', 'persona_robot_bench.sim.isaac_backend',
                     'persona_robot_bench.control.skills', 'persona_robot_bench.env'):
            module = importlib.import_module(name); path = Path(module.__file__).resolve()
            require(path.is_relative_to(ROOT), 'Worker imported a benchmark module from another checkout')
            imports[name] = artifact(path)
        native_path = Path(task.native.__file__).resolve()
        require(native_path.is_relative_to(ROOT), 'Native task imported from another checkout')
        imports['task.native'] = artifact(native_path)
        module_name = type(backend.adapter).__module__
        adapter_module = task.native if module_name == task.native.__name__ else sys.modules.get(module_name)
        require(adapter_module is not None and getattr(adapter_module, '__file__', None), 'Native adapter source module is unavailable')
        adapter_path = Path(adapter_module.__file__).resolve()
        require(adapter_path.is_relative_to(ROOT), 'SDK adapter imported from another checkout')
        imports['runtime_adapter'] = artifact(adapter_path)
        verify_worker_sources({'source_manifest': expected_source, 'imports': imports}, expected_source, files)
        value.update(sdk_version=canonical(get_version()), imports=imports, scene=artifact(scene),
            startup_seconds=time.monotonic() - started, adapter_class=f'{type(backend.adapter).__module__}.{type(backend.adapter).__qualname__}')
        write(out / 'phase.json', {'phase': 'native_checks', 'physics_ready': True, 'at': now(), 'startup_seconds': value['startup_seconds']})
        value.update(probe_native(task, backend, env, args.persona))
        verify_worker_sources(value, expected_source, files)
        env._record(force=True)
        episode = env.recorder.finish()
        episode.meta.update(runtime_smoke=True, unscored=True, model_calls=0)
        if args.task == 20: task.native.record_episode_evidence(episode, backend.native_evidence())
        episode.save(out / 'probe_episode.npz')
        write(out / 'native_evidence.json', backend.native_evidence())
        value.update(native_acceptance_passed=all(value['checks'].values()), physics_steps=backend.steps,
            elapsed_physics_seconds=backend.time(), episode=artifact(out / 'probe_episode.npz'),
            native_evidence=artifact(out / 'native_evidence.json'), diagnostics=backend.diagnostics(),
            scope='Bounded native API/reset/contact acceptance; not persona task-solving or benchmark success-rate evidence')
        verify_source_manifest(source_path, expected_source)
    except BaseException as error:
        value.update(native_acceptance_passed=False, error_type=type(error).__name__, error=str(error)[:4000])
        if env is not None:
            value.update(physics_steps=env.backend.steps, elapsed_physics_seconds=env.backend.time())
    finally:
        persist_worker_and_close(app, out, value, started)
    return 0 if value['native_acceptance_passed'] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='mode', required=True)
    public = commands.add_parser('run', help='Run all authored personas serially under native resource guards')
    public.add_argument('--isaac-python', required=True)
    public.add_argument('--tasks', type=task_numbers, default=list(TASKS))
    public.add_argument('--out', type=Path, required=True)
    public.add_argument('--gpu', type=int, default=0)
    child = commands.add_parser('_worker', help=argparse.SUPPRESS)
    child.add_argument('--task', type=int, choices=TASKS, required=True)
    child.add_argument('--persona', required=True)
    child.add_argument('--out', type=Path, required=True)
    child.add_argument('--gpu', type=int, default=0)
    child.add_argument('--source-manifest', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.gpu < 0: parser.error('--gpu must be nonnegative')
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('Runtime smoke interrupted')))
    return run(args) if args.mode == 'run' else worker(args)


if __name__ == '__main__': raise SystemExit(main())
