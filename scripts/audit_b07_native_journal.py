"""Read-only validation of a fresh bounded-native journal, not physical PASS."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def option(command, flag):
    return command[command.index(flag)+1]


def audit(episode, worker_status):
    root = episode.parent
    e, worker = read(episode), read(worker_status)
    report_path = root/'bounded_native_actuation.json'
    report = read(report_path)
    if (e['status'] != 'MEASURED_POLICY_EPISODE'
            or Path(worker['episode']) != root
            or report['status'] != 'BOUNDED_NATIVE_ACTUATION_VERIFIED'
            or report['runtime_caps_gains_and_types_unchanged'] is not True
            or report['mutation_attempts'] or report['source_motion_modified'] is not False
            or report != e['provenance']['bounded_native_actuation']):
        raise ValueError('Fresh completed native journal not bound to this episode')
    observer = root/'native_actuation_observer_snapshot.py'
    entrypoint = root/'native_observer_entrypoint.py'
    primer = root/'native_state_primer_snapshot.py'
    command = worker['command']
    if (sha(observer) != report['observer_sha256']
            or sha(entrypoint) != report['entrypoint_sha256']
            or sha(observer) != option(command, '--expected-native-observer-sha256')
            or sha(primer) != option(command, '--expected-native-state-primer-sha256')
            or sha(primer) != report['preinstall_state_view_priming']['source_sha256']
            or report['preinstall_state_view_priming']['source_human_motion_modified'] is not False
            or option(command, '--expected-driver-sha256') != e['driver_sha256']
            or option(command, '--native-expected-core-sha256') != e['dependency_sha256']['v2d_laptop_episode']):
        raise ValueError('Native observer, entrypoint, primer or driver/core source differs')
    program = next(Path(word) for word in command if word.endswith('.py'))
    if sha(program) != report['entrypoint_sha256']:
        raise ValueError('Actual outer worker entrypoint differs')
    calibration_path = root/'native_limit_calibration.json'
    source_calibration = Path(option(command, '--native-limit-certificate'))
    cal = read(calibration_path)
    if (sha(calibration_path) != report['calibration_sha256']
            or sha(source_calibration) != report['calibration_sha256']
            or sha(source_calibration.parent/'calibration_snapshot.py') != cal['script_sha256']
            or report['articulation_iterations'] != cal['articulation_iterations']
            or report['articulation_iterations'] != [e['provenance']['robot_solver_iterations'][k]
                                                    for k in ('position', 'velocity')]):
        raise ValueError('Signed calibration source or articulation settings differ')
    # This pinned source's calibration verifier is pure CPU/Numpy. Its SDK
    # functions are not called and no simulator application is constructed.
    spec = importlib.util.spec_from_file_location('b07_retained_native_journal_verifier', observer)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.validate_calibration(cal, report['backend'])
    binaries = cal['physics_binaries_sha256']
    for filename, digest in binaries.items():
        if report['physics_binaries_sha256'].get(filename) != digest or sha(Path(filename)) != digest:
            raise ValueError('Calibrated PhysX/tensor implementation binding differs')
    rows = report['joints']
    names = e['joint_names']
    if len(rows) != 43 or [r['joint'] for r in rows] != names:
        raise ValueError('Native journal does not cover the exact43 joints')
    caps = np.asarray([r['runtime_effort_cap_Nm'] for r in rows], float)
    usd_caps = np.asarray([r['usd_max_force'] for r in rows], float)
    speed_caps = np.asarray([r['runtime_velocity_cap_rad_s'] for r in rows], float)
    gains = np.asarray([[r['kp'], r['kd']] for r in rows], float)
    if (not np.isfinite(caps).all() or not (caps > 0).all()
            or not np.isfinite(speed_caps).all() or not (speed_caps > 0).all()
            or not np.isfinite(gains).all()
            or any(r['drive_type'] not in ('force', 'acceleration') for r in rows)
            or not np.allclose(caps, usd_caps, rtol=0, atol=1e-5)
            or not np.array_equal(caps, np.asarray(e['provenance']['joint_max_efforts_Nm']))
            or not np.array_equal(speed_caps, np.asarray(e['provenance']['joint_max_velocities_rad_s']))):
        raise ValueError('Journal caps/gains/types contradict frozen actual configuration')
    trace = root/'measured_state.npz'
    if sha(trace) != e['trace_sha256']:
        raise ValueError('Native journal trace bytes differ')
    with np.load(trace, allow_pickle=False) as z:
        clock = z['time_s']
        explicit = z['native_explicit_effort_input_Nm']
        if (explicit.shape != (len(clock), 43) or report['physics_steps'] != len(clock)
                or not np.isfinite(explicit).all() or abs(explicit).max() > 1e-9
                or float(abs(explicit).max()) != report['maximum_explicit_effort_input_Nm']):
            raise ValueError('Explicit native-input journal misses or contradicts recorded frames')
    return dict(schema='b07_independent_native_journal_audit.v1', id=e['id'],
        status='FRESH_BOUNDED_NATIVE_JOURNAL_VERIFIED', episode_sha256=sha(episode),
        trace_sha256=e['trace_sha256'], journal_sha256=sha(report_path),
        recorded_frames=len(clock), joint_count=43, native_caps_gains_types_unchanged=True,
        signed_calibration_cases_revalidated=len(cal['cases']), calibrated_binary_hashes_rechecked=len(binaries),
        actual_isolated_motor_torque_measured=False, complete_physical_acceptance=False,
        limitations=['Zero explicit-effort input does not mean zero position-drive motor output',
                    'Bounded native actuation is not complete physical, task, persona or hardware acceptance',
                    'No acceptance transfers to an earlier uninstrumented episode'],
        new_model_calls=0, new_physics_steps=0, auditor_sha256=sha(Path(__file__)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--worker-status', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = audit(a.episode, a.worker_status)
    with a.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k:result[k] for k in ('id', 'status', 'recorded_frames', 'joint_count')}))
