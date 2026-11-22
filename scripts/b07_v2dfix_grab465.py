"""One explicitly approved wrong-relative-goal auxiliary, retaining 465 runtime.

Only authored carry/place/release endpoints change from22cm to10cm. Original
source-human files and frozen task/physical criteria are never edited.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / 'handoff/b07_20261108'
FIX = PACKET / 'reports/v2d_fix_20261111_01'
LOCK = '/home/myid/zl00705/RoboBench_interaction_20261010/outputs/scale100/isaac_queue.lock'
PYTHON = '/home/myid/zl00705/envs/sonic-isaac/bin/python'
SPEC = 'b9dd8d577af86faccf1a320ca1e0a7e69773bfbcf5fdd8a3f4aca4cd46283d32'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(p, value):
    with Path(p).open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')


def prepare():
    source = PACKET / 'reports/native465_milestone/private/positive'
    original = read(source / 'episode.json')
    rows = read(PACKET / 'reports/delivery_matrix_20261109_16/per_id.private.json')
    selected = next(r for r in rows if r['id'] == 465)
    command = selected['commands']['execute']
    scene = Path(command[command.index('--scene') + 1])
    require(sha(FIX / 'source_specification.private.json') == SPEC, 'Specification differs')
    require(sha(scene) == original['source_scene_sha256'], 'Selected/reference scene differs')
    template = FIX / 'controls/grab456_wrong_goal_state_04/runtime'
    for name, digest in original['dependency_sha256'].items():
        require(sha(template / 'scripts' / (name + '.py')) == digest, 'Dependency differs:' + name)
    out = FIX / 'controls/grab465_wrong_goal_01'
    require(not out.exists(), 'Fresh candidate directory required')
    runtime = out / 'runtime'
    shutil.copytree(template, runtime)
    (runtime / 'scripts/b07_v2dfix_control_measured_release.py').unlink()
    driver = (source / 'driver_snapshot.py').read_bytes()
    require(hashlib.sha256(driver).hexdigest() == original['driver_sha256'], 'Reference driver differs')
    # The three source changes are declared before the prospective experiment.
    require(driver.count(b'dx=.22') == 3, 'Unexpected reference endpoint source')
    (runtime / 'scripts/probe_v2d_bimanual_grasp.py').write_bytes(driver.replace(b'dx=.22', b'dx=.10'))
    entry = (source / 'native_observer_entrypoint.py').read_bytes()
    anchor = b'    def observed_advance(context,seconds,target):\n'
    require(entry.count(anchor) == 1, 'Unexpected native entrypoint')
    budget = (b"        requested=round(seconds/context.get('physics_dt',1/240))\n"
              b"        if len(context['trace'])+requested>options.total_physics_frames:\n"
              b"            raise RuntimeError('Recorded phase exceeds7200 budget; no trimming')\n")
    (runtime / 'scripts/run_native_audited_grab.py').write_bytes(entry.replace(anchor, anchor + budget))
    actual = out / 'actual_wrong_goal_short_relocation'
    argv = [PYTHON, str(runtime / 'scripts/run_native_audited_grab.py'),
            '--native-limit-certificate', str(runtime / 'calibration/report.json'),
            '--total-physics-frames', '7200', '--scene', str(scene), '--output', str(actual),
            '--shared-lock', LOCK, '--id', '465', '--control', 'clamp', '--gpu', '6',
            '--physics-hz', '240', '--solver-position-iterations', '64',
            '--solver-velocity-iterations', '4', '--cartesian-substeps', '--execute-auxiliary']
    files = {str(p.relative_to(runtime)): sha(p) for p in runtime.rglob('*') if p.is_file()}
    save(out / 'plan.private.json', dict(schema='b07_v2dfix_grab465_plan.v1', id=465,
        status='CPU_PREPARED_NOT_RELEASED', specification_sha256=SPEC,
        runtime=str(runtime), runtime_files=files, scene=str(scene), scene_sha256=sha(scene),
        scene_build_sha256=sha(scene.parent / 'build.json'), output=str(actual), argv=argv,
        recorded_frames=7200, physics_hz=240, wall_seconds=900, automatic_retries=0,
        model_calls=0, reset_unrecorded_steps='UNKNOWN_NOT_CLAIMED_ZERO',
        reference_episode=str(source / 'episode.json'), reference_episode_sha256=sha(source / 'episode.json'),
        frozen_contract_sha256=sha(source / 'frozen_contract.json'),
        original_driver_sha256=original['driver_sha256'],
        original_native_entrypoint_sha256=sha(source / 'native_observer_entrypoint.py'),
        controller_change='Three dx=.22 endpoints become .10; no other controller change. Native entrypoint adds pre-advance recorded budget rejection.',
        role='Auxiliary wrong relative goal10cm vs frozen20cm, same ketchup bottle; not wrong-object/source/Astra/persona success',
        expected_task_checks={k: k not in ('unsupported_planar_transport', 'final_relocated_placement')
                              for k in original['diagnostic_score']['task_checks']},
        source_motion_loaded=False, original_source_or_thresholds_modified=False,
        GPU_scope='GPU6 vs historical1 disclosed; physicalCPU/-1TGS/calibration must match, actual init equality checked separately',
        wrapper_sha256=sha(__file__)))
    print(json.dumps({'plan': str(out / 'plan.private.json'), 'sha256': sha(out / 'plan.private.json')}))


def validate(plan, expected):
    require(sha(plan) == expected, 'Approved plan hash differs')
    p = read(plan)
    require(p['schema'] == 'b07_v2dfix_grab465_plan.v1' and p['id'] == 465, 'Wrong plan')
    require(p['recorded_frames'] == 7200 and p['physics_hz'] == 240 and p['wall_seconds'] == 900,
            'Budget differs')
    require(p['model_calls'] == 0 and p['automatic_retries'] == 0, 'Role or retries differ')
    require(sha(__file__) == p['wrapper_sha256'], 'Reviewed wrapper changed')
    runtime = Path(p['runtime'])
    for name, digest in p['runtime_files'].items():
        require(sha(runtime / name) == digest, 'Runtime dependency changed:' + name)
    require(sha(FIX / 'source_specification.private.json') == SPEC == p['specification_sha256'], 'Wrong specification')
    require(sha(p['scene']) == p['scene_sha256'], 'Scene changed')
    require(sha(p['reference_episode']) == p['reference_episode_sha256'], 'Reference episode changed')
    require(sha(Path(p['reference_episode']).parent / 'frozen_contract.json') ==
            p['frozen_contract_sha256'], 'Reference frozen contract changed')
    require(sha(Path(p['scene']).parent / 'build.json') == p['scene_build_sha256'], 'Build changed')
    cal = read(runtime / 'calibration/report.json')
    require(sha(runtime / 'calibration/calibration_snapshot.py') == cal['script_sha256'], 'Calibration sidecar changed')
    for file, digest in cal['physics_binaries_sha256'].items():
        require(sha(file) == digest, 'Calibrated SDK binary changed')
    argv = p['argv']
    require(argv[:2] == [PYTHON, str(runtime / 'scripts/run_native_audited_grab.py')], 'Wrong entrypoint')
    flags = [a for a in argv[2:] if a.startswith('--')]
    require(len(flags) == len(set(flags)), 'Repeated flags')
    for key, value in {'--scene': p['scene'], '--output': p['output'], '--shared-lock': LOCK,
                       '--id': '465', '--gpu': '6', '--physics-hz': '240',
                       '--total-physics-frames': '7200', '--control': 'clamp',
                       '--solver-position-iterations': '64', '--solver-velocity-iterations': '4'}.items():
        require(argv[argv.index(key) + 1] == value, 'Wrong argument:' + key)
    require('--execute-auxiliary' in argv and not Path(p['output']).exists(), 'No opt-in or stale output')
    require(sys.flags.optimize == 0, 'Frozen native assertions require unoptimized Python')
    return p


def terminal(p):
    import numpy as np
    out = Path(p['output'])
    e = read(out / 'episode.json')
    require(e['status'] == 'MEASURED_AUXILIARY_CONTROL' and e['id'] == 465 and e['model_calls'] == 0,
            'Incomplete auxiliary terminal')
    require(e['source_replay'] is False and e['original_motion_loaded'] is False, 'Wrong role')
    require(e['source_scene_sha256'] == p['scene_sha256'] and
            sha(out / 'asset_scene.usdc') == e['asset_scene_sha256'] and
            sha(out / 'measured_state.npz') == e['trace_sha256'], 'Trace/scene binding differs')
    require(sha(out / 'frozen_contract.json') == p['frozen_contract_sha256'], 'Frozen contract differs')
    require(e['driver_sha256'] == p['runtime_files']['scripts/probe_v2d_bimanual_grasp.py'] ==
            sha(out / 'driver_snapshot.py'), 'Driver source differs')
    journal = read(out / 'bounded_native_actuation.json')
    require(journal['physics_steps'] == 7200 and journal['status'] == 'BOUNDED_NATIVE_ACTUATION_VERIFIED'
            and not journal['mutation_attempts'] and journal['runtime_caps_gains_and_types_unchanged'], 'Native guard failed')
    require(journal['entrypoint_sha256'] == p['runtime_files']['scripts/run_native_audited_grab.py'], 'Native entrypoint differs')
    require(journal['observer_sha256'] == p['runtime_files']['scripts/native_actuation_audit.py'] and
            journal['calibration_sha256'] == p['runtime_files']['calibration/report.json'], 'Native sources differ')
    with np.load(out / 'measured_state.npz', allow_pickle=False) as z:
        t = z['time_s']
        require(t.shape == (7200,) and np.isfinite(t).all() and
                np.allclose(np.diff(t), 1 / 240, atol=1e-8, rtol=0), 'Clock/frame count differs')
        for key in z.files:
            if np.issubdtype(z[key].dtype, np.number):
                require(np.isfinite(z[key]).all(), 'Non-finite trace:' + key)
        for key in ['joint_position_rad', 'joint_velocity_rad_s', 'commanded_joint_position_rad']:
            require(z[key].shape == (7200, 43), 'Incomplete43DOF:' + key)
        require(z['root_position_m'].shape == (7200, 3) and
                z['root_quaternion_wxyz'].shape == (7200, 4) and
                z['object_position_m'].shape == (7200, 2, 3) and
                z['object_quaternion_wxyz'].shape == (7200, 2, 4) and
                z['body_position_m'].shape == (7200, len(z['body_paths']), 3),
                'Root/object/body coverage incomplete')
    return dict(status='TECHNICALLY_COMPLETE_NOT_CONTROL_QUALIFICATION',
                episode_sha256=sha(out / 'episode.json'), trace_sha256=e['trace_sha256'],
                task_checks=e['diagnostic_score']['task_checks'],
                intended_predicates_match=e['diagnostic_score']['task_checks'] == p['expected_task_checks'])


def execute(path, expected):
    p = validate(path, expected)
    require(not (path.parent / 'root_release.private.json').exists() or
            read(path.parent / 'root_release.private.json')['plan_sha256'] == expected, 'Release hash differs')
    runtime = Path(p['runtime'])
    env = dict(os.environ, ACCEPT_EULA='Y', ISAAC_GPU_INDEX='6', OPENBLAS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=f'{runtime}:{runtime / "scripts"}:{ROOT}',
               LD_LIBRARY_PATH='/home/myid/zl00705/envs/sonic-isaac/lib',
               XDG_CACHE_HOME='/dev/shm/robobench_v2dfix_control_cache',
               TMPDIR='/dev/shm/robobench_v2dfix_control_tmp')
    started = time.time()
    with (path.parent / 'actor.log').open('x') as f:
        process = subprocess.Popen(p['argv'], env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = process.wait(timeout=900)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            rc = 124
    result = dict(child_returncode=rc, wall_seconds=time.time() - started,
                  automatic_retries=0, new_model_calls=0, plan_sha256=expected)
    try:
        require(rc == 0, 'Child failed')
        result.update(terminal(p))
        result['returncode'] = 0
    except Exception as exc:
        result.update(status='INCOMPLETE_OR_ENGINEERING_ERROR', error=str(exc), returncode=2)
    save(path.parent / 'process_receipt.private.json', result)
    print(json.dumps(result))
    return result['returncode']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'preflight', 'execute-approved'])
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--expected-plan-sha256')
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare()
        return 0
    require(args.plan and args.expected_plan_sha256, 'Exact approved plan and hash required')
    if args.mode == 'preflight':
        p = validate(args.plan, args.expected_plan_sha256)
        print(json.dumps({'status': 'CPU_CLOSURE_VERIFIED_NOT_RUN', 'files': len(p['runtime_files'])}))
        return 0
    return execute(args.plan, args.expected_plan_sha256)


if __name__ == '__main__':
    raise SystemExit(main())
