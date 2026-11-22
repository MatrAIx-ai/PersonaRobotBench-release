"""Single frozen recook/world/replay pipeline; no inference or physics execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(value, message):
    if not value:
        raise ValueError(message)


def run(command, log, env, timeout=900):
    started = time.time()
    with log.open('x') as f:
        p = subprocess.Popen(command, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            rc = 124
    return dict(returncode=rc, wall_seconds=time.time() - started, pid=p.pid,
                command=command, log_sha256=sha(log))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--expected-plan-sha256', required=True)
    parser.add_argument('--execute-approved', action='store_true')
    args = parser.parse_args()
    require(args.execute_approved and sha(args.plan) == args.expected_plan_sha256, 'Explicit exact root release required')
    plan = read(args.plan)
    for path, digest in plan['source_hashes'].items():
        require(sha(path) == digest, 'Reviewed source changed:' + path)
    for path, digest in plan['actual_input_hashes'].items():
        require(sha(path) == digest, 'Measured input changed:' + path)
    bundle = args.plan.parent
    env = dict(os.environ, **plan['environment'])
    status = dict(schema='b07_v2dfix_grab465_postprocess_receipt.v1', plan_sha256=sha(args.plan),
                  SDK_start_budget=2, explicit_physics_steps=0, model_calls=0, automatic_retries=0)
    result = 2
    try:
        status['recook_process'] = run(plan['recook'], bundle / 'recook.log', env)
        require(status['recook_process']['returncode'] == 0, 'Recook process failed')
        cook = read(bundle / 'cooked/report.json')
        ep = read(Path(plan['input']) / 'episode.json')
        require(cook['status'] == 'COOKED_RECIPE_AUDIT_COMPLETE' and
                not cook['unsupported'] and not cook['missing_cooked'] and not cook['failures'] and
                cook['all_scoped_meshes_cooked'] and cook['all_cooked_recipes_numerically_contained'] and
                cook['source_scene_unchanged'] and cook['trace_sha256'] == ep['trace_sha256'] and
                cook['episode_sha256'] == sha(Path(plan['input']) / 'episode.json') and
                cook['scene_sha256'] == ep['asset_scene_sha256'] and cook['physics_steps'] == 0,
                'Recook semantics/binding incomplete')
        # CPU geometry and the one already-approved SDK replay are independent.
        world_log = (bundle / 'world.log').open('x')
        world = subprocess.Popen(plan['world'], env=env, stdout=world_log, stderr=subprocess.STDOUT)
        try:
            status['render_process'] = run(plan['render'], bundle / 'render_wrapper.log', env)
            world_rc = world.wait(timeout=900)
        finally:
            if world.poll() is None:
                world.terminate()
                world.wait(timeout=10)
            world_log.close()
        status['world_returncode'] = world_rc
        require(status['render_process']['returncode'] == world_rc == 0, 'Geometry or replay technical process failed')
        require(read(bundle / 'replay05_process.private.json')['status'] == 'TECHNICAL_REPLAY_VERIFIED',
                'Replay semantic/full-decode guard failed')
        status.update(status='POSTPROCESS_ARTIFACTS_COMPLETE_PENDING_INDEPENDENT_QUALIFICATION',
                      world_report_sha256=sha(bundle / 'world_geometry.private.json'),
                      replay_report_sha256=sha(bundle / 'replay/render.json'))
        result = 0
    except Exception as exc:
        status.update(status='POSTPROCESS_ERROR_NO_ACCEPTANCE', error=type(exc).__name__ + ': ' + str(exc))
    (bundle / 'postprocess_receipt.private.json').write_text(json.dumps(status, indent=2) + '\n')
    print(json.dumps(status))
    return result


if __name__ == '__main__':
    raise SystemExit(main())
