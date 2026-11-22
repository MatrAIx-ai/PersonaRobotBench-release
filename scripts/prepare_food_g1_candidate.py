"""Prepare/run explicit auxiliary controls for the native-G1 peeler candidate.

This is not a released task runner and never performs model inference. Existing
source motion and older attempts remain untouched. The ordinary food fixture
route stays available; no G1 readiness is inferred from preparation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from components_food import PEELING_CLIPS
from components_runtime import resolve_runtime
from prepare_component_astra import prepare_component


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip', type=int, choices=PEELING_CLIPS, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=('reference', 'no-action', 'wrong-action'), required=True)
    parser.add_argument('--execute', action='store_true', help='Explicitly run an auxiliary physical control')
    parser.add_argument('--timeout', type=float, default=900.)
    parser.add_argument('--mount-offset-m', nargs=3, type=float,
                        help='Explicit authored native palm-to-tool world offset at reset')
    parser.add_argument('--clear-workholding', action='store_true',
                        help='Explicit authored end-face jig clearance repair')
    parser.add_argument('--retract-clearance-m', type=float, default=0.,
                        help='Explicit outward clearance before native axial withdrawal')
    parser.add_argument('--peel-radial-offset-m', type=float, default=0.)
    parser.add_argument('--velocity-feedforward', action='store_true')
    parser.add_argument('--control-horizon-s', type=float, default=0.)
    parser.add_argument('--control-prehold-s', type=float)
    parser.add_argument('--control-target', action='append', default=[])
    parser.add_argument('--solver-iterations', nargs=2, type=int)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    job = out/'job'
    prepared = prepare_component(args.clip, job, persona='A')
    prepared.update(scope='EXPERIMENTAL_NATIVE_G1_MOUNTED_PEELER',
        embodiment='native_43dof_fixed_base_G1', candidate_not_admitted=True)
    command = list(prepared['simulation_command'][1:])
    command[0] = 'scripts/components_food_g1.py'
    command[command.index('--mode')+1] = args.mode
    command[command.index('--out')+1] = 'evidence'
    i = command.index('--planner-spool')
    del command[i:i+2]
    if args.mount_offset_m is not None:
        command += ['--g1-tool-offset-m', *map(str, args.mount_offset_m)]
    if args.clear_workholding:
        command += ['--g1-clear-workholding']
    if args.retract_clearance_m:
        command += ['--g1-retract-clearance-m', str(args.retract_clearance_m)]
    if args.peel_radial_offset_m:
        command += ['--g1-peel-radial-offset-m', str(args.peel_radial_offset_m)]
    if args.velocity_feedforward:
        command += ['--g1-velocity-feedforward']
    if args.control_horizon_s:
        command += ['--g1-control-horizon-s', str(args.control_horizon_s)]
    if args.control_prehold_s is not None:
        command += ['--g1-control-prehold-s', str(args.control_prehold_s)]
    for target in args.control_target:
        command += ['--g1-control-target', target]
    if args.solver_iterations is not None:
        command += ['--g1-solver-iterations', *map(str, args.solver_iterations)]
    prepared['simulation_command'] = ['python', *command]
    # A new candidate's prepared file is updated before any execution/freeze.
    (job/'prepared.json').write_text(json.dumps(prepared, indent=2)+'\n')
    runtime = resolve_runtime(Path(__file__).resolve().parents[1])
    native = runtime.command(command)
    manifest = dict(schema='food.native_g1_candidate/1', clip_id=args.clip,
        mode=args.mode, command=list(map(str, native)), runtime=runtime.record(),
        prepared_sha256=hashlib.sha256((job/'prepared.json').read_bytes()).hexdigest(),
        new_model_calls=0, original_source_motion_modified=False,
        status='PREPARED_NOT_EXECUTED', independent_evaluation=False,
        reference_scope='Auxiliary authored engineering control, not source replay or persona success')
    write(out/'candidate.json', manifest)
    if not args.execute:
        return 0
    queued = time.monotonic()
    error = None
    with runtime.lock(), (out/'native.log').open('x') as log:
        start = time.monotonic()
        queue_wait_s = start-queued
        process = subprocess.Popen(native, cwd=job, env=runtime.environment(job),
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired as exc:
            error = str(exc)
            code = None
        finally:
            if process.poll() is None:
                from astra_process import terminate_group
                terminate_group(process)
        active_s = time.monotonic()-start
    report = job/'evidence/verification.json'
    result = json.loads(report.read_text()) if report.exists() else {}
    execution = dict(returncode=code, elapsed_s=active_s, queue_wait_s=queue_wait_s, report=str(report),
        task_outcome=result.get('task_checker', {}).get('outcome'),
        physical_quality_scope='Original runaway-material gate only; full native robot collision acceptance pending',
        error=error or result.get('error'), new_model_calls=0)
    write(out/'execution.json', execution)
    print(json.dumps(execution))
    return code or (1 if execution['error'] or not result else 0)


if __name__ == '__main__':
    raise SystemExit(main())
