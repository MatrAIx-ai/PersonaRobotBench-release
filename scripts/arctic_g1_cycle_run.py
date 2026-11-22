"""One model episode for the explicitly authored native402 hinge exercise."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time

import arctic_g1_cycle_policy as policy
from arctic_g1_cycle_job import load_job, read, artifact
from arctic_g1_cycle_loader import compiled
from arctic_g1_cycle_session import CycleSession
from v2d_autonomous_policy import AutonomousPlanner, run_loop


def run(job, output, *, wall_s=900., request_timeout_s=120.):
    if (type(wall_s) not in (int, float) or not 60 <= wall_s <= 3600
            or type(request_timeout_s) not in (int, float) or not 10 <= request_timeout_s <= 240):
        raise ValueError('Bounded native/model timeouts required')
    contract, candidate, frozen, task, worker = load_job(job)
    job, output = Path(job).resolve(strict=True), Path(output).resolve()
    if list((job / 'spool').glob('*/requests/*.json')) or list((job / 'inference').glob('*/invocation.json')):
        raise ValueError('Preserve the previous trial and prepare a fresh model job')
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema_version='arctic.full_g1_authored402_model_execution/1',
        implementation=policy.IMPLEMENTATION, number=402, status='STARTING',
        contract=artifact(job / 'contract.json'), qualification=contract['qualification'],
        authored_cycle_outcome='NOT_EVALUABLE', physical_outcome='NOT_EVALUABLE', valid_executions=0,
        model_calls=0, source_use_outcome='NOT_VALIDATED', source_persona_outcome='NOT_VALIDATED',
        designed_persona_outcome='N/A', source_motion_replayed=False,
        object_state_writes_after_reset=0, root_state_writes_after_reset=0,
        scope=task['scope'], velocity_disclosure='Native qdot and discrete pose differences differ; original native velocity and unchanged checker retained.')
    worker.base.save(output / 'execution_started.json', report)
    app, session, planner, exit_code = None, None, None, 1
    started = time.monotonic()
    try:
        helpers = compiled(contract['numeric_helpers']['adapter'], '_bound_cycle_numeric_helpers')
        observer = compiled(contract['material_diagnostic']['observer'], '_bound_cycle_material_observer')
        config = read(contract['numeric_helpers']['config']['path'])
        from arctic_g1_kinematics import NativeKinematics
        # Integrity checks occur before importing USD or creating SimulationApp.
        for record in config['input_files']:
            if artifact(record['path']) != record:
                raise ValueError('Qualified numeric/contact geometry input changed')
        from isaacsim import SimulationApp
        gpu = int(os.environ.get('PRB_GPU_INDEX', '0'))
        if gpu < 0:
            raise ValueError('Invalid GPU index')
        app = worker.native.create_sdk_app(SimulationApp,
            dict(headless=True, multi_gpu=False, active_gpu=gpu, physics_gpu=gpu,
                 limit_cpu_threads=4, create_new_stage=False, fast_shutdown=True,
                 extra_args=['--/renderer/multiGpu/enabled=false', '--/app/renderer/enabled=false', '--/app/fastShutdown=true']),
            experience=worker.base.selected_experience(candidate)['path'])
        session = CycleSession(worker, contract['physics_binding'], candidate, frozen,
            config, helpers, NativeKinematics, output, started, wall_s,
            material_observer=observer, material_binding=contract['material_diagnostic'])
        session.start(app)
        env = policy.CycleEnvironment(session.controller, session.read_state,
            contract['physics_binding']['sensors'], output / 'autonomous_events.json')
        env.record([])
        planner = AutonomousPlanner(job / 'spool', task, policy.response_schema(),
            timeout=request_timeout_s, max_decisions=policy.MAX_DECISIONS)
        result = run_loop(env, planner, max_actions=policy.MAX_ACTIONS, max_sim_seconds=policy.MAX_SIM_SECONDS)
        planner.close(result['status'])
        session.close_trace()
        score = session.score()
        worker.base.save(output / 'authored_cycle_score.json', score)
        # The full raw motor/broker audit runs after SDK shutdown in the outer
        # route. Keep this native recording unqualified until that succeeds;
        # loading the complete trace beside Kit would duplicate its memory.
        load_job(job)
        report.update(status='MODEL_AUTHORED_CYCLE_RECORDED_AWAITING_AUDIT', termination=result['status'],
            authored_cycle_outcome=score['authored_cycle_outcome'],
            physical_outcome='PENDING_POST_SHUTDOWN_AUDIT', valid_executions=0,
            inference_action_audit='PENDING_POST_SHUTDOWN_CPU_AUDIT',
            physical_execution_completed=True,
            executed_actions=len(read(output / 'autonomous_events.json')),
            frames=session.frames, physical_step_callback_count=session.clock.events,
            simulation_time_s=session.clock.time, policy_simulation_time_s=session.clock.time-env.start,
            trace=artifact(output / 'trace.jsonl.gz'), object_initialization=session.initialization,
            initial_setup_outcome='PASS', initial_penetration_max_m=session.penetration,
            planner_attempt_id=planner.attempt_id, planner_attempt_folder=str(planner.folder),
            worker_exit_code_requested=0)
        exit_code = 0
    except Exception as error:
        if planner is not None:
            try:
                planner.close('error')
            except Exception as close_error:
                report['planner_close_error'] = str(close_error)
        report.update(status='ERROR', error_type=type(error).__name__, error=str(error),
                      valid_executions=0, worker_exit_code_requested=1)
        raise
    finally:
        if session is not None:
            try:
                session.close_trace()
            except Exception as error:
                exit_code = 1
                report.update(status='ERROR', valid_executions=0, trace_close_error=str(error), worker_exit_code_requested=1)
        report['accepted_decisions'] = len(planner.decisions) if planner is not None else 0
        report['model_calls'] = len(list((job / 'inference').glob('*/invocation.json')))
        report['model_requests'] = len(list((job / 'spool').glob('*/requests/*.json')))
        report['model_usage_status'] = 'invocation_receipts_observed_at_worker_exit'
        report['wall_s_before_shutdown'] = time.monotonic()-started
        release = session.release_callbacks if session is not None else lambda: None
        try:
            worker.base.save(output / 'verification.json', report)
        except BaseException:
            if app is not None:
                worker.base.finish_candidate_worker(app, output, exit_code=1, release_callback=release)
            raise
        if app is not None:
            worker.base.finish_candidate_worker(app, output, exit_code=exit_code, release_callback=release)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--wall-seconds', type=float, default=900.)
    parser.add_argument('--request-timeout', type=float, default=120.)
    args = parser.parse_args()
    run(args.job, args.out, wall_s=args.wall_seconds, request_timeout_s=args.request_timeout)


if __name__ == '__main__':
    main()
