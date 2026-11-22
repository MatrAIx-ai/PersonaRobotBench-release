"""Model-only orchestration of the unchanged, qualified native521 tap core."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback
from types import ModuleType

import numpy as np
from native_tap521_qualification import BUDGET, SOURCE, SCOPE, TERMINATION, FAMILY, sha


def verify_before_app(job):
    """Keep CPU USD validation out of the native SDK's interpreter."""
    job = Path(job).resolve()
    checked = subprocess.run([sys.executable, str(job/'scripts/native_tap521_qualification.py'),
        '--verify-job', str(job)], cwd=job, capture_output=True, text=True, check=True, timeout=180)
    value = json.loads(checked.stdout)
    return value['prepared'], value['qualification']


def load_core(job):
    job = Path(job).resolve()
    os.environ['PRB_TAP_PRODUCER_ROOT'] = str(job)
    path = job/'scripts/native_tap521_core.py'
    source = path.read_bytes()
    expected = json.loads((job/'native_tap521_qualification.json').read_text())['producer']['worker_sha256']
    if __import__('hashlib').sha256(source).hexdigest() != expected: raise ValueError('Native core bytes changed')
    core = ModuleType('native_tap521_core'); core.__file__ = str(path)
    exec(compile(source, str(path), 'exec'), core.__dict__)
    if core.ROOT != job: raise ValueError('Native core root differs from prepared job')
    return core


def action_schema():
    from v2d_autonomous_policy import schema
    value = schema(['open', 'close', 'observe', 'done'], ['target'], ['work'])
    value['properties']['steps']['items']['properties']['action']['properties']['grip_scale'] = dict(type='number', enum=[1.])
    return value


def preflight_action(env, action, core):
    """No actuation or clock mutation before the complete action fits the budget."""
    skill = action['skill']
    if skill == 'done': return None
    # SDK failures remain execution errors, not safe action rejections.
    measured = env.robot.get_joint_positions()[0] if skill in ('open','close') else None
    try:
        if skill == 'observe':
            requested = float(action['duration_s'])
            if not math.isfinite(requested) or requested <= 0: raise ValueError('Invalid observation duration')
            seconds = max(.1, requested)
            ticks = math.ceil(seconds/env.dt)
        elif skill in ('open', 'close') and action.get('object') == 'target' and action.get('target') == 'work':
            speed = float(action['speed_scale'])
            if not math.isfinite(speed) or not .5 <= speed <= 1.5: raise ValueError('Unsupported advertised speed')
            target = core.b01_tap.ORIGIN + np.array([.055 if skill == 'open' else 0., 0., 0.])
            keys, minimum, _, _ = core.plan_native_line(env.scene.stage, env.names,
                measured, env.command, target, env.graph, env.spec['native_g1'])
            keys = np.asarray(keys)
            if keys.ndim != 2 or keys.shape[1] != 43 or not np.isfinite(keys).all(): raise ValueError('Invalid planned native targets')
            for index, name in enumerate(env.names):
                low, high = env.bounds[name]
                if np.any(keys[:,index] < low-1e-7) or np.any(keys[:,index] > high+1e-7):
                    raise ValueError('Complete native path exceeds original command limit: '+str(name))
            ticks = math.ceil(max(1.2/speed, minimum)/env.dt) + math.ceil(2.5/env.dt)
        else:
            raise ValueError('Unsupported native521 action')
        if env.steps + ticks > BUDGET['action_deadline_step']:
            return dict(status='failed', reason='Complete action exceeds remaining bounded episode; no motion executed',
                        requested_physics_steps=ticks, remaining_action_steps=max(0, BUDGET['action_deadline_step']-env.steps))
    except (ValueError, RuntimeError) as exc:
        return dict(status='failed', reason='Complete native action rejected before motion', detail=str(exc))
    return None


def model_environment(core, source=SOURCE, mechanics_template=None):
    if source != SOURCE or mechanics_template is not None: raise ValueError('Only independently qualified own521 is admitted')
    class ModelEnvironment(core.NativeTap):
        def execute(self, action):
            rejected = preflight_action(self, action, core)
            return rejected if rejected is not None else super().execute(action)

        def observe(self):
            result = super().observe()
            positions, quaternions = self.bodies.get_world_poses()
            result.update(clip_id=521, source_clip_id=521, native_family=FAMILY, source_sample=source, source_persona_status='N/A',
                native_robot_joint_names=self.names, robot_joint_positions=self.robot.get_joint_positions()[0].tolist(),
                actual_tool_position_m=positions[self.tool_index].tolist(),
                actual_tool_quaternion_wxyz=quaternions[self.tool_index].tolist(),
                reservoir_fraction=self.reservoir_fraction, termination_contract=TERMINATION,
                model_budget=BUDGET, remaining_action_seconds=max(0., (BUDGET['action_deadline_step']-self.steps)*self.dt),
                control='open/close slide the rigid mounted gate through native joint drives and include2.5s flow settling. '
                    'Each complete action is checked before motion. Grip is fixed; duration_s affects observe only. '
                    'A rejected action leaves the measured state unchanged. One second of completion hold is reserved.')
            return result
    return ModelEnvironment


def task_contract(env, source=SOURCE, mechanics_template=None):
    if source != SOURCE or mechanics_template is not None: raise ValueError('Only own521 public task is admitted')
    from b01_task_catalog import component_key
    from b01_physics import PERSONA
    number=source['number']
    key=component_key(521)
    value=dict(key=key, clip_id=number, source_clip_id=number, native_family=FAMILY, source_sample=source, instruction=source['action'],
        persona=PERSONA, scope=SCOPE, assumptions=env.spec['assumptions'], success_criteria=env.spec['config'],
        skills=env.skills, skill_contract=env.observe()['control'], model_budget=BUDGET, termination_contract=TERMINATION)
    return value


def terminal_evidence(env):
    result = env.check()[0]
    if result.get('outcome') == 'PASS': return dict(task_checker=result, time_s=env.time, source_persona='N/A')
    return None


def finalize(args, env, planner, app, report, core):
    """Retain real decisions, primary errors and partial artifacts; always close SDK."""
    from b01_physics import write
    errors = []
    def attempt(label, operation):
        try: return operation()
        except Exception as exc:
            errors.append(dict(stage=label, error=repr(exc), traceback=traceback.format_exc()))
            return None
    try:
        try:
            if planner is not None:
                report['astra_decisions'] = list(planner.decisions)
                attempt('planner_close', lambda: planner.close('failed' if report.get('error') else 'completed'))
            report['model_calls'] = len(report.get('astra_decisions', []))
            report['model_call_count_scope'] = 'Accepted receipt-verified decisions; failed provider invocations remain separately in broker artifacts'
            if env is not None:
                for name, field in [('trace.json', 'trace'), ('measurements.json', 'frames'),
                                    ('execution_events.json', 'events'), ('native_paths.json', 'paths')]:
                    if hasattr(env, field): attempt(name, lambda name=name, field=field: write(args.out/name, getattr(env, field)))
                if getattr(env, 'frames', None):
                    checked = attempt('terminal_checker', env.check)
                    if checked is not None:
                        result, bound, data = checked
                        report.update(task_checker=result, final_sim_seconds=env.time, final_measurements=env.frames[-1]['measurements'],
                            reservoir_fraction=env.reservoir_fraction, contact_pairs=env.contact_pairs,
                            native_joint_count=len(env.names), native_body_paths=list(env.bodies.prim_paths),
                            mount_break=env.mount_break, contact_report_error=env.contact_error,
                            physics_validation='RAW_OBSERVATIONS_REQUIRING_INDEPENDENT_AUDIT')
                        attempt('checker_config.json', lambda: write(args.out/'checker_config.json', bound))
                        attempt('checker_input.json', lambda: write(args.out/'checker_input.json', data))
                def particles(filename, positions, times):
                    payload = dict(positions=np.asarray(getattr(env, positions), np.float32),
                        times=np.asarray(getattr(env, times)), particle_ids=np.arange(env.spec['particle_count']))
                    if filename == 'raw_flow_particles.npz': payload['steps'] = np.asarray(env.raw_flow_steps)
                    np.savez_compressed(args.out/filename, **payload)
                for filename, positions, times in [('trace_particles.npz', 'particle_trace', 'particle_times'),
                                                   ('raw_flow_particles.npz', 'raw_flow_points', 'raw_flow_times')]:
                    if hasattr(env, positions): attempt(filename, lambda filename=filename, positions=positions, times=times: particles(filename, positions, times))
        except Exception as exc:
            errors.append(dict(stage='partial_environment_finalization',error=repr(exc),traceback=traceback.format_exc()))
        finally:
            if env is not None and getattr(env, 'native_log', None) is not None: attempt('native_log_close', env.native_log.close)
        implementation = attempt('implementation_hashes', lambda: {name:sha(Path(__file__).parent/name) for name in
            ('native_tap521_core.py', 'components_tap521_g1_astra.py', 'b01_tap.py', 'b01_particles.py',
             'b01_physics.py', 'components_articulated_g1.py', 'components_g1_mounted_tool.py')})
        if implementation is not None: report['implementation_sha256'] = implementation
        report.setdefault('model_calls',len(report.get('astra_decisions',[])))
        report['finalization_errors'] = list(errors)
        if errors: report.update(status='FAILED', terminal_scoring_error=errors[0]['error'])
        try:
            write(args.out/'verification.json', report)
        except Exception as exc:
            report.update(status='FAILED', verification_write_error=repr(exc))
            # Never call the auxiliary zero-model fallback for an actual trial.
            (args.out/'verification.json').write_text(json.dumps(report, indent=2, allow_nan=False, default=repr)+'\n')
    finally:
        if app is not None:
            try: app.close(exit_code=1 if report.get('error') or report.get('status') != 'EXECUTED' else 0)
            except Exception as exc:
                report.update(status='FAILED', sdk_close_error=repr(exc))
                (args.out/'verification.json').write_text(json.dumps(report, indent=2, allow_nan=False, default=repr)+'\n')


def parser(clip_choices=(521,)):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip', type=int, choices=clip_choices, required=True); p.add_argument('--mode', choices=['astra'], required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--qualification', type=Path, required=True); p.add_argument('--planner-spool', type=Path, required=True)
    p.add_argument('--max-decisions', type=int, choices=[4], required=True)
    return p


def main(source_adapter=None):
    if source_adapter is not None: raise ValueError('Own521 qualification does not admit siblings')
    args = parser().parse_args(); job = Path(__file__).resolve().parents[1]
    prepared, qualification = verify_before_app(job)
    source=SOURCE
    if args.candidate.resolve() != job/'candidate' or args.qualification.resolve() != job/'native_tap521_qualification.json':
        raise ValueError('Qualified candidate/manifest path differs')
    args.out = args.out.resolve(); args.out.mkdir(parents=True, exist_ok=False)
    core = load_core(job); env = app = planner = None
    report = dict(clip_id=args.clip, source_clip_id=args.clip, native_family=FAMILY, source_sample=source, status='FAILED', scope=SCOPE,
        parameters={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
        persona_evaluation_scope='task_only_no_persona_checker', source_persona_evaluation='N/A',
        persona_checker=dict(outcome='N/A', reason='No source-persona checker'), source_motion_status='NOT_RECONSTRUCTED',
        reference_actions_supplied=False, qualification_sha256=sha(args.qualification), model_budget=BUDGET,
        termination_contract=TERMINATION, object_pose_updates_after_reset=0, external_object_forces=0,
        robot_object_constraints=0, particle_pose_updates_after_reset=0, particle_creation_or_deletion_after_reset=0)
    try:
        from isaacsim import SimulationApp
        app = SimulationApp(dict(headless=True, multi_gpu=False, active_gpu=0, physics_gpu=0, limit_cpu_threads=8,
            create_new_stage=False, extra_args=['--/app/vulkan=true', '--/renderer/multiGpu/enabled=false', '--/renderer/asyncInit=false']))
        import omni.usd
        from b01_physics import write
        from v2d_autonomous_policy import AutonomousPlanner, run_loop
        from component_source_context import attach_context, load_context
        scene, spec = core.build(args)
        if spec['source_sample'] != SOURCE or spec['config'] != qualification['original_config']: raise ValueError('Native source/checker mismatch')
        spec.update(source_clip_id=521,native_family=FAMILY)
        omni.usd.get_context().open_stage(str(args.out/'initial.usda'))
        for _ in range(8): app.update()
        cls = model_environment(core,source); env = cls.__new__(cls); cls.__init__(env, args, spec, scene)
        spec.update(tracked_paths=list(env.bodies.prim_paths), joint_names=env.names)
        write(args.out/'scene.json', spec)
        task = attach_context(task_contract(env,source), load_context(job, args.clip))
        planner = AutonomousPlanner(args.planner_spool, task, action_schema(), max_decisions=4)
        report['loop'] = run_loop(env, planner, max_actions=16,
            max_sim_seconds=BUDGET['action_deadline_step']/240.-1., terminal_check=lambda: terminal_evidence(env))
        env.move(env.command, 1., 'completion_window')
        report.update(status='EXECUTED', termination_reason=report['loop']['status'])
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
        print(report['traceback'], flush=True)
    finally:
        finalize(args, env, planner, app, report, core)
    return 1 if report.get('error') or report['status'] != 'EXECUTED' else 0


if __name__ == '__main__': raise SystemExit(main())
