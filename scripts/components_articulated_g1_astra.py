"""Model orchestration around an exact qualified505 native physics producer.

This wrapper supplies no reference actions. It rejects infeasible complete
actions before delegating accepted requests to the qualified native controller.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import traceback

import numpy as np
import components_articulated_g1 as native


def action_schema():
    """Advertise only speeds supported by the unchanged native controller."""
    from v2d_autonomous_policy import schema
    value=schema(['open_step','close_step','observe','done'],['furniture'],['handle'])
    value['properties']['steps']['items']['properties']['action']['properties']['speed_scale']['maximum']=1.
    return value


def preflight_action(env, action):
    """Read-only native whole-action reachability/rate/time check."""
    skill=action['skill']
    if skill=='done':return None
    if skill=='observe':
        seconds=float(action['duration_s'])
        if (not math.isfinite(seconds) or seconds<=0
                or env.time+max(1,math.ceil(seconds/env.dt))*env.dt>100+1e-8):
            return dict(status='failed',reason='Requested observation exceeds remaining simulation time')
        return None
    if skill not in ('open_step','close_step') or action.get('object')!='furniture' or action.get('target')!='handle':
        return dict(status='failed',reason='Unsupported native drawer action')
    measured=np.asarray(env.robot.get_joint_positions()[0],float);previous=np.asarray(env.commanded,float)
    current=np.asarray(env.tool.get_world_poses()[0][0]);q0=float(env.furniture.get_joint_positions()[0,0])
    duration=.6
    try:
        _,targets=native.drawer_motion_targets(env.spec,q0,1 if skill=='open_step' else -1,current,float(action['speed_scale']))
        if not targets:return dict(status='failed',reason='Mechanical travel limit reached')
        for label,target,seconds in targets:
            keys,minimum,_,_=native.plan_native_line(env.stage,env.names,measured,previous,target,env.graph,env.spec['native_g1'])
            duration+=math.ceil(max(seconds,minimum)/env.dt)*env.dt
            measured=previous=keys[-1]
        if env.time+duration>100:
            return dict(status='failed',reason='Complete native action exceeds remaining simulation time',estimated_action_seconds=duration)
    except (ValueError,RuntimeError) as exc:
        return dict(status='failed',reason='Complete native action is infeasible before actuation',detail=str(exc))
    return None


class ModelEnvironment(native.NativeEnvironment):
    def execute(self, action):
        rejection=preflight_action(self,action)
        if rejection is not None:return rejection
        return super().execute(action)

    def observe(self):
        observation=super().observe()
        observation['control']+=' Each complete action is checked before motion and may be rejected as unreachable; inspect the measured checker to decide when done.'
        return observation


def public_spec(spec, source_clip_id):
    """Separate authoritative source identity from the reviewed mechanics ID."""
    source=spec['source_sample']
    if (spec['number']!=505 or source['number']!=source_clip_id
            or spec['config']['sample']!={key:source[key] for key in ('dataset','sample_id')}):
        raise ValueError('Native public source and checker binding differ')
    value=copy.deepcopy(spec)
    value.update(number=source_clip_id,source_clip_id=source_clip_id,mechanics_template_clip_id=505)
    return value


def run_model(args, qualification, spec, environment_type=ModelEnvironment, implementation_files=()):
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    if spec['source_sample']!=qualification['source_sample']:raise ValueError('Qualified source identity mismatch')
    public_spec(spec,args.clip)
    from isaacsim import SimulationApp
    gpu=int(os.environ.get('ISAAC_GPU_INDEX','0'))
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=8,create_new_stage=False,
        extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false',
                    '--/physics/updateToUsd=true','--/physics/updateVelocitiesToUsd=true','--/physics/enableUSDNoticeHandler=true']))
    env=planner=None
    report=dict(clip_id=args.clip,source_clip_id=args.clip,mechanics_template_clip_id=505,
        parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},status='FAILED',
        scope=native.SCOPE,source_sample=spec['source_sample'],source_motion_status='NOT_RECONSTRUCTED',source_persona_evaluation='N/A',
        persona_evaluation_scope='task_only_no_persona_checker',persona_checker={'outcome':'N/A','reason':native.fixture.PERSONA['reason']},
        target_joint_commands_after_reset=0,object_pose_updates_after_reset=0,external_object_forces=0,robot_object_constraints=0,
        qualification_sha256=hashlib.sha256(args.qualification.read_bytes()).hexdigest(),reference_actions_supplied=False)
    try:
        import omni.usd
        from v2d_autonomous_policy import AutonomousPlanner,run_loop
        from b01_task_catalog import component_key
        from component_source_context import load_context,attach_context
        native.build_native_scene(args.out/'initial.usda',spec)
        native.fixture.write_json(args.out/'scene.json',public_spec(spec,args.clip))
        omni.usd.get_context().open_stage(str(args.out/'initial.usda'))
        for _ in range(8):app.update()
        env=environment_type(args,spec,omni.usd.get_context().get_stage())
        task=dict(key=component_key(args.clip),clip_id=args.clip,source_clip_id=args.clip,mechanics_template_clip_id=505,
            source_sample=spec['source_sample'],instruction=spec['source_sample']['action'],
            persona=native.fixture.PERSONA,scope=native.SCOPE,assumptions=spec['assumptions'],success_criteria=spec['config'],skill_contract=env.observe()['control'])
        task=attach_context(task,load_context(Path(__file__).resolve().parents[1],args.clip))
        planner=AutonomousPlanner(args.planner_spool,task,action_schema(),max_decisions=args.max_decisions)
        env.planner=planner;report['loop']=run_loop(env,planner,max_actions=30,max_sim_seconds=100.)
        # Preserve the fixture's completion hold, bounded by its original budget.
        ticks=max(0,min(480,math.floor((100.-env.time+1e-8)/env.dt)))
        if ticks:env.hold(float(np.nextafter(ticks*env.dt,0.)),'completion_window')
        report['status']='EXECUTED'
    except Exception as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());print(report['traceback'],flush=True)
    finally:
        if planner:
            report['astra_decisions']=planner.decisions;planner.close('failed' if report.get('error') else 'completed')
        if env is not None:
            env.steps_file.close()
            if env.trace:
                result,bound,data=env.check()
                report.update(task_checker=result,final_joint_position=env.trace[-1]['joint_position'],final_sim_seconds=env.time,
                    peak_tool_contact_N=env.peak_contact,contact_impulse_Ns=env.contact_impulse,
                    max_joint_speed=max(abs(x['joint_velocity']) for x in env.trace),native_live_settings=env.live_settings,
                    physics_validation='PASS' if max(abs(x['joint_velocity']) for x in env.trace)<10 else 'FAIL_RUNAWAY_DYNAMICS',
                    mechanical_quality='NOT_YET_AUDITED',raw_contact_pairs=list(env.contact_pairs.values()),native_joint_count=len(env.names),
                    native_body_paths=env.body_paths,contact_report_error=env.contact_error,mount_break=env.mount_break)
                for name,value in [('trace.json',env.trace),('measurements.json',env.frames),('checker_config.json',bound),('checker_input.json',data),
                    ('execution_events.json',env.events),('native_paths.json',env.paths)]:native.fixture.write_json(args.out/name,value)
        root=Path(__file__).resolve().parents[1]
        report['implementation_sha256']={name:hashlib.sha256((root/'scripts'/name).read_bytes()).hexdigest() for name in
            ('components_articulated.py','components_articulated_g1.py','components_articulated_g1_astra.py','components_g1_mounted_tool.py',*implementation_files)}
        native.fixture.write_json(args.out/'verification.json',report)
        print('ARTICULATED_G1_MODEL_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('astra_decisions','loop','raw_contact_pairs','native_live_settings')}),flush=True)
        app.close()
    return 1 if report.get('error') else 0


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--clip',type=int,choices=[505],required=True)
    parser.add_argument('--mode',choices=['astra'],required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--planner-spool',type=Path,required=True);parser.add_argument('--max-decisions',type=int,default=12)
    parser.add_argument('--qualification',type=Path,required=True);args=parser.parse_args()
    from native_articulated505_qualification import validate_manifest,verify_files
    qualification=validate_manifest(args.qualification)
    verify_files(Path(__file__).resolve().parents[1],qualification['producer']['source_files'])
    return run_model(args,qualification,native.fixture.make_spec(args.clip))


if __name__=='__main__':raise SystemExit(main())
