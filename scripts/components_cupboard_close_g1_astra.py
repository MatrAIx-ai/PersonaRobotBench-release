"""Bounded model orchestration of the unchanged qualified503 cupboard mechanics."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np
import components_cupboard_close_g1 as native
from native_cupboard503_qualification import BUDGET,FAMILY,SOURCE,SCOPE,TERMINATION,sha

TARGETS={'door_0.70_rad':.70,'door_0.35_rad':.35,'door_0.04_rad':.04}


def action_schema():
    from v2d_autonomous_policy import schema
    value=schema(['close','observe','done'],['furniture'],list(TARGETS))
    properties=value['properties']['steps']['items']['properties']['action']['properties']
    properties['speed_scale']=properties['grip_scale']=dict(type='number',enum=[1.])
    return value


def preflight_action(env,action):
    """Plan the complete native sequence without issuing any command or clock step."""
    if action['skill']=='done':return None
    # Native observation failures invalidate execution; they are not model
    # action rejections. Keep SDK calls outside expected feasibility handling.
    if action['skill']=='close':
        q0=float(env.furniture.get_joint_positions()[0,0])
        measured=np.asarray(env.robot.get_joint_positions()[0]);previous=np.asarray(env.commanded)
        current=np.asarray(env.tool.get_world_poses()[0][0])
    try:
        if action.get('speed_scale')!=1. or action.get('grip_scale')!=1.:raise ValueError('Fixed qualified speed and grip required')
        if action['skill']=='observe':
            seconds=float(action['duration_s'])
            if not math.isfinite(seconds)or seconds<=0:raise ValueError('Finite positive observation duration required')
            ticks=math.ceil(seconds/env.dt)
        elif action['skill']=='close'and action.get('object')=='furniture'and action.get('target')in TARGETS:
            q1=TARGETS[action['target']];native.validate_closing(env.spec,q0,q1)
            start=native.fixture.handle_point(env.spec,q0,1);end=native.fixture.handle_point(env.spec,q1,1)
            ticks=math.ceil(.6/env.dt)
            for target,seconds in [(np.r_[current[:2],1.12],.5),(np.r_[start[:2],1.12],.7),(start,.6)]:
                keys,minimum,_=native.opening.plan_cupboard_line(env.stage,env.names,measured,previous,target,env.graph,env.spec['native_g1'])
                ticks+=math.ceil(max(seconds,minimum)/env.dt);measured=previous=keys[-1]
            keys,minimum,_=native.plan_closing_arc(env.stage,env.spec,env.names,measured,previous,q0,q1,env.graph,env.spec['native_g1'])
            ticks+=math.ceil(max(3.,minimum)/env.dt);measured=previous=keys[-1]
            _,minimum,_=native.opening.plan_cupboard_line(env.stage,env.names,measured,previous,np.r_[end[:2],1.12],env.graph,env.spec['native_g1'])
            ticks+=math.ceil(max(.6,minimum)/env.dt)
        else:raise ValueError('Unsupported exact503 action')
        planned_ticks=ticks
        if action['skill']=='close':ticks=max(ticks,math.ceil(BUDGET['closing_admission_reserve_s']/env.dt))
        if env.step+ticks>BUDGET['action_deadline_step']:
            return dict(status='failed',reason='Complete action exceeds remaining episode; no motion executed',
                requested_steps=ticks,planned_native_steps=planned_ticks,remaining_steps=max(0,BUDGET['action_deadline_step']-env.step))
    except (ValueError,RuntimeError)as exc:
        return dict(status='failed',reason='Complete native action rejected before motion',detail=str(exc))
    return None


class ModelEnvironment(native.CloseCupboardEnvironment):
    def execute(self,action):
        rejection=preflight_action(self,action)
        if rejection is not None:return rejection
        if action['skill']=='done':return dict(status='success',finished=True)
        if action['skill']=='observe':
            result=super().execute(dict(skill='observe',duration_s=float(action['duration_s'])))
        else:result=super().execute(dict(skill='auxiliary_close_to',target_rad=TARGETS[action['target']]))
        return {**result,'status':'success'}

    def observe(self):
        value=super().observe()
        value.update(native_family=FAMILY,source_sample=SOURCE,source_persona_status='N/A',model_admitted=True,
            model_budget=BUDGET,termination_contract=TERMINATION,
            remaining_sim_seconds=max(0,(BUDGET['action_deadline_step']-self.step)*self.dt),
            control='Close the passive cupboard toward door_0.70_rad, door_0.35_rad or door_0.04_rad. Each closing must decrease the measured angle by at most 0.4 rad. '
                'Speed/grip are fixed at 1. The complete native approach, contact arc, release and settling sequence is checked before motion. '
                'Each closing requires at least 30 seconds remaining, or its longer planned duration; native feedback can change the duration estimate. '
                'Unreachable or over-budget actions are rejected without motion. duration_s affects observe only; one second of completion hold is reserved.')
        return value


def terminal_evidence(env):
    result=env.check()[0]
    return dict(task_checker=result,time_s=env.time)if result.get('outcome')=='PASS'else None


def finalize(args,env,planner,app,report):
    errors=report.setdefault('finalization_errors',[])
    if planner is not None:
        report['astra_decisions']=list(planner.decisions)
        try:planner.close('failed'if report.get('error')else'completed')
        except Exception as exc:
            errors.append(dict(stage='planner_close',error=repr(exc)))
            report.setdefault('error','FinalizationError: '+repr(exc));report['status']='FAILED'
    report['model_calls']=len(report.get('astra_decisions',[]))
    report['model_call_count_scope']='Accepted receipt-verified decisions; failed provider invocations remain in broker artifacts'
    report['mechanical_quality']='REQUIRES_INDEPENDENT_18_CHECK_AUDIT'
    try:report['model_orchestrator_sha256']=sha(__file__)
    except Exception as exc:
        errors.append(dict(stage='model_orchestrator_hash',error=repr(exc)))
        report.setdefault('error','FinalizationError: '+repr(exc));report['status']='FAILED'
    if app is not None:return native.finalize_auxiliary(args,env,report,app)
    native.fixture.write_json(args.out/'verification.json',report)
    return 1


def main(source_adapter=None,job_root=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--clip',type=int,choices=[503]if source_adapter is None else source_adapter.TARGETS,required=True)
    p.add_argument('--mode',choices=['astra'],required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--planner-spool',type=Path,required=True);p.add_argument('--qualification',type=Path,required=True)
    p.add_argument('--max-decisions',type=int,choices=[4],required=True);args=p.parse_args();job=Path(job_root)if job_root is not None else Path(__file__).resolve().parents[1]
    source=SOURCE if source_adapter is None else source_adapter.source_for(args.clip)
    family=FAMILY if source_adapter is None else source_adapter.FAMILY
    scope=SCOPE if source_adapter is None else source_adapter.SCOPE
    validator='native_cupboard503_qualification.py'if source_adapter is None else'native_cupboard_close_source_equivalence.py'
    command=[sys.executable,str(job/'scripts'/validator),'--verify-job',str(job)]
    if source_adapter is not None:command+=['--clip',str(args.clip)]
    checked=subprocess.run(command,
        cwd=job,capture_output=True,text=True,check=True,timeout=180)
    qualification=json.loads(checked.stdout)['qualification']
    if args.qualification.resolve()!=job/'native_cupboard503_qualification.json':raise ValueError('Wrong503 qualification path')
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False);env=planner=app=None
    report=dict(clip_id=args.clip,source_clip_id=args.clip,source_sample=source,native_family=family,status='FAILED',scope=scope,
        parameters={k:str(v)if isinstance(v,Path)else v for k,v in vars(args).items()},reference_actions_supplied=False,
        source_motion_status='NOT_RECONSTRUCTED',source_persona_evaluation='N/A',persona_evaluation_scope='task_only_no_persona_checker',
        persona_checker=dict(outcome='N/A',reason=native.fixture.PERSONA['reason']),qualification_sha256=sha(args.qualification),
        target_joint_commands_after_reset=0,object_pose_updates_after_reset=0,external_object_forces=0,robot_object_constraints=0,
        model_budget=BUDGET,termination_contract=TERMINATION)
    if source_adapter is not None:
        report.update(mechanics_template_clip_id=503,source_adapter_sha256=source_adapter.implementation_hashes(job),
            source_equivalence_sha256=sha(job/'native_cupboard_close_source_equivalence.json'))
    try:
        from isaacsim import SimulationApp
        gpu=int(os.environ.get('ISAAC_GPU_INDEX','0'))
        app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=8,create_new_stage=False,
            extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false',
                '--/physics/updateToUsd=true','--/physics/updateVelocitiesToUsd=true','--/physics/enableUSDNoticeHandler=true']))
        import omni.usd
        from v2d_autonomous_policy import AutonomousPlanner,run_loop
        from component_source_context import attach_context,load_context
        spec=native.fixture.make_spec(503)
        if spec['source_sample']!=SOURCE or spec['config']!=qualification['original_config']:raise ValueError('503 source/checker changed')
        native.build_native_scene(args.out/'initial.usda',spec)
        public_spec=spec if source_adapter is None else source_adapter.bind_spec(spec,source,job)
        native.fixture.write_json(args.out/'scene.json',public_spec)
        omni.usd.get_context().open_stage(str(args.out/'initial.usda'))
        for _ in range(8):app.update()
        cls=ModelEnvironment if source_adapter is None else source_adapter.environment_class(ModelEnvironment,public_spec)
        env=cls.__new__(cls);env.__init__(args,spec,omni.usd.get_context().get_stage())
        task=dict(key=f'v2d_clip{args.clip}_articulated_components',clip_id=args.clip,source_clip_id=args.clip,source_sample=source,native_family=family,
            instruction=source['action'],persona=native.fixture.PERSONA,scope=scope,assumptions=public_spec['assumptions'],
            success_criteria=public_spec['config'],skill_contract=env.observe()['control'],model_budget=BUDGET,termination_contract=TERMINATION)
        if source_adapter is not None:task['mechanics_template_clip_id']=503
        planner=AutonomousPlanner(args.planner_spool,attach_context(task,load_context(job,args.clip)),action_schema(),max_decisions=4)
        report['loop']=run_loop(env,planner,max_actions=16,max_sim_seconds=BUDGET['action_deadline_step']/480-1.,terminal_check=lambda:terminal_evidence(env))
        env.hold(1.,'completion_window');report.update(status='EXECUTED',termination_reason=report['loop']['status'])
    except Exception as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());print(report['traceback'],flush=True)
    finally:finalize(args,env,planner,app,report)
    return 1 if report.get('error')or report['status']!='EXECUTED'else 0


if __name__=='__main__':raise SystemExit(main())
