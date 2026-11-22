"""Source-authoritative exact cucumber siblings model wrapper over unchanged qualified121 mechanics."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import traceback

import numpy as np
import components_food as food
import components_food_g1 as native
from native_cucumber_template_equivalence import TARGETS,source_for,validate_catalog,verify_job

ROOT=Path(__file__).resolve().parents[1]
TEMPLATE=121
BUDGET=dict(max_requests=15,max_actions=65,max_sim_seconds=300)
TERMINATION='measured_task_and_designed_persona_v1'
SKILL_CONTRACT=('Select remaining peel_strip targets from measured state. '
    'The mounted peeler follows the cucumber strip radius and full source length; '
    'only physical contact detaches skin. Observe yields for replanning; failed '
    'actions discard the rest of the batch. Follow the explicit persona order '
    'and precontact pause. Task AND designed-persona success over the original '
    'stable window, with the existing runaway gate, ends the episode as goal_reached; '
    'a model-issued done ends earlier but does not imply success.')


def build_options():
    return dict(mount_offset_vector_m=[0.,.3,0.],clear_workholding=True,retract_clearance_m=.04,
        peel_radial_offset_m=.0015,velocity_feedforward=True,solver_iterations=[128,8],native_episode_budget_s=300.)


def build_scene(stage,number,out):
    source=source_for(number);validate_catalog(source,ROOT)
    spec,center=native.build_scene(stage,TEMPLATE,Path(out),**build_options())
    if spec['number']!=TEMPLATE or spec['source_sample']['number']!=TEMPLATE:raise ValueError('Unexpected mechanics template')
    spec.update(number=number,source_clip_id=number,source_sample=source,mechanics_template_clip_id=TEMPLATE,
        asset_provenance=dict(inherited_clip_numbers=spec.get('clip_numbers'),
            meaning='Original authored asset catalog members, not the current execution source',source_scene=spec['source_scene']))
    food.write_json(Path(out)/'scene.json',spec)
    return spec,center


def public_observation(value,source):
    if source!=source_for(source['number']):raise ValueError('Unknown public cucumber source')
    value=copy.deepcopy(value)
    value.update(clip_id=source['number'],source_clip_id=source['number'],source_sample=source,mechanics_template_clip_id=TEMPLATE,
        episode_sim_budget_s=300,remaining_sim_seconds=max(0.,300-value['time_s']),source_persona_evaluation='N/A')
    return value


class SourceFoodEnvironment(native.FoodG1Environment):
    def __init__(self,args,app,stage,spec,center,telemetry=None):
        source=source_for(args.clip)
        if spec['source_sample']!=source or spec['number']!=args.clip or spec['mechanics_template_clip_id']!=TEMPLATE:
            raise ValueError('Native cucumber source/spec binding differs')
        # The private argument selects mechanical helper tables only. Every
        # public identity and checker specification is bound before reset.
        private=copy.copy(args);private.clip=TEMPLATE
        self.authoritative_source=source
        super().__init__(private,app,stage,spec,center,telemetry=telemetry)

    def observe(self):
        return public_observation(super().observe(),self.authoritative_source)


def task_contract(source,spec,persona):
    if spec['number']!=source['number'] or spec['source_sample']!=source:raise ValueError('Task/source mismatch')
    return dict(key=f"v2d_clip{source['number']}_food_components",clip_id=source['number'],source_clip_id=source['number'],
        mechanics_template_clip_id=TEMPLATE,source_sample=source,instruction=source['action'],scope=native.SCOPE,
        robot_embodiment=spec['robot_embodiment'],persona=persona,skill_contract=SKILL_CONTRACT,
        success_criteria=json.loads((ROOT/'success_check/configs/task_group_configs/actionsense/peel_cucumber.json').read_text()),
        termination_contract=TERMINATION,action_parameter_contract=food.MOUNTED_PARAMETER_CONTRACT,source_persona_status='N/A')


def terminal_report(env):
    """Original physics/task/persona gates, with target-bound checker artifacts."""
    from interaction_scoring import score
    source=env.spec['source_sample'];config=food.ROOT/'success_check/configs/task_configs/actionsense'/(source['sample_id']+'.json')
    result,bound,data=score(env.spec,json.loads(config.read_text()),env.initial if hasattr(env,'initial') else env.frames[0],env.frames)
    if result!=env.check():raise RuntimeError('Periodic and final source checker disagree')
    speed=max(float(np.linalg.norm(o['velocity'][:3])) for row in env.trace for o in row['objects'].values())
    distance=max(float(np.linalg.norm(np.asarray(o['position'])-env.center)) for row in env.trace for o in row['objects'].values())
    runaway=speed>20. or distance>5.
    return dict(physics_validation='FAIL_RUNAWAY_DYNAMICS' if runaway else 'PASS',
        physics_health=dict(max_food_linear_speed_m_s=speed,max_food_distance_from_initial_center_m=distance,runaway_dynamics=runaway),
        task_checker=result,persona_checker=env.persona_check(),final_material=env.trace[-1]['material'],joint_break_count=len(env.broken),
        max_tool_contact_N=env.peak_tool_contact_N,joint_names=env.joint_names,joint_units=['rad']*len(env.joint_names),
        source_sample=source,robot_embodiment=env.spec['robot_embodiment'],fixture=env.spec['fixture'],final_sim_seconds=env.time),bound,data


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip',type=int,choices=TARGETS,required=True);parser.add_argument('--mode',choices=['astra'],required=True)
    parser.add_argument('--persona',choices=['A','B'],default='A');parser.add_argument('--planner-spool',type=Path,required=True)
    parser.add_argument('--max-decisions',type=int,default=15);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--g1-tool-offset-m',type=float,nargs=3,required=True);parser.add_argument('--g1-clear-workholding',action='store_true')
    parser.add_argument('--g1-retract-clearance-m',type=float,required=True);parser.add_argument('--g1-peel-radial-offset-m',type=float,required=True)
    parser.add_argument('--g1-velocity-feedforward',action='store_true');parser.add_argument('--g1-solver-iterations',type=int,nargs=2,required=True)
    parser.add_argument('--g1-max-sim-seconds',type=float,required=True)
    args=parser.parse_args(argv)
    options=dict(mount_offset_vector_m=args.g1_tool_offset_m,clear_workholding=args.g1_clear_workholding,
        retract_clearance_m=args.g1_retract_clearance_m,peel_radial_offset_m=args.g1_peel_radial_offset_m,
        velocity_feedforward=args.g1_velocity_feedforward,solver_iterations=args.g1_solver_iterations,native_episode_budget_s=args.g1_max_sim_seconds)
    if options!=build_options() or not 1<=args.max_decisions<=15:parser.error('Exact qualified121 native settings and at most15 decisions required')
    return args


def record_bounded_decision_stop(report, exc, events):
    """Recognize only the frozen planner's explicit budget exception.

    This old producer predates normal budget-return handling. Keep the original
    exception as a termination diagnostic while allowing measured final scoring.
    Provider, physics and other runtime errors remain execution failures.
    """
    if type(exc) is not RuntimeError or str(exc) != 'Astra decision budget exhausted; no scripted fallback':
        return False
    if report.get('error') != repr(exc):
        return False
    report['bounded_termination_diagnostic'] = dict(error=report.pop('error'), traceback=report.pop('traceback', None))
    report.update(status='EXECUTED', termination_reason='decision_limit', loop=dict(status='decision_limit', events=events))
    return True


def main():
    args=parse_args();prepared,_=verify_job(ROOT,number=args.clip)
    if prepared['persona']!=args.persona:raise ValueError('Prepared authored persona differs')
    from component_source_context import load_context,attach_context
    context=load_context(ROOT,args.clip);source=source_for(args.clip)
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'driver_snapshot.py').write_bytes(Path(__file__).read_bytes())
    from isaacsim import SimulationApp
    gpu=int(os.getenv('ISAAC_GPU_INDEX','1'));physics_gpu=int(os.getenv('ISAAC_PHYSICS_GPU_INDEX',str(gpu)))
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=physics_gpu,limit_cpu_threads=8,create_new_stage=False,
        extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']+food.runtime_extra_args()))
    env=planner=telemetry=None
    report=dict(parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},scope=native.SCOPE,status='FAIL',
        clip_id=args.clip,source_clip_id=args.clip,source_sample=source,mechanics_template_clip_id=TEMPLATE,
        source_persona_evaluation='N/A',reference_actions_supplied=False,object_pose_updates_after_reset=0,manual_joint_breaks=0,
        food_external_forces=0,source_code_sha256=hashlib.sha256(food.SOURCE_BYTES).hexdigest(),
        source_wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        runtime=dict(active_gpu=gpu,physics_gpu=physics_gpu,extra_args=food.runtime_extra_args()))
    try:
        import omni.usd
        from pxr import Usd
        stage=Usd.Stage.CreateNew(str(args.out/'initial.usda'));spec,center=build_scene(stage,args.clip,args.out)
        context_usd=omni.usd.get_context();context_usd.open_stage(str(args.out/'initial.usda'));stage=context_usd.get_stage()
        for _ in range(8):app.update()
        from food_fullrate_trace import FullRateTrace
        telemetry=FullRateTrace(args.out/'fullrate_observation.jsonl.gz',args.clip,native_g1=True)
        env=SourceFoodEnvironment(args,app,stage,spec,center,telemetry=telemetry)
        report['initial_broken_joints']=env.initial_broken
        if env.initial_broken:raise RuntimeError('Food broke during initial settling; invalid episode')
        from v2d_autonomous_policy import AutonomousPlanner,run_loop
        task=attach_context(task_contract(source,spec,env.observe()['persona']),context)
        response=food.food_response_schema(TEMPLATE,['observe','hold','done','peel_strip'],env.remaining())
        planner=AutonomousPlanner(args.planner_spool,task,response,max_decisions=args.max_decisions);env.planner=planner
        report['loop']=run_loop(env,planner,max_actions=65,max_sim_seconds=300,terminal_check=env.terminal_evidence)
        report.update(status='EXECUTED',termination_reason=report['loop']['status'])
    except Exception as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());print(report['traceback'],flush=True)
        if env is not None:
            record_bounded_decision_stop(report,exc,env.events)
    finally:
        if planner is not None:
            report['astra_decisions']=planner.decisions;planner.close('failed' if report.get('error') else 'completed')
        if env is not None:
            for name,data in [('trace.json',env.trace),('measurements.json',env.frames),('joint_break_events.json',env.break_events),('execution_events.json',env.events)]:
                food.write_json(args.out/name,data)
            if env.trace:
                try:
                    final,bound,data=terminal_report(env);report.update(final)
                    food.write_json(args.out/'checker_config.json',bound);food.write_json(args.out/'checker_input.json',data)
                except Exception as exc:report['terminal_scoring_error']=repr(exc)
            report.update(physics_steps=env.counter,first_tool_contact_time_s=env.first_contact_time,
                native_g1_control=dict(paths=env.g1_paths,measured_joints=len(env.joint_names),tool_pose_commands_after_reset=0,
                    robot_obstacle_peak_N=env.unintended_contact_peak_N,robot_obstacle_peak_pair=env.unintended_contact_peak_pair,
                    raw_physx_contact_pairs=list(env.raw_contact_pairs.values()),raw_physx_contact_report_error=env.contact_report_error,
                    body_readbacks='Actual native robot rigid-body poses, stored in trace.json',
                    mount_scope='Fixed native left palm attachment; no grasp acquisition claim'))
        if telemetry is not None:
            report['fullrate_observation']=telemetry.close(env is not None and report['status']=='EXECUTED' and not report.get('error') and not report.get('terminal_scoring_error'))
        report['additional_runtime_sources']={}
        for name in ('components_food_g1.py','components_g1_mounted_tool.py','components_cucumber_template_g1.py'):
            target=args.out/('runtime_'+name);target.write_bytes((ROOT/'scripts'/name).read_bytes())
            report['additional_runtime_sources'][name]=hashlib.sha256(target.read_bytes()).hexdigest()
        food.write_json(args.out/'verification.json',report);print('FOOD_RESULT',json.dumps(report),flush=True)
        app.close(exit_code=1 if report.get('error') or report.get('terminal_scoring_error') or report['status']!='EXECUTED' else 0)
    return 1 if report.get('error') or report.get('terminal_scoring_error') else 0


if __name__=='__main__':raise SystemExit(main())
