"""B01 task-specific physical adapters; source-motion/persona acceptance is separate."""
import argparse
import json
import os
from pathlib import Path
import traceback
import numpy as np
from b01_task_catalog import CONTACT_IDS, component_key, registered_source, task_group, task_config
from b01_physics import Scene, PERSONA, write

ROOT = Path(__file__).resolve().parents[1]


def make_spec(number):
    sample = registered_source(number, ROOT)
    frozen = ROOT/'source_sample.json'
    if frozen.exists() and json.loads(frozen.read_text()) != sample:raise ValueError('Frozen source identity mismatch')
    path = ROOT/'task_config.json'
    config,origin=task_config(number,ROOT)
    if path.exists():
        frozen_config=json.loads(path.read_text())
        if frozen_config!=config:raise ValueError('Frozen criteria differ from registered criteria')
        config=frozen_config
    if config['sample'] != {k:sample[k] for k in ['dataset','sample_id']} or config['task_group_id'] != task_group(number):
        raise ValueError('Task config identity mismatch')
    return dict(number=number,source_sample=sample,task_group=task_group(number),config=config,
                checker='stable_grasp',goals={},scope='AUTHORED_PHYSICAL_CONTACT_TASK',persona=PERSONA,
                source_motion_used=False,source_scene_reconstruction=False,object_pose_commands_after_reset=0,criteria_origin=origin)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip',type=int,choices=CONTACT_IDS,required=True)
    p.add_argument('--mode',choices=['astra','reference','no-action','wrong-action'],required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--planner-spool',type=Path)
    p.add_argument('--max-decisions',type=int,default=15)
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    spec=make_spec(a.clip)
    from isaacsim import SimulationApp
    gpu=int(os.environ.get('ISAAC_GPU_INDEX','0'))
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=8,create_new_stage=False,
                          extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']))
    env=planner=None
    report=dict(clip_id=a.clip,parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        source_sample=spec['source_sample'],scope=spec['scope'],status='FAILED',
        persona_evaluation_scope='task_only_no_persona_checker',source_persona_evaluation='N/A',
        persona_checker={'outcome':'N/A','reason':PERSONA['reason']},source_motion_status='NOT_RECONSTRUCTED',
        sample_acceptance='IN_PROGRESS',object_pose_updates_after_reset=0,external_object_forces=0,robot_object_constraints=0)
    try:
        import omni.usd
        import importlib
        module=importlib.import_module({'take_plate':'b01_plate','clean_plate':'b01_clean','slice_bread':'b01_bread',
            'pour_water':'b01_pour','turn_on_tap':'b01_tap','turn_off_tap':'b01_tap','dry_hand':'b01_dry',
            'spread_jelly':'b01_spread'}[spec['task_group']])
        scene=Scene(a.out/'initial.usda');module.build(scene,spec);scene.save()
        report['scope']=spec['scope']
        omni.usd.get_context().open_stage(str(a.out/'initial.usda'))
        for _ in range(8):app.update()
        env=module.TaskEnvironment(a,spec,scene)
        report['criteria_origin']=spec['criteria_origin']
        spec['tracked_paths']=list(env.bodies.prim_paths);spec['joint_names']=env.names
        write(a.out/'scene.json',spec)
        if a.mode=='astra':
            from v2d_autonomous_policy import AutonomousPlanner,schema,run_loop
            if a.planner_spool is None:raise ValueError('--planner-spool is required')
            task=dict(key=component_key(a.clip),clip_id=a.clip,source_sample=spec['source_sample'],instruction=spec['source_sample']['action'],
                persona=PERSONA,scope=spec['scope'],assumptions=spec['assumptions'],success_criteria=spec['config'],skills=env.skills)
            from component_source_context import load_context, attach_context
            task = attach_context(task, load_context(Path(__file__).resolve().parents[1], a.clip))
            planner=AutonomousPlanner(a.planner_spool,task,schema(list(env.skills),['target'],['work']),max_decisions=a.max_decisions)
            report['loop']=run_loop(env,planner,max_actions=40,max_sim_seconds=160.)
        elif a.mode=='reference':
            for skill in env.reference():
                action=dict(skill=skill,object='target',target='work',speed_scale=1.,grip_scale=1.,duration_s=1.)
                start=env.time;result=env.execute(action)
                env.events.append(dict(start_s=start,end_s=env.time,action=action,result=result))
                print('CONTACT_ACTION',json.dumps(result),flush=True)
        elif a.mode=='wrong-action':env.wrong_action()
        else:env.move(env.command,spec.get('control_horizon_s',8.),'no_action')
        env.move(env.command,1.,'completion_window');report['status']='EXECUTED'
    except Exception as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());print(report['traceback'],flush=True)
    finally:
        if planner:
            report['astra_decisions']=planner.decisions;planner.close('failed' if report.get('error') else 'completed')
        if env and env.trace:
            result,bound,data=env.check();report.update(task_checker=result,final_sim_seconds=env.time,
                contact_impulse_Ns=getattr(env,'contact_impulse',None),physics_validation='FINITE_MEASURED_STATE',
                final_measurements=env.frames[-1]['measurements'])
            if hasattr(env,'observer'):report['material_break_events']=env.observer.events
            if hasattr(env,'particle_trace'):
                np.savez_compressed(a.out/'trace_particles.npz',positions=np.asarray(env.particle_trace,np.float32),
                    times=np.asarray(env.particle_times),particle_ids=np.arange(spec['particle_count']))
                report.update(particle_count=spec['particle_count'],particle_mass_kg=spec['particle_mass_kg'],
                              particle_pose_updates_after_reset=0,particle_creation_or_deletion_after_reset=0)
            for name,value in [('trace.json',env.trace),('measurements.json',env.frames),('checker_config.json',bound),
                               ('checker_input.json',data),('execution_events.json',env.events)]:write(a.out/name,value)
        write(a.out/'verification.json',report)
        print('CONTACT_RESULT',json.dumps({k:v for k,v in report.items() if k not in ('loop','astra_decisions')}),flush=True)
        app.close()
    return 1 if report.get('error') else 0


if __name__=='__main__':raise SystemExit(main())
