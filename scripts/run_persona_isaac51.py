"""Run the four Persona drafts on an existing Isaac Sim 5.1 installation.

This uses SimulationContext, the installed 5.1 API. It does not import or
control any physical robot. Reference layouts are debug fixtures only.
"""
import argparse
import importlib
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
TASKS = {'breakfast':'breakfast_preparation','beverage':'beverage_selection',
         'photography':'product_photography','xylophone':'xylophone_performance'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--persona',choices=('A','B','C'),default='A')
    parser.add_argument('--layout',choices=('initial','A','B','C'),default='initial')
    parser.add_argument('--steps',type=int,default=240)
    parser.add_argument('--policy',help='Existing module:factory; observation includes rendered camera RGB')
    parser.add_argument('--report',required=True)
    parser.add_argument('--capture',required=True)
    args=parser.parse_args()
    if args.steps<1:parser.error('--steps must be positive')
    folder=ROOT / "tasks" / TASKS[args.task]
    personas=json.loads((folder/"config/personas.json").read_text())
    if args.persona not in personas or args.layout not in ("initial",*personas):
        parser.error("Persona/layout is not defined for the selected task")
    sys.path.insert(0,str(folder));sys.path.insert(1,str(ROOT))
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'width':640,'height':480,'renderer':'RayTracedLighting'})
    sim=None
    completed_steps=0
    evidence={}
    phase='imports'
    try:
        import numpy as np
        import omni.usd
        import omni.replicator.core as rep
        from PIL import Image
        from pxr import Usd,UsdPhysics
        from isaacsim.core.api import SimulationContext
        from task_logic import CONFIG
        from isaac_task import PersonalizedTask
        filename=CONFIG['scene_name']+'_g1.usda' if args.layout=='initial' else 'goal_'+args.layout+'.usda'
        phase='stage_open'
        context=omni.usd.get_context()
        if not context.open_stage(str(folder/'scenes'/filename)): raise RuntimeError('Stage failed to open')
        for _ in range(20):app.update()
        stage=context.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        joints=[p for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.IsA(UsdPhysics.RevoluteJoint)]
        if len(joints)!=43:raise RuntimeError('Expected 43 robot joints')
        phase='camera_setup'
        camera='/World/Objects/camera/OpticalCamera' if args.task=='photography' else '/World/Cameras/Overview'
        render_product=rep.create.render_product(camera,(640,480))
        rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach(render_product)
        sim=SimulationContext(physics_dt=CONFIG['physics_dt'],rendering_dt=CONFIG['physics_dt'],stage_units_in_meters=1.,physics_prim_path='/World/PhysicsScene',backend='numpy',device='cpu')
        phase='physics_initialize'
        sim.initialize_physics();sim.play()
        for _ in range(5):sim.step(render=True)
        phase='task_adapter'
        task=PersonalizedTask(args.persona);task.reset(reset_objects=args.layout=='initial')
        def observation():
            obs=task.observations()
            obs['camera']={'rgb':rgb.get_data(),'prim_path':camera,'source':'Isaac Sim RTX render'}
            return obs
        initial=observation()
        policy=None
        if args.policy:
            module,factory=args.policy.split(':',1)
            policy=getattr(importlib.import_module(module),factory)(task)
        phase='physics_steps'
        done=False
        for _ in range(args.steps):
            if policy and not done:
                action=policy.step(observation(),CONFIG['physics_dt']) or {}
                task.apply_joint_targets(action.get('joint_targets_rad',{}));done=bool(action.get('done',False))
                if hasattr(task, 'phase'): task.phase=action.get('phase', 'policy')
            if hasattr(task, 'before_step'): task.before_step(CONFIG['physics_dt'])
            sim.step(render=True)
            if hasattr(task, 'after_step'): task.after_step(CONFIG['physics_dt'])
            completed_steps+=1
        phase='score'
        final=observation();result=task.score()
        evidence={'score':result,'robot_joint_count':len(joints),
                  'initial_objects':initial['objects'],'final_objects':final['objects'],
                  'initial_robot':initial['robot'],'final_robot':final['robot'],
                  'policy':args.policy,'policy_done':done}
        if policy is not None and hasattr(policy,'joint'):
            index=final['robot']['joint_names'].index(policy.joint)
            actual=final['robot']['joint_positions_rad'][index]
            evidence['action_check']={'joint':policy.joint,'initial_rad':float(policy.initial),'target_rad':float(policy.target),'actual_rad':float(actual),'moved':abs(float(actual)-float(policy.initial))>.025,
                                      'target_error_rad':abs(float(actual)-float(policy.target)),
                                      'target_reached':abs(float(actual)-float(policy.target))<.02}
        phase='camera_capture'
        frame=np.asarray(rgb.get_data())
        if frame.ndim!=3 or frame.shape[:2]!=(480,640):raise RuntimeError('Camera did not produce a 640x480 image')
        capture=Path(args.capture);capture.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(frame[:,:,:3]).save(capture)
        phase='score'
        final=observation();result=task.score()
        result.update({'runtime_status':'COMPLETED','simulator':'Isaac Sim 5.1.0','task':args.task,'persona':args.persona,'initial_layout':args.layout,'steps':args.steps,
                       'physics_duration_s':args.steps*CONFIG['physics_dt'],'policy':args.policy,'policy_done':done,
                       'robot_joint_count':len(joints),'camera_shape':list(frame.shape),'camera_pixel_std':float(frame[:,:,:3].std()),
                       'capture':capture.name,'initial_objects':initial['objects'],'final_objects':final['objects'],
                       'initial_robot':initial['robot'],'final_robot':final['robot'],
                       'task_execution_verified':False,'note':'Scene, camera and physics check. A reference fixture or joint smoke motion is not a task-solving policy.'})
        if policy is not None and hasattr(policy,'joint'):
            index=final['robot']['joint_names'].index(policy.joint)
            actual=final['robot']['joint_positions_rad'][index]
            result['action_check']={'joint':policy.joint,'initial_rad':float(policy.initial),'target_rad':float(policy.target),'actual_rad':float(actual),'moved':abs(float(actual)-float(policy.initial))>.025,
                                      'target_error_rad':abs(float(actual)-float(policy.target)),
                                      'target_reached':abs(float(actual)-float(policy.target))<.02}
        out=Path(args.report);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n')
        print('PERSONA_REPORT',str(out),json.dumps({k:result[k] for k in ('success','camera_shape','robot_joint_count','task_execution_verified')}),flush=True)
        rgb.detach();render_product.destroy()
    except Exception as exc:
        failure={'runtime_status':'FAILED','phase':phase,'task':args.task,'persona':args.persona,
                 'requested_steps':args.steps,'completed_steps':completed_steps,'task_execution_verified':False,
                 'runtime_evidence':evidence,'error_type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()}
        out=Path(args.report);out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(failure,indent=2)+'\n')
        print('PERSONA_FAILURE',json.dumps(failure),file=sys.stderr,flush=True)
        raise
    finally:
        if sim is not None:sim.stop()
        app.close()
if __name__=='__main__':main()
