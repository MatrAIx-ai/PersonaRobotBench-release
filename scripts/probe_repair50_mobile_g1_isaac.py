"""Native articulation initialization/mobility fixture, not a task/policy test."""
from pathlib import Path
import argparse,json,os,traceback
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--models',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
gpu=int(os.environ.get('ISAAC_GPU_INDEX','3'));app=SimulationApp(dict(headless=True,active_gpu=gpu,physics_gpu=gpu,multi_gpu=False,limit_cpu_threads=6,create_new_stage=False))
rows=[]
try:
 import omni.usd,omni.physx,omni.timeline,omni.physics.tensors,carb
 from pxr import UsdPhysics
 from isaacsim.core.api import World
 from isaacsim.core.simulation_manager import SimulationManager
 ctx=omni.usd.get_context()
 for number in (605,606,607):
  item=dict(id=number,status='RUNNING',scope='Joint initialization and floating-base mobility only; not grasp, source replay, policy, or persona acceptance')
  rows.append(item)
  try:
   model=json.loads((a.models/str(number)/'model_report.json').read_text());ctx.open_stage(model['initial_scene'])
   for _ in range(4):app.update()
   stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
   colliders=[prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)]
   item['delivery_collision_disabled_count']=sum(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False for prim in colliders)
   assert item['delivery_collision_disabled_count']==0
   # Isolate base mobility from ground friction and robot self-contact. These
   # session-only overrides are never saved to the delivered scene overlay.
   for prim in colliders:UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
   World.clear_instance();world=World(physics_dt=.001,rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu')
   UsdPhysics.Scene(stage.GetPrimAtPath('/World/Physics')).CreateGravityMagnitudeAttr(0.)
   SimulationManager.enable_warm_start_callback(False);SimulationManager.enable_post_warm_start_callback(False);carb.settings.get_settings().set_bool('/app/player/playSimulations',False)
   timeline=omni.timeline.get_timeline_interface();timeline.set_auto_update(False);timeline.play();app.update();timeline.pause();app.update()
   interface=omni.physx.get_physx_interface();interface.force_load_physics_from_usd();interface.start_simulation()
   view=omni.physics.tensors.create_simulation_view('numpy',stage_id=ctx.get_stage_id());view.set_subspace_roots('/')
   robot=view.create_articulation_view('/World/Robot/pelvis');assert robot.count==1
   names=list(robot.shared_metatype.dof_names);expected=np.array([model['declared_initial_joint_positions_rad'][name] for name in names])
   initial=np.asarray(robot.get_dof_positions())[0].copy();initial_root=np.asarray(robot.get_root_transforms())[0].copy()
   fixed=bool(robot.shared_metatype.fixed_base);assert not fixed
   robot.set_root_velocities(np.array([[.1,0,0,0,0,0]],dtype=np.float32),np.array([0],dtype=np.uint32))
   simulation=omni.physx.get_physx_simulation_interface()
   for k in range(10):simulation.simulate(.001,k*.001);simulation.fetch_results()
   final=np.asarray(robot.get_dof_positions())[0];final_root=np.asarray(robot.get_root_transforms())[0]
   error=float(abs(initial-expected).max());after=float(abs(final-expected).max());travel=float(final_root[0]-initial_root[0])
   item.update(status='PASS_NATIVE_MOBILE_MODEL_FIXTURE' if error<1e-4 and after<1e-3 and travel>.0005 else 'FAIL_NATIVE_MOBILE_MODEL_FIXTURE',
       articulation_count=int(robot.count),joint_count=len(names),fixed_base=fixed,
       initial_joint_position_error_rad=error,post_step_joint_position_error_rad=after,test_root_translation_x_m=travel,
       fixture_overrides='Zero gravity and disabled contacts only in unsaved validation session; single initial 0.1 m/s root velocity',
       source_motion_played=False,source_arrays_or_timestamps_modified=False,policy_tested=False)
   print(number,item['status'],error,after,travel,flush=True)
  except Exception:item.update(status='ERROR_NATIVE_MODEL_FIXTURE',error=traceback.format_exc());print(item['error'],flush=True)
  finally:
   try:omni.timeline.get_timeline_interface().stop();World.clear_instance();ctx.close_stage()
   except Exception:pass
   (a.output/'report.json').write_text(json.dumps(dict(scope='MOBILITY_AND_INIT_FIXTURE_ONLY',samples=rows,complete_task_acceptance=False),indent=2))
finally:app.close()
