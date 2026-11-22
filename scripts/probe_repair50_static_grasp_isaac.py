"""Static physical reset/holding fixture, never an original-motion task PASS."""
from pathlib import Path
import argparse, hashlib, json, os, traceback
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--input-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--number',type=int,default=607);p.add_argument('--physical-finger-feedback',action='store_true')
p.add_argument('--authored-finger-friction',type=float,help='Explicit uncalibrated contact-material experiment; no geometry/body/source changes')
p.add_argument('--duration-s',type=float,default=1.)
a=p.parse_args();assert a.authored_finger_friction is None or .1<=a.authored_finger_friction<=1.
assert 1<=a.duration_s<=10
a.output.mkdir(parents=True,exist_ok=False)
folder=a.output/str(a.number);folder.mkdir();script=Path(__file__).read_bytes();(a.output/'fixture_snapshot.py').write_bytes(script)
input_result=next(x for x in json.loads((a.input_run/'report.json').read_text())['samples'] if x['number']==a.number)
scene=a.input_run/str(a.number)/'private_initial_scene.usdc'
row=dict(number=a.number,status='RUNNING_STATIC_FIXTURE',diagnostic_robot_mode='held_initial_grasp_stability_fixture',
    source_motion_replayed=False,source_arrays_or_timestamps_modified=False,task_success='NOT_VALIDATED',
    objects_runtime_pose_commands=0,objects_runtime_velocity_commands=0,external_object_forces=0,hand_object_constraints=0,
    input_scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),fixture_code_sha256=hashlib.sha256(script).hexdigest())
from isaacsim import SimulationApp
gpu=int(os.environ.get('ISAAC_GPU_INDEX','4'));app=SimulationApp(dict(headless=True,active_gpu=gpu,physics_gpu=gpu,multi_gpu=False,limit_cpu_threads=6,create_new_stage=False))
try:
 import omni.usd,omni.physx,omni.timeline,omni.physics.tensors,carb
 from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,PhysxSchema,Gf
 from isaacsim.core.api import World
 from isaacsim.core.prims import RigidPrim
 from isaacsim.core.simulation_manager import SimulationManager
 ctx=omni.usd.get_context();ctx.open_stage(str(scene))
 for _ in range(4):app.update()
 stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer());ball=stage.GetPrimAtPath('/World/Objects/basketball')
 api=UsdPhysics.RigidBodyAPI(ball);api.CreateVelocityAttr(Gf.Vec3f(0));api.CreateAngularVelocityAttr(Gf.Vec3f(0))
 PhysxSchema.PhysxRigidBodyAPI.Apply(ball).CreateSleepThresholdAttr(0.)
 row['initialization_assumptions']='Zero initial ball twist and disabled sleeping for continuous force observation; before physics start only; body held at source frame zero'
 paths=input_result['dynamic_finger_actuation']['body_paths']
 if a.authored_finger_friction is not None:
  material=UsdShade.Material.Define(stage,'/World/AuthoredFingerContact');surface=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
  surface.CreateStaticFrictionAttr(a.authored_finger_friction);surface.CreateDynamicFrictionAttr(a.authored_finger_friction*.9);surface.CreateRestitutionAttr(0.)
  phys=PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim());phys.CreateFrictionCombineModeAttr('max');phys.CreateRestitutionCombineModeAttr('min')
  coated=[]
  for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot/right_hand')):
   if prim.HasAPI(UsdPhysics.CollisionAPI):UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,materialPurpose='physics');coated.append(str(prim.GetPath()))
  row['authored_contact_material']=dict(static_friction=a.authored_finger_friction,dynamic_friction=a.authored_finger_friction*.9,restitution=0.,friction_combine_mode='max',colliders=coated,
   provenance='Uncalibrated finger contact-surface assumption; not captured or measured hardware friction',geometry_unchanged=True,source_arrays_unchanged=True)
 feedback=None;feedback_drives={};feedback_targets=[]
 if a.physical_finger_feedback:
  from inferred_ball_grip_feedback import SphereGripFeedback
  initial={}
  for prim in stage.Traverse():
   if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName().startswith('right_hand_'):
    drive=UsdPhysics.DriveAPI(prim,'angular')
    if drive and drive.GetTargetPositionAttr().HasAuthoredValueOpinion():
     initial[prim.GetName()]=float(np.deg2rad(drive.GetTargetPositionAttr().Get()));feedback_drives[prim.GetName()]=drive.GetTargetPositionAttr()
  feedback=SphereGripFeedback(stage,initial)
  helper=Path(__file__).with_name('inferred_ball_grip_feedback.py');helper_bytes=helper.read_bytes();(a.output/'finger_feedback_snapshot.py').write_bytes(helper_bytes)
  row['independent_finger_feedback']=dict(observed_joint_angles=False,source_body_changed=False,object_commands=False,
   helper_sha256=hashlib.sha256(helper_bytes).hexdigest(),update_hz=60.,rate_limit_rad_s=3.,max_delta_rad=.25,
   existing_drive_torque_caps_retained=True,task_trajectory_or_rewards_used=False)
 for path in paths:PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(path)).CreateSleepThresholdAttr(0.)
 stage.Flatten().Export(str(folder/'private_initial_scene.usdc'))
 hands=[str(v.GetPath()) for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if v.HasAPI(UsdPhysics.RigidBodyAPI) and '/right_hand/' in str(v.GetPath())]
 World.clear_instance();world=World(physics_dt=1/240,rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu')
 body=world.scene.add(RigidPrim('/World/Objects/basketball',name='grasp_ball',reset_xform_properties=False,track_contact_forces=True,contact_filter_prim_paths_expr=[hands+['/World/Floor']],max_contact_count=32768))
 fingers=world.scene.add(RigidPrim(paths,name='physical_fingers',reset_xform_properties=False))
 SimulationManager.enable_warm_start_callback(False);SimulationManager.enable_post_warm_start_callback(False);carb.settings.get_settings().set_bool('/app/player/playSimulations',False)
 tl=omni.timeline.get_timeline_interface();tl.set_auto_update(False);tl.play();app.update();tl.pause();app.update()
 interface=omni.physx.get_physx_interface();interface.force_load_physics_from_usd();interface.start_simulation()
 view=omni.physics.tensors.create_simulation_view('numpy',stage_id=ctx.get_stage_id());view.set_subspace_roots('/');SimulationManager._physics_sim_view=view;SimulationManager._simulation_view_created=True;SimulationManager._warmup_needed=False
 body.initialize(view);body._contact_view.initialize(view);fingers.initialize(view)
 initial=body.get_world_poses()[0][0].copy();sim=omni.physx.get_physx_simulation_interface();trace={k:[] for k in ['time','position','quaternion_wxyz','linear_velocity','angular_velocity','hand_force','floor_force','dynamic_finger_positions_m','dynamic_finger_quaternions_wxyz']}
 palm_world=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Robot/right_hand/right_hand_palm_link'))).T
 sphere=next(p for p in Usd.PrimRange(ball) if p.IsA(UsdGeom.Sphere));radius=float(UsdGeom.Sphere(sphere).GetRadiusAttr().Get())
 row['measurement_duration_s']=a.duration_s
 for k in range(round(a.duration_s*240)):
  if feedback:
   target=feedback.advance(palm_world,body.get_world_poses()[0][0],radius,1/240)
   for name,value in target.items():feedback_drives[name].Set(float(np.rad2deg(value)))
   feedback_targets.append([target[n] for n in feedback.names])
  sim.simulate(1/240,k/240);sim.fetch_results();position,quaternion=body.get_world_poses();velocity=body.get_velocities()[0];force=np.linalg.norm(body.get_contact_force_matrix(dt=1/240)[0],axis=-1);fp,fq=fingers.get_world_poses()
  values=dict(time=(k+1)/240,position=position,quaternion_wxyz=quaternion,linear_velocity=velocity[:3][None],angular_velocity=velocity[3:][None],hand_force=[[0.,float(force[:-1].sum())]],floor_force=[float(force[-1])],dynamic_finger_positions_m=fp.copy(),dynamic_finger_quaternions_wxyz=fq.copy())
  for key,value in values.items():trace[key].append(value)
 x={key:np.asarray(value) for key,value in trace.items()};x['dynamic_finger_body_paths']=np.array(fingers.prim_paths);x['names']=np.array(['basketball'])
 if feedback:
  x['inferred_feedback_joint_names']=np.array(feedback.names);x['inferred_feedback_targets_rad']=np.array(feedback_targets)
  row['independent_finger_feedback'].update(actual_update_count=feedback.update_count,first_predicted_contact_gaps_m=feedback.first_contact_gaps_m)
 np.savez_compressed(folder/'private_object_trace.npz',**x)
 tail=x['time']>=.5;drift=np.linalg.norm(x['position'][:,0]-initial,axis=-1)
 checks=dict(no_floor_contact=bool(x['floor_force'].max()<.05),near_initial_grasp=bool(drift.max()<.02),
    continuous_tail_hand_contact=bool((x['hand_force'][tail,0,1]>=.05).all()),low_final_speed=bool(np.linalg.norm(x['linear_velocity'][-1,0])<.05))
 row.update(status='MEASURED_STATIC_GRASP_FIXTURE',static_grasp_stability_pass=all(checks.values()),checks=checks,maximum_ball_drift_m=float(drift.max()),
    last_contact_time_s=float(x['time'][np.flatnonzero(x['hand_force'][:,0,1]>.05)[-1]]) if (x['hand_force'][:,0,1]>.05).any() else None,
    final_ball_position_m=x['position'][-1,0].tolist(),scope='STATIC_COMPONENT_ONLY_NOT_MOTION_POLICY_OR_PERSONA_SUCCESS')
except Exception:row.update(status='FAIL_STATIC_FIXTURE',error=traceback.format_exc())
finally:
 (a.output/'report.json').write_text(json.dumps(dict(scope='PHYSICAL_STATIC_FIXTURE_NOT_TASK_CONTROL',samples=[row]),indent=2));print(json.dumps(row),flush=True);app.close()
