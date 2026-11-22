"""Measure the installed angular-drive response, independent of task scores."""
from pathlib import Path
import argparse,json,os,numpy as np
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--articulated',action='store_true')
p.add_argument('--initial-state-deg',type=float);p.add_argument('--free',action='store_true');p.add_argument('--floating-root',action='store_true')
a=p.parse_args();assert not a.output.exists();assert not (a.free or a.floating_root or a.initial_state_deg is not None) or a.articulated;a.output.mkdir(parents=True)
from isaacsim import SimulationApp
gpu=int(os.environ.get('ISAAC_GPU_INDEX','3'));app=SimulationApp(dict(headless=True,active_gpu=gpu,physics_gpu=gpu,multi_gpu=False,limit_cpu_threads=4,create_new_stage=False))
try:
 import omni.usd,omni.physx,omni.timeline,omni.physics.tensors,carb
 from pxr import UsdGeom,UsdPhysics,Gf,PhysxSchema
 from isaacsim.core.api import World
 from isaacsim.core.prims import RigidPrim
 from isaacsim.core.simulation_manager import SimulationManager
 ctx=omni.usd.get_context();ctx.new_stage();stage=ctx.get_stage();UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
 for name,kinematic in [('Base',not a.articulated),('Body',False)]:
  prim=UsdGeom.Xform.Define(stage,'/World/'+name).GetPrim();UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(kinematic)
  mass=UsdPhysics.MassAPI.Apply(prim);mass.CreateMassAttr(1.);mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.));mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
 joint=UsdPhysics.RevoluteJoint.Define(stage,'/World/Joint');joint.CreateBody0Rel().SetTargets(['/World/Base']);joint.CreateBody1Rel().SetTargets(['/World/Body']);joint.CreateAxisAttr('Z')
 joint.CreateLocalPos0Attr(Gf.Vec3f(0));joint.CreateLocalPos1Attr(Gf.Vec3f(0))
 joint.CreateLocalRot0Attr(Gf.Quatf(1.));joint.CreateLocalRot1Attr(Gf.Quatf(1.))
 drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular');drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(1.);drive.CreateDampingAttr(0.);drive.CreateMaxForceAttr(1000.);drive.CreateTargetPositionAttr(1.)
 state=None;state_readbacks={}
 if a.initial_state_deg is not None:
  state=PhysxSchema.JointStateAPI.Apply(joint.GetPrim(),UsdPhysics.Tokens.angular)
  state.CreatePositionAttr(a.initial_state_deg);state.CreateVelocityAttr(0.)
  UsdGeom.Xformable(stage.GetPrimAtPath('/World/Body')).AddRotateZOp().Set(a.initial_state_deg)
  state_readbacks['authored_degrees']=state.GetPositionAttr().Get()
 if a.free:drive.GetStiffnessAttr().Set(0.);drive.GetMaxForceAttr().Set(0.)
 if a.floating_root:UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath('/World/Base'))
 elif a.articulated:
  fixed=UsdPhysics.FixedJoint.Define(stage,'/World/FixedBase');fixed.CreateBody1Rel().SetTargets(['/World/Base'])
  UsdPhysics.ArticulationRootAPI.Apply(fixed.GetPrim())
 world=World(physics_dt=.001,rendering_dt=.001,physics_prim_path='/World/Physics',device='cpu')
 scene=UsdPhysics.Scene(stage.GetPrimAtPath('/World/Physics'));scene.CreateGravityMagnitudeAttr(0.)
 body=world.scene.add(RigidPrim('/World/Body',reset_xform_properties=False,name='probe_body'))
 SimulationManager.enable_warm_start_callback(False);SimulationManager.enable_post_warm_start_callback(False);carb.settings.get_settings().set_bool('/app/player/playSimulations',False)
 tl=omni.timeline.get_timeline_interface();tl.set_auto_update(False);tl.play();app.update();tl.pause();app.update()
 if state:state_readbacks['after_timeline_setup_degrees']=state.GetPositionAttr().Get()
 interface=omni.physx.get_physx_interface();interface.force_load_physics_from_usd();interface.start_simulation()
 view=omni.physics.tensors.create_simulation_view('numpy',stage_id=ctx.get_stage_id());view.set_subspace_roots('/');SimulationManager._physics_sim_view=view;SimulationManager._simulation_view_created=True;SimulationManager._warmup_needed=False;body.initialize(view)
 if not a.articulated:body.set_world_poses(np.zeros((1,3)),np.array([[1.,0,0,0]]));body.set_velocities(np.zeros((1,6)))
 initial_pose=body.get_world_poses()[1][0].copy()
 if state:state_readbacks['after_force_load_degrees']=state.GetPositionAttr().Get()
 sim=omni.physx.get_physx_simulation_interface();sim.simulate(.001,0);sim.fetch_results();omega=float(body.get_velocities()[0,5]);effective=omega/.001
 final_pose=body.get_world_poses()[1][0].copy()
 report={'scope':'ONE_AXIS_UNIT_FIXTURE_NOT_TASK_SUCCESS','raw_USD_stiffness':float(drive.GetStiffnessAttr().Get()),'target_position_degrees':float(drive.GetTargetPositionAttr().Get()),'inertia_kg_m2':1.,'step_s':.001,'measured_omega_rad_s':omega,'effective_initial_torque_Nm':effective,
         'expected_torque_if_gain_per_radian_Nm':float(np.deg2rad(1.)),'expected_torque_if_gain_per_degree_Nm':1.,
         'interpretation':'PER_RADIAN' if abs(effective-np.deg2rad(1.))<.002 else 'PER_DEGREE' if abs(effective-1)<.02 else 'INCONCLUSIVE',
         'articulated':a.articulated,'limitations':'Installed one-axis fixture; not robot/task acceptance evidence'}
 if a.initial_state_deg is not None:
  from scipy.spatial.transform import Rotation
  observed=float(Rotation.from_quat(final_pose[[1,2,3,0]]).as_rotvec()[2]);expected=float(np.deg2rad(a.initial_state_deg))
  report.update(scope='INITIAL_ARTICULATION_STATE_FIXTURE_NOT_TASK_SUCCESS',free_joint=a.free,floating_root=a.floating_root,
   interpretation='NOT_A_DRIVE_UNIT_TEST',
   initial_quaternion_wxyz=initial_pose.tolist(),first_step_quaternion_wxyz=final_pose.tolist(),state_readbacks=state_readbacks,
   expected_initial_angle_rad=expected,first_step_angle_rad=observed,
   initial_state_preserved=bool(a.free and abs(observed-expected)<1e-5),
   schema_source='https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.2/dev_guide/schemas/physxschema.html')
 (a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
finally:app.close()
