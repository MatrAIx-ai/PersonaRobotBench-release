"""Version-bound free-base analytical native-drive saturation experiment.

Independent mechanism calibration, not a G1 task or original human motion.
Two separated coaxial rotors, gravity0, no contacts, no root anchoring. Applied
native motor torque is inferred from measured relative angular acceleration and
the measured floating-base mass matrix, not from the configured cap or a clamp.
"""
import argparse,hashlib,importlib.metadata,json,os,traceback
from pathlib import Path
import numpy as np
from native_actuation_audit import runtime_backend,physics_binary_fingerprint

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--shared-lock',type=Path,required=True);p.add_argument('--gpu',type=int,default=1);p.add_argument('--solver-position-iterations',type=int,default=128);p.add_argument('--solver-velocity-iterations',type=int,default=8);a=p.parse_args()
 if not 4<=a.solver_position_iterations<=255 or not 1<=a.solver_velocity_iterations<=128:raise ValueError('Invalid articulation solver profile')
 a.output.mkdir(exist_ok=False)
 report=dict(schema='b07_native_drive_limit_calibration.v2',scope=__doc__,owner_pid=os.getpid(),status='QUEUED',cases=[],source_motion_loaded=False,task_or_persona_acceptance=False,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 save=lambda:(a.output/'report.json').write_text(json.dumps(report,indent=2));save();(a.output/'calibration_snapshot.py').write_bytes(Path(__file__).read_bytes())
 import fcntl
 with a.shared_lock.open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  from isaacsim import SimulationApp
  app=SimulationApp(dict(headless=True,renderer='RaytracedLighting',multi_gpu=False,active_gpu=a.gpu,physics_gpu=a.gpu,create_new_stage=False,limit_cpu_threads=4))
  try:
   import omni.usd,omni.kit.app
   from pxr import UsdGeom,UsdPhysics,PhysxSchema,Gf
   from isaacsim.core.api import World
   from isaacsim.core.prims import Articulation
   report.update(status='RUNNING',kit_build=omni.kit.app.get_app().get_build_version(),sdk_physics_module=str(__import__('omni.physics.tensors',fromlist=['x']).__file__))
   try:report['isaacsim_version']=importlib.metadata.version('isaacsim')
   except importlib.metadata.PackageNotFoundError:report['isaacsim_version']='PACKAGE_METADATA_UNAVAILABLE'
   for mode,hz,sign in __import__('itertools').product(('force','acceleration'),(240,480),(-1,1)):
    World.clear_instance();omni.usd.get_context().new_stage()
    for _ in range(3):app.update()
    stage=omni.usd.get_context().get_stage();UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdGeom.Xform.Define(stage,'/World');UsdGeom.Xform.Define(stage,'/World/Test');scene=UsdPhysics.Scene.Define(stage,'/World/PhysicsScene');scene.CreateGravityMagnitudeAttr(0.);PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateSolverTypeAttr('TGS')
    for name,z in [('base',0.),('rotor',.03)]:
     disk=UsdGeom.Cylinder.Define(stage,'/World/Test/'+name);disk.CreateRadiusAttr(.1);disk.CreateHeightAttr(.02);disk.CreateAxisAttr('Z');UsdGeom.Xformable(disk).AddTranslateOp().Set(Gf.Vec3d(0,0,z));prim=disk.GetPrim();UsdPhysics.RigidBodyAPI.Apply(prim);UsdPhysics.CollisionAPI.Apply(prim);mass=UsdPhysics.MassAPI.Apply(prim);mass.CreateMassAttr(1.);mass.CreateCenterOfMassAttr(Gf.Vec3f(0));mass.CreateDiagonalInertiaAttr(Gf.Vec3f((3*.1**2+.02**2)/12,(3*.1**2+.02**2)/12,.1**2/2));rb=PhysxSchema.PhysxRigidBodyAPI.Apply(prim);rb.CreateDisableGravityAttr(True);rb.CreateLinearDampingAttr(0.);rb.CreateAngularDampingAttr(0.);rb.CreateMaxAngularVelocityAttr(1e6)
    root=stage.GetPrimAtPath('/World/Test/base');UsdPhysics.ArticulationRootAPI.Apply(root);art=PhysxSchema.PhysxArticulationAPI.Apply(root);art.CreateSolverPositionIterationCountAttr(a.solver_position_iterations);art.CreateSolverVelocityIterationCountAttr(a.solver_velocity_iterations)
    joint=UsdPhysics.RevoluteJoint.Define(stage,'/World/Test/joint');joint.CreateBody0Rel().SetTargets(['/World/Test/base']);joint.CreateBody1Rel().SetTargets(['/World/Test/rotor']);joint.CreateAxisAttr('Z');joint.CreateLocalPos0Attr(Gf.Vec3f(0,0,.015));joint.CreateLocalPos1Attr(Gf.Vec3f(0,0,-.015));joint.CreateLowerLimitAttr(-360.);joint.CreateUpperLimitAttr(360.);pj=PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim());pj.CreateJointFrictionAttr(0.);pj.CreateMaxJointVelocityAttr(1e6)
    drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular');drive.CreateTypeAttr(mode);drive.CreateStiffnessAttr(1e6);drive.CreateDampingAttr(0.);drive.CreateMaxForceAttr(.2);drive.CreateTargetPositionAttr(90.*sign)
    stage.GetRootLayer().Export(str(a.output/f'{mode}_{hz}_{sign}_fixture.usda'))
    world=World(physics_dt=1/hz,rendering_dt=1/60,physics_prim_path='/World/PhysicsScene',device='cpu');robot=world.scene.add(Articulation('/World/Test',name='calibration'));world.reset();assert len(robot.dof_names)==1
    robot.set_world_poses(positions=np.array([[0.,0.,0.]]),orientations=np.array([[1.,0.,0.,0.]]));robot.set_velocities(np.zeros((1,6)));robot.set_joint_positions(np.zeros((1,1)));robot.set_joint_velocities(np.zeros((1,1)));robot.set_joint_position_targets(np.array([[sign*np.pi/2]]))
    backend=runtime_backend(stage)
    report['articulation_iterations']=[int(art.GetSolverPositionIterationCountAttr().Get()),int(art.GetSolverVelocityIterationCountAttr().Get())]
    if report['articulation_iterations']!=[a.solver_position_iterations,a.solver_velocity_iterations]:raise RuntimeError('Calibration articulation settings changed')
    if 'backend' in report and report['backend']!=backend:raise RuntimeError('Calibration backend changed across cases')
    report['backend']=backend
    samples=[];cap=float(np.asarray(robot.get_max_efforts())[0,0]);runtime_type=int(np.asarray(robot._physics_view.get_drive_types())[0,0])
    for step in range(round(.1*hz)):
     v0=float(np.asarray(robot.get_joint_velocities())[0,0]);mass=np.asarray(robot._physics_view.get_generalized_mass_matrices())[0].astype(float);assert mass.shape==(7,7);h=float(np.linalg.inv(mass)[-1,-1]);world.step(render=False);v1=float(np.asarray(robot.get_joint_velocities())[0,0]);tau=(v1-v0)*hz/h
     samples.append(dict(step=step,inverse_joint_mass=h,velocity_before=v0,velocity_after=v1,inferred_native_motor_torque_Nm=tau,projected_joint_load_Nm=float(np.asarray(robot.get_measured_joint_efforts())[0,0]),explicit_actuation_readback_Nm=float(np.asarray(robot.get_applied_joint_efforts())[0,0])))
    inferred=np.array([x['inferred_native_motor_torque_Nm'] for x in samples]);case=dict(mode=mode,physics_hz=hz,sign=sign,native_cap_readback_Nm=cap,runtime_drive_type=runtime_type,steps=len(samples),torque_min_Nm=float(inferred.min()),torque_max_Nm=float(inferred.max()),maximum_torque_cap_error_Nm=float(np.max(abs(inferred-sign*.2))),maximum_inverse_inertia_error=max(abs(x['inverse_joint_mass']-400.) for x in samples),maximum_explicit_effort_Nm=max(abs(x['explicit_actuation_readback_Nm']) for x in samples),force_semantics_pass=bool(np.isfinite(inferred).all() and abs(cap-.2)<1e-6 and np.max(abs(inferred-sign*.2))<1e-5 and max(abs(x['inverse_joint_mass']-400.) for x in samples)<.004 and max(abs(x['explicit_actuation_readback_Nm']) for x in samples)<1e-9 and runtime_type=={'force':1,'acceleration':2}[mode]),samples=samples)
    report['cases'].append(case);save();world.stop()
   report['physics_binaries_sha256']=physics_binary_fingerprint()
   report['analytic_rotor_inertia_kg_m2']=.005;report['analytic_relative_inverse_inertia']=400.
   report['status']='CALIBRATION_PASS' if all(x['force_semantics_pass'] for x in report['cases']) else 'CALIBRATION_FAIL';save()
  except BaseException:report.update(status='ENGINEERING_ERROR',error=traceback.format_exc());save();raise
  finally:app.close()
 return 0 if report['status']=='CALIBRATION_PASS' else 1

if __name__=='__main__':raise SystemExit(main())
