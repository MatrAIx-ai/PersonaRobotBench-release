"""Scene/prop-only diagnostic with archived robot replay; no policy evaluation.

Robot collision bodies follow archived source poses, with explicitly opted-in
inferred wrist/finger layers recorded separately. Objects stay dynamic and
receive no runtime poses, forces or holding constraints. Contact-replay outcome
is reported separately from autonomous/policy success, which is not tested.
"""
import argparse,hashlib,json,os,traceback
from pathlib import Path
import numpy as np
VALIDATOR_SCRIPT_BYTES=Path(__file__).read_bytes()
VALIDATOR_SCRIPT_SHA256=hashlib.sha256(VALIDATOR_SCRIPT_BYTES).hexdigest()
from scipy.spatial.transform import Rotation
from sports_object_scoring import score
from source_pose_sampling import between_positions,between_quaternions
from racket_grip_contacts import grip_shapes,on_grip
from rigid_hand_sampling import fixed_hand_mounts,sample_rigid_hands
p=argparse.ArgumentParser();p.add_argument('--numbers',type=int,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--fit',choices=['none','root_frame','racket_neutral','racket_initial_grip','bounce_fingertips'],default='none');p.add_argument('--grip-fit',type=Path);p.add_argument('--finger-adapter',type=Path);p.add_argument('--wrist-adapter',type=Path);p.add_argument('--match-held-object-velocity',action='store_true');p.add_argument('--finger-feedback',action='store_true');p.add_argument('--dynamic-fingers',action='store_true');p.add_argument('--finger-max-torque',type=float,default=.3);p.add_argument('--collision-contact-offset-m',type=float);p.add_argument('--offset',type=float,nargs=3,default=[0,0,0]);p.add_argument('--ball-vz',type=float,default=.6);p.add_argument('--no-action',action='store_true');p.add_argument('--render',action='store_true');p.add_argument('--mesh-collision',choices=['convexHull','convexDecomposition','none'],default='convexHull');p.add_argument('--fitted-objects',type=Path);p.add_argument('--variant-roots',type=Path,nargs='+');p.add_argument('--body-interpolation',choices=['linear','joint-c1'],default='linear');p.add_argument('--hand-interpolation',choices=['independent','rigid-mount'],default='independent');p.add_argument('--hand-position-iterations',type=int,choices=[16,32],default=16);p.add_argument('--hand-velocity-iterations',type=int,choices=[4,8],default=4);p.add_argument('--physics-hz',type=int,choices=[240,960],default=240);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);ROOT=Path(__file__).resolve().parents[1]
(a.output/'validator_snapshot.py').write_bytes(VALIDATOR_SCRIPT_BYTES)
import osqp
from isaacsim import SimulationApp
gpu=int(os.environ.get('ISAAC_GPU_INDEX','1'));app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=8,create_new_stage=False,extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false']))
import omni.usd,omni.physx,omni.timeline,omni.physics.tensors,carb
from pxr import Usd,UsdGeom,UsdPhysics,Gf
from isaacsim.core.api import World
from isaacsim.core.prims import RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from interaction_geometry import joint_graph,forward_kinematics,author_pose
from sports_scene_setup import initialize_source_scene
from task_model_overlay import task_model_alignment
from omni.physx.bindings import _physx
carb.settings.get_settings().set_bool(_physx.SETTING_UPDATE_TO_USD,True)
rows=json.loads((ROOT/'motion_player/task_models/index.json').read_text())['samples'];catalog=json.loads((ROOT/'motion_player/index.json').read_text())['samples'];ctx=omni.usd.get_context();report={'scope':'SOURCE_KINEMATIC_SCENE_CONTACT_REPLAY; NO POLICY TEST','policy_trials':0,'samples':[]}
if a.variant_roots:rows=[dict(row,_variant_root=folder,_variant_id=folder.name) for folder in a.variant_roots for row in rows if row['number'] in a.numbers and (folder/f"{row['number']:03d}"/'fit.json').exists()]
try:
 for row in rows:
  n=row['number']
  if n not in a.numbers:continue
  result={'validator_script_sha256':VALIDATOR_SCRIPT_SHA256,'number':n,'task_group':row['task_group'],'status':'FAIL','policy_tested':False,'diagnostic_robot_mode':('held_initial_body_control_with_inferred_finger_feedback' if a.finger_feedback else 'held_initial_pose_control') if a.no_action else 'original_source_motion','objects_runtime_pose_commands':0,'external_object_forces':0,'hand_object_constraints':0};report['samples'].append(result);world=None
  try:
   folder=(a.output/row['_variant_id'] if '_variant_id' in row else a.output)/f'{n:03d}';folder.mkdir(parents=True,exist_ok=True);fitted_objects=row.get('_variant_root',a.fitted_objects);result['variant']=row.get('_variant_id');scene=ROOT/row['scene'];spec=json.loads((scene/'scene.json').read_text());config=json.loads((scene/'object_success.json').read_text());pb=catalog[n-1]['playback'];base=ROOT/'outputs/recheck700_20261015/input/motion_player/bundles'/pb['bundle'];meta=json.loads((base/pb['metadata']).read_text());motion=base/meta['motion'];before=hashlib.sha256(motion.read_bytes()).hexdigest()
   with np.load(motion,allow_pickle=False) as z:source={k:z[k].copy() for k in z.files}
   times=source['target_times_seconds'];World.clear_instance();ctx.open_stage(str(scene/'initial.usda'))
   for _ in range(4):app.update()
   stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
   wrist_references=None
   if a.wrist_adapter:
    from inferred_wrist_adapter import load_adapter as load_wrists,wrist_graphs,sample_wrists
    wrist_references,wrist_record=load_wrists(a.wrist_adapter,source,before,n)
    joints={v.GetName():UsdPhysics.RevoluteJoint(v) for v in stage.Traverse() if v.IsA(UsdPhysics.RevoluteJoint)}
    for reference in wrist_references:
     for name,value in reference.items():
      joint=joints[name];assert np.deg2rad(joint.GetLowerLimitAttr().Get())-1e-9<=value<=np.deg2rad(joint.GetUpperLimitAttr().Get())+1e-9
    result['inferred_wrist_adapter']=wrist_record;result['original_body_joint_override_count']=6
    if not a.no_action:result['diagnostic_robot_mode']='original_nonwrist_source_with_inferred_wrists'
    result['executed_motion_provenance']='Original 23 non-wrist joints and timestamps; six explicitly inferred wrist references; source archive unchanged'
   finger_references=None
   if a.finger_adapter:
    from inferred_finger_adapter import load_adapter,sample_articulated_hands
    finger_references,adapter_record=load_adapter(a.finger_adapter,source,before,n);fingers=finger_references[0]
    joints={p.GetName():UsdPhysics.RevoluteJoint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    for reference in finger_references:
     for name,value in reference.items():
      assert name in joints
      joint=joints[name];assert np.deg2rad(joint.GetLowerLimitAttr().Get())<=value<=np.deg2rad(joint.GetUpperLimitAttr().Get()),'Inferred finger exceeds mechanical limit'
    spec['initial_joint_positions_rad'].update(fingers);result['inferred_finger_adapter']=adapter_record;result['original_body_joint_override_count']=6 if wrist_references else 0;result['finger_reference_sampling']='separate inferred native-time references; linear angle interpolation; exact sampled source wrist'
   if a.fit=='racket_initial_grip':
    assert not a.finger_adapter,'Do not combine two finger adapters'
    assert a.grip_fit,'Explicit derived finger configuration required'
    fingers=json.loads(a.grip_fit.read_text())['finger_positions_rad'];assert not set(fingers).intersection(source['joint_names']);spec['initial_joint_positions_rad'].update(fingers);result['derived_unobserved_initial_fingers_rad']=fingers
   result['reset_scene_repair']=initialize_source_scene(stage,source,spec)
   _,graph=joint_graph(stage);hand_graphs={side:[j for j in graph if j[1].startswith('/World/Robot/'+side+'_hand/') and (j[0].startswith('/World/Robot/'+side+'_hand/') or j[0]=='/World/Robot/'+side+'_wrist_yaw_link')] for side in ['left','right']};paths=[str(v.GetPath()) for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if v.HasAPI(UsdPhysics.RigidBodyAPI)];li=list(source['g1_link_names']);pelvis=li.index('pelvis');frames=[];palm=[]
   for k in range(len(times)):
    m=np.eye(4);m[:3,:3]=Rotation.from_quat(source['g1_quaternions_wxyz'][k,pelvis][[1,2,3,0]]).as_matrix();m[:3,3]=source['g1_positions_m'][k,pelvis];q={**spec['initial_joint_positions_rad'],**dict(zip(source['joint_names'],source['joint_positions_rad'][k])),**(finger_references[k] if finger_references else {})};fk=forward_kinematics(m,graph,q)
    # Supplied body link poses take precedence over derived hand morphology.
    # Preserve each physical hand mount relative to the supplied wrist, rather
    # than mixing an FK wrist frame with an independently archived body pose.
    hand_corrections={}
    for j,name in enumerate(li):
     path='/World/Robot/'+name
     if path in fk:
      actual=np.eye(4);actual[:3,3]=source['g1_positions_m'][k,j];actual[:3,:3]=Rotation.from_quat(source['g1_quaternions_wxyz'][k,j][[1,2,3,0]]).as_matrix()
      if name in ['left_wrist_yaw_link','right_wrist_yaw_link']:hand_corrections[name.split('_')[0]]=actual@np.linalg.inv(fk[path])
      fk[path]=actual
    for side,correction in hand_corrections.items():
     for path in fk:
      if '/'+side+'_hand/' in path:fk[path]=correction@fk[path]
    frames.append([fk[path] for path in paths]);palm.append(fk['/World/Robot/right_hand/right_hand_palm_link'])
   frames=np.array(frames);hand_mounts,mount_error=([],None) if finger_references else fixed_hand_mounts(paths,frames);result['hand_interpolation']='articulated_missing_finger_adapter' if finger_references else a.hand_interpolation;result['maximum_native_fixed_hand_mount_error']=mount_error;palm=np.array(palm);positions=frames[:,:,:3,3];quats=Rotation.from_matrix(frames[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(len(times),len(paths),4)[:,:,[3,0,1,2]]
   wrist_chains=wrist_graphs(graph) if wrist_references else None
   if wrist_references:
    from inferred_wrist_adapter import kinematic_signature
    if "wrist_kinematic_signature" in wrist_record:assert wrist_record["wrist_kinematic_signature"]==kinematic_signature(graph),"Wrist morphology differs from adapter"
    from inferred_finger_adapter import sample_articulated_hands
    for k in range(len(times)):
     positions[k],quats[k]=sample_wrists(positions[k],quats[k],paths,wrist_chains,wrist_references[k])
     fq={**spec['initial_joint_positions_rad'],**(finger_references[k] if finger_references else {})}
     positions[k],quats[k]=sample_articulated_hands(positions[k],quats[k],paths,hand_graphs,fq)
    frames[:,:,:3,3]=positions;frames[:,:,:3,:3]=Rotation.from_quat(quats[:,:,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(len(times),len(paths),3,3)
    palm=frames[:,paths.index('/World/Robot/right_hand/right_hand_palm_link')]
   feedback=None
   if a.finger_feedback:
    assert finger_references and row['task_group']=='tennis_bat_swing','Separate finger adapter and cylinder racket required'
    from inferred_grip_feedback import CylinderGripFeedback
    feedback=CylinderGripFeedback(stage,finger_references[0],velocity_limit=.5);result['inferred_finger_feedback']=dict(observed=False,body_motion_changed=False,object_commands=False,update_hz=60.,finger_rate_limit_rad_s=.5,purpose='Contact-following grasp only; no object task trajectory reference',adapter_code_sha256=hashlib.sha256(Path(__file__).with_name('inferred_grip_feedback.py').read_bytes()).hexdigest(),surface_sampling=dict(mesh_points=400,cylinder_azimuth=24,cylinder_axial=5),target_surface_gap_m=.00035)
   dynamic_paths=[];finger_drives=None;hand_mount_paths=[];articulated_sides=[]
   if a.dynamic_fingers:
    assert finger_references and not feedback,'Independent finger references required; no competing feedback controller'
    from inferred_finger_drives import configure as configure_finger_drives,target as drive_fingers
    drive_preload=adapter_record.get('finger_drive_preload_rad',{})
    assert set(drive_preload)<=set(finger_references[0]) and all(np.isfinite(v) for v in drive_preload.values())
    for reference in finger_references:
     for name,value in reference.items():
      target=value+drive_preload.get(name,0.);joint=joints[name];assert np.deg2rad(joint.GetLowerLimitAttr().Get())<=target<=np.deg2rad(joint.GetUpperLimitAttr().Get()),'Drive preload exceeds mechanical limit'
    dynamic_sides=adapter_record.get('dynamic_finger_hands',['right'])
    assert dynamic_sides and set(dynamic_sides)<=set(('left','right'))
    gain_units=adapter_record.get('finger_drive_gain_units','USD_DEGREES')
    stiffness=float(adapter_record.get('finger_drive_stiffness',5.));damping=float(adapter_record.get('finger_drive_damping',.05))
    finger_drives=configure_finger_drives(stage,{name:value+drive_preload.get(name,0.) for name,value in finger_references[0].items() if any(name.startswith(side+'_hand_') for side in dynamic_sides)},a.finger_max_torque,gain_units,stiffness,damping)
    helper_bytes=(ROOT/'scripts/inferred_finger_drives.py').read_bytes();(folder/'finger_drive_helper_snapshot.py').write_bytes(helper_bytes)
    dynamic_paths=[path for path in paths if any('/'+side+'_hand/' in path and not path.endswith(side+'_hand_palm_link') for side in dynamic_sides)]
    result['dynamic_finger_actuation']=dict(max_torque_Nm=a.finger_max_torque,stiffness=stiffness,damping=damping,mechanical_parameters='Authored experimental assumptions, not measured Dex3 calibration',body_paths=dynamic_paths,object_constraints=0,drive_preload_rad=drive_preload,actuated_hands=dynamic_sides,kinematic_inferred_finger_joint_names=[name for name in finger_references[0] if not any(name.startswith(side+'_hand_') for side in dynamic_sides)])
    result['dynamic_finger_actuation'].update(gain_units=gain_units,raw_USD_stiffness=stiffness*(np.pi/180 if gain_units=='SI_RADIANS' else 1.),raw_USD_damping=damping*(np.pi/180 if gain_units=='SI_RADIANS' else 1.),helper_sha256=hashlib.sha256(helper_bytes).hexdigest(),
        conservative_uniform_model_torque_bound_Nm=1.4,
        model_torque_bound_source='https://github.com/google-deepmind/mujoco_menagerie/blob/ac6b2b09983786f3036cab1000221017fa2193b4/unitree_g1/g1_with_hands.xml',
        hardware_calibration_claim=False)
    if adapter_record.get('articulated_physical_hand',False):
     from pxr import PhysxSchema
     articulated_sides=list(dynamic_sides)
     for side in articulated_sides:
      palm_path='/World/Robot/'+side+'_hand/'+side+'_hand_palm_link'
      dynamic_paths.append(palm_path)
      # Locate the existing native wrist/palm fixed joint. It is a robot
      # mechanical connection, never a constraint between hand and object.
      mounts=[prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.FixedJoint) and [str(v) for v in UsdPhysics.Joint(prim).GetBody1Rel().GetTargets()]==[palm_path]]
      assert len(mounts)==1
      mount=UsdPhysics.Joint(mounts[0]);mount.CreateExcludeFromArticulationAttr(True);mount.CreateCollisionEnabledAttr(False)
      hand_mount_paths.append(str(mounts[0].GetPath()))
     for prim in stage.Traverse():
      if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in finger_drives:
       state=PhysxSchema.JointStateAPI.Apply(prim,UsdPhysics.Tokens.angular)
       state.CreatePositionAttr(float(np.rad2deg(finger_references[0][prim.GetName()])));state.CreateVelocityAttr(0.)
     result['dynamic_finger_actuation']['hand_mechanical_model']=dict(mode='REDUCED_COORDINATE_HAND_WITH_NATIVE_EXTERNAL_WRIST_PALM_MOUNT',
      sides=articulated_sides,robot_mount_joint_paths=hand_mount_paths,object_mounts=0,
      native_initial_joint_states=True,velocity_limits='Existing PhysxJoint maximum joint velocities now applied to reduced coordinates')
    contact_material=adapter_record.get('authored_finger_contact_material')
    if contact_material:
     from pxr import UsdShade,PhysxSchema
     mu=float(contact_material['static_friction']);dynamic_mu=float(contact_material['dynamic_friction'])
     assert .1<=mu<=1. and 0<dynamic_mu<=mu
     material=UsdShade.Material.Define(stage,'/World/AuthoredFingerContact');surface=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
     surface.CreateStaticFrictionAttr(mu);surface.CreateDynamicFrictionAttr(dynamic_mu);surface.CreateRestitutionAttr(0.)
     physical=PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim());physical.CreateFrictionCombineModeAttr('max');physical.CreateRestitutionCombineModeAttr('min')
     coated=[]
     for side in dynamic_sides:
      for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot/'+side+'_hand')):
       if prim.HasAPI(UsdPhysics.CollisionAPI):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,materialPurpose='physics')
        assert UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose='physics')[0].GetPath()==material.GetPath()
        coated.append(str(prim.GetPath()))
     result['authored_finger_contact_material']=dict(static_friction=mu,dynamic_friction=dynamic_mu,restitution=0.,friction_combine_mode='max',collider_paths=coated,
      provenance='Uncalibrated contact-surface assumption, not measured Dex3 friction',geometry_changed=False,source_motion_or_timestamps_changed=False)
   for v in list(stage.Traverse()):
    if v.IsA(UsdPhysics.Joint) and not (finger_drives and v.GetName() in finger_drives) and str(v.GetPath()) not in hand_mount_paths:v.SetActive(False)
    if v.HasAPI(UsdPhysics.ArticulationRootAPI):v.RemoveAPI(UsdPhysics.ArticulationRootAPI)
   if articulated_sides:
    from pxr import PhysxSchema
    for side in articulated_sides:
     prim=stage.GetPrimAtPath('/World/Robot/'+side+'_hand/'+side+'_hand_palm_link');UsdPhysics.ArticulationRootAPI.Apply(prim)
     articulation=PhysxSchema.PhysxArticulationAPI.Apply(prim);articulation.CreateEnabledSelfCollisionsAttr(True)
     articulation.CreateSolverPositionIterationCountAttr(a.hand_position_iterations);articulation.CreateSolverVelocityIterationCountAttr(a.hand_velocity_iterations)
   for i,path in enumerate(paths):
    v=stage.GetPrimAtPath(path);xf=UsdGeom.Xformable(v);xf.MakeMatrixXform().Set(Gf.Matrix4d(frames[0,i].T.tolist()));xf.SetResetXformStack(True);UsdPhysics.RigidBodyAPI(v).CreateKinematicEnabledAttr(path not in dynamic_paths)
   for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if v.HasAPI(UsdPhysics.CollisionAPI) and v.IsA(UsdGeom.Mesh):UsdPhysics.MeshCollisionAPI.Apply(v).CreateApproximationAttr(a.mesh_collision)
   result['robot_mesh_collision_approximation']=a.mesh_collision
   finger_provenance=('unobserved joint angles; separately inferred native-time Dex3 adapter' if a.finger_adapter and adapter_record['schema']=='inferred-dex3-native-times-v1' else 'unobserved joint angles; separately inferred constant Dex3 adapter' if a.finger_adapter else 'unobserved joint angles; unchanged neutral Dex3 morphology')
   fit={'kind':a.fit,'offset_m':a.offset,'source_fingers':finger_provenance}
   if a.fit=='root_frame':
    align=task_model_alignment(source,spec)
    cache=UsdGeom.XformCache()
    for path in list(spec['objects'][name]['path'] for name in spec['objects'])+list(spec['supports'][name]['path'] for name in spec['supports'])+['/World/Camera']:
     v=stage.GetPrimAtPath(path);matrix=align@np.asarray(cache.GetLocalToWorldTransform(v)).T;UsdGeom.Xformable(v).MakeMatrixXform().Set(Gf.Matrix4d(matrix.T.tolist()))
    if 'hoop_center_m' in config:config['hoop_center_m']=(align@np.r_[config['hoop_center_m'],1])[:3].tolist()
    fit.update(common_geometry_unchanged=True,alignment='Exact same mapping as task_model_overlay visual review',gravity_axis_unchanged=True)
   if a.fit not in ['none','root_frame']:
    # Relocate equipment away from the working hands and ball flight path.
    stand=stage.GetPrimAtPath('/World/Supports/equipment_stand');m=Gf.Matrix4d(UsdGeom.XformCache().GetLocalToWorldTransform(stand));t=m.ExtractTranslation();m.SetTranslateOnly(Gf.Vec3d(float(t[0]+2),float(t[1]),float(t[2])));UsdGeom.Xformable(stand).MakeMatrixXform().Set(m)
   if a.fit=='racket_neutral':
    local=np.eye(4);local[:3,3]=np.array([.11,.18,0])+a.offset;racket=palm[0]@local;UsdGeom.Xformable(stage.GetPrimAtPath('/World/Objects/tennis_racket')).MakeMatrixXform().Set(Gf.Matrix4d(racket.T.tolist()));fit['grip_in_palm_m']=(np.array([.11,0,0])+a.offset).tolist()
   if a.fit=='racket_initial_grip':
    local=np.eye(4);local[:3,:3]=Rotation.from_euler('x',90,degrees=True).as_matrix();local[:3,3]=np.array([.079,.037,0])+a.offset-local[:3,:3]@np.array([0,-.18,0]);racket=palm[0]@local;UsdGeom.Xformable(stage.GetPrimAtPath('/World/Objects/tennis_racket')).MakeMatrixXform().Set(Gf.Matrix4d(racket.T.tolist()));fit['source_fingers']='unobserved; explicit constant initial holding posture, not observed motion';fit['grip_in_palm_m']=(np.array([.079,.037,0])+a.offset).tolist()
    # This clip starts with a racket, so a central stand is unnecessary. Keep
    # the unused tennis ball resting on the floor, rather than floating in air.
    stage.GetPrimAtPath('/World/Supports/equipment_stand').SetActive(False);spec['supports'].pop('equipment_stand');ball=stage.GetPrimAtPath('/World/Objects/tennis_ball');matrix=np.eye(4);matrix[:3,3]=source['g1_positions_m'][0,pelvis]+Rotation.from_quat(source['g1_quaternions_wxyz'][0,pelvis][[1,2,3,0]]).apply([.5,-.4,0]);matrix[2,3]=result['reset_scene_repair']['floor_top_m']+.0333;UsdGeom.Xformable(ball).MakeMatrixXform().Set(Gf.Matrix4d(matrix.T.tolist()));fit['unused_ball_on_floor']=True;fit['equipment_stand_removed']=True
    camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'));center=source['g1_positions_m'][0,pelvis].copy();eye=center+np.array([1.8,-2.6,.8]);camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float,eye)),Gf.Vec3d(*map(float,center)),Gf.Vec3d(0,0,1)).GetInverse());camera.GetFocalLengthAttr().Set(22)
   if a.fit=='bounce_fingertips':
    tip=(palm[0]@np.array([.16,0,0,1]))[:3];m=np.eye(4);m[:3,3]=tip+np.array([0,0,-config['ball_radius_m']+.001])+a.offset;UsdGeom.Xformable(stage.GetPrimAtPath('/World/Objects/basketball')).MakeMatrixXform().Set(Gf.Matrix4d(m.T.tolist()));UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath('/World/Objects/basketball')).CreateVelocityAttr(Gf.Vec3f(0,0,a.ball_vz));fit['initial_ball_velocity_m_s']=[0,0,a.ball_vz]
   if fitted_objects:
    assert a.fit=='none' and a.grip_fit is None,'Object-only fits cannot change the robot/fingers'
    from pxr import Sdf
    from fit_racket_scene_objects import fingerprint
    robot_before=fingerprint(stage);candidate=fitted_objects/f'{n:03d}';fitted_stage=Usd.Stage.Open(str(candidate/'initial.usdc'));fitted_layer=fitted_stage.Flatten()
    for name in ['Objects','Supports','Floor']:
     Sdf.CopySpec(fitted_layer,'/World/'+name,stage.GetSessionLayer(),'/World/'+name)
    # Flatten omits inactive prims. Explicitly suppress supports missing from
    # the fitted stage so weaker canonical definitions cannot reappear.
    for support in spec['supports'].values():
     fitted_support=fitted_stage.GetPrimAtPath(support['path'])
     if not fitted_support or not fitted_support.IsActive():stage.GetPrimAtPath(support['path']).SetActive(False)
    # Replacement supports can have different children. Suppress weaker
    # canonical children absent from the fitted object/scene subtree as well.
    for name in ['Objects','Supports']:
     for prim in list(Usd.PrimRange(stage.GetPrimAtPath('/World/'+name))):
      authored=fitted_stage.GetPrimAtPath(prim.GetPath())
      if not authored or not authored.IsActive():prim.SetActive(False)
      else:
       # A stronger spec does not erase weaker properties. In particular, a
       # replacement support with no local transform must mask the old stand's
       # translate/order rather than inherit it underneath new world positions.
       for attr in prim.GetAttributes():
        fitted_attr=authored.GetAttribute(attr.GetName());value=fitted_attr.Get() if fitted_attr else None
        if value is None:attr.Block()
        else:attr.Set(value)
       for rel in prim.GetRelationships():
        fitted_rel=authored.GetRelationship(rel.GetName());rel.SetTargets(fitted_rel.GetTargets() if fitted_rel else [])
       prim.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit(authored.GetAppliedSchemas()))
    from audit_initial_prop_overlaps import solid_points
    actual_cache=UsdGeom.XformCache();fitted_cache=UsdGeom.XformCache();maximum_geometry_error=0.;verified_colliders=0
    for name in ['Objects','Supports','Floor']:
     for prim in Usd.PrimRange(fitted_stage.GetPrimAtPath('/World/'+name)):
      if not (prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Boundable)):continue
      loaded=stage.GetPrimAtPath(prim.GetPath());assert loaded and loaded.IsActive();left=solid_points(prim,fitted_cache);right=solid_points(loaded,actual_cache);assert left.shape==right.shape
      maximum_geometry_error=max(maximum_geometry_error,float(np.max(abs(left-right))));verified_colliders+=1
    assert maximum_geometry_error<1e-7,'Loaded object geometry differs from fitted scene'
    result['loaded_fitted_geometry_maximum_error_m']=maximum_geometry_error;result['loaded_fitted_colliders_verified']=verified_colliders
    material_checks=[]
    for prim in Usd.PrimRange(fitted_stage.GetPrimAtPath('/World/Objects')):
     if not prim.HasAPI(UsdPhysics.MaterialAPI):continue
     loaded=stage.GetPrimAtPath(prim.GetPath());values={}
     for attr in prim.GetAttributes():
      if not str(attr.GetName()).startswith(('physics:','physxMaterial:')):continue
      value=attr.Get()
      if value is None:continue
      assert loaded.GetAttribute(attr.GetName()).Get()==value,'Fitted physical material changed during composition'
      values[str(attr.GetName())]=value
     material_checks.append(dict(path=str(prim.GetPath()),values=values))
    result['loaded_fitted_physical_materials']=material_checks
    spec['supports']={name:s for name,s in spec['supports'].items() if stage.GetPrimAtPath(s['path']).IsActive()}
    assert robot_before==fingerprint(stage),'Object fitting changed robot prims'
    fit=json.loads((candidate/'fit.json').read_text());result['robot_unchanged_by_scene_fit']=True
    if (candidate/'private_scoring_config.json').exists():config=json.loads((candidate/'private_scoring_config.json').read_text())
    center=source['g1_positions_m'][0,pelvis];eye=center+np.array([1.8,-2.6,.8]);camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'));camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float,eye)),Gf.Vec3d(*map(float,center)),Gf.Vec3d(0,0,1)).GetInverse());camera.GetFocalLengthAttr().Set(22)
   result['scene_fit']=fit
   grip_geometry=grip_shapes(stage) if row['task_group']=='tennis_bat_swing' else None
   if grip_geometry:result['grip_contact_geometry']=dict(method='ACTUAL_GRIP_AND_BUTTCAP_COLLIDERS',contact_envelope_m=.001,shapes=grip_geometry)
   if a.collision_contact_offset_m is not None:
    from pxr import Sdf,PhysxSchema
    assert 0<a.collision_contact_offset_m<=.005,'Contact offset must be a small positive metric margin'
    margins=[]
    for prim in stage.Traverse():
     if prim.HasAPI(UsdPhysics.CollisionAPI):
      api=PhysxSchema.PhysxCollisionAPI.Apply(prim);api.CreateContactOffsetAttr(a.collision_contact_offset_m);api.CreateRestOffsetAttr(0.)
      assert abs(api.GetContactOffsetAttr().Get()-a.collision_contact_offset_m)<1e-8 and api.GetRestOffsetAttr().Get()==0.
      margins.append(str(prim.GetPath()))
    result['explicit_collision_margins']=dict(contact_offset_m=a.collision_contact_offset_m,rest_offset_m=0.,api='PhysxCollisionAPI',collider_count=len(margins),paths=margins)
   if a.match_held_object_velocity:
    assert row['task_group'] in ('tennis_bat_swing','shoot_at_basket','bounce_ball'),'Held rigid-object initial state only'
    object_path='/World/Objects/tennis_racket' if row['task_group']=='tennis_bat_swing' else '/World/Objects/basketball'
    prim=stage.GetPrimAtPath(object_path);center=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T[:3,3]
    # The clip starts in motion. Derive one initial twist from the source,
    # including in the held-body negative so both controls share object state.
    chosen_side='right' if row['task_group']=='tennis_bat_swing' else min(('left','right'),key=lambda side:np.linalg.norm(center-positions[0,paths.index('/World/Robot/'+side+'_hand/'+side+'_hand_palm_link')]))
    epsilon=min(.0001,float(times[1]-times[0])/100);u=epsilon/float(times[1]-times[0])
    pp=between_positions(positions[0],positions[1],u);qq=between_quaternions(quats[0],quats[1],u)
    if wrist_references:
     wq={name:(1-u)*wrist_references[0][name]+u*wrist_references[1][name] for name in wrist_references[0]}
     pp,qq=sample_wrists(pp,qq,paths,wrist_chains,wq)
    if finger_references or wrist_references:
     from inferred_finger_adapter import sample_articulated_hands
     fq={**spec['initial_joint_positions_rad'],**({name:(1-u)*finger_references[0][name]+u*finger_references[1][name] for name in finger_references[0]} if finger_references else {})}
     pp,qq=sample_articulated_hands(pp,qq,paths,hand_graphs,fq)
    else:pp,qq=sample_rigid_hands(pp,qq,hand_mounts)
    if a.body_interpolation=='joint-c1':
     from source_joint_c1_sampling import NativeJointC1
     initial_sampler=NativeJointC1(source,graph,spec['initial_joint_positions_rad'],finger_references,wrist_references,paths,positions,quats)
     pp,qq=initial_sampler.sample(float(times[0])+epsilon)
    pi=paths.index('/World/Robot/'+chosen_side+'_hand/'+chosen_side+'_hand_palm_link');r0=Rotation.from_quat(quats[0,pi][[1,2,3,0]]);r1=Rotation.from_quat(qq[pi][[1,2,3,0]])
    omega=(r1*r0.inv()).as_rotvec()/epsilon;velocity=(pp[pi]-positions[0,pi])/epsilon
    velocity=velocity+np.cross(omega,center-positions[0,pi]);api=UsdPhysics.RigidBodyAPI(prim)
    api.CreateVelocityAttr(Gf.Vec3f(*map(float,velocity)));api.CreateAngularVelocityAttr(Gf.Vec3f(*map(float,np.rad2deg(omega))))
    result['held_object_initial_twist']=dict(object_path=object_path,hand=chosen_side,linear_velocity_m_s=velocity.tolist(),angular_velocity_rad_s=omega.tolist(),method='Derivative of actual sampled initial palm reference; initial state only; no runtime object commands; same source-derived twist in held negative',derivative_step_s=epsilon,body_interpolation=a.body_interpolation)
   stage.Flatten().Export(str(folder/'private_initial_scene.usdc'))
   (folder/'private_scoring_config.json').write_text(json.dumps(config,indent=2)+'\n')
   dt=1/a.physics_hz;world=World(physics_dt=dt,rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu');actor=world.scene.add(RigidPrim([path for path in paths if path not in dynamic_paths],name='source_replay',reset_xform_properties=False));sides={side:[path for path in paths if '/'+side+'_hand/' in path] for side in ['left','right']};hands=sides['left']+sides['right'];nh=len(hands);ns=len(spec['supports']);other_robot=[path for path in paths if path not in hands];filters=hands+['/World/Floor']+[s['path'] for s in spec['supports'].values()]+other_robot;names=list(spec['objects']);bodies={name:world.scene.add(RigidPrim(spec['objects'][name]['path'],name=name,reset_xform_properties=False,track_contact_forces=True,contact_filter_prim_paths_expr=[filters],max_contact_count=32768)) for name in names}
   finger_actor=world.scene.add(RigidPrim(dynamic_paths,name='dynamic_fingers',reset_xform_properties=False)) if dynamic_paths else None
   observed_palm_paths=['/World/Robot/'+side+'_hand/'+side+'_hand_palm_link' for side in ['left','right']]
   palm_observer=world.scene.add(RigidPrim(observed_palm_paths,name='measured_palm_observer',reset_xform_properties=False))
   observed_wrist_paths=['/World/Robot/'+side+'_wrist_yaw_link' for side in ['left','right']]
   wrist_observer=world.scene.add(RigidPrim(observed_wrist_paths,name='measured_wrist_observer',reset_xform_properties=False))
   # Load physical objects without unrecorded settling or startup integration.
   SimulationManager.enable_warm_start_callback(False);SimulationManager.enable_post_warm_start_callback(False);carb.settings.get_settings().set_bool('/app/player/playSimulations',False);tl=omni.timeline.get_timeline_interface();tl.set_auto_update(False);tl.play();app.update();tl.pause();app.update();interface=omni.physx.get_physx_interface();interface.force_load_physics_from_usd();interface.start_simulation();view=omni.physics.tensors.create_simulation_view('numpy',stage_id=ctx.get_stage_id());view.set_subspace_roots('/');SimulationManager._physics_sim_view=view;SimulationManager._simulation_view_created=True;SimulationManager._warmup_needed=False;actor.initialize(view)
   if finger_actor:finger_actor.initialize(view)
   palm_observer.initialize(view);wrist_observer.initialize(view)
   result['solver_convergence_probe']=dict(position_iterations=a.hand_position_iterations,velocity_iterations=a.hand_velocity_iterations,scene_solver_type=world.get_physics_context().get_solver_type(),scope='Numerical timestep/iteration convergence diagnostic; source keys and timestamps, targets, drive gains and object unchanged',physics_hz=a.physics_hz,mount_joint_paths=hand_mount_paths)
   result['solver_convergence_probe']['authored_physics_attributes']={str(v.GetPath()):{attr.GetName():attr.Get() for attr in v.GetAttributes() if ('solver' in attr.GetName().lower() and isinstance(attr.Get(),(int,float,str,bool)))} for v in stage.Traverse() if str(v.GetPath()) in observed_wrist_paths+observed_palm_paths+['/World/Physics']}
   result['solver_convergence_probe']['fixed_mount_frames']={}
   for mount_path in hand_mount_paths:
    joint=UsdPhysics.Joint(stage.GetPrimAtPath(mount_path))
    result['solver_convergence_probe']['fixed_mount_frames'][mount_path]=dict(body0=[str(x) for x in joint.GetBody0Rel().GetTargets()],body1=[str(x) for x in joint.GetBody1Rel().GetTargets()],local_pos0=list(joint.GetLocalPos0Attr().Get()),local_pos1=list(joint.GetLocalPos1Attr().Get()),local_rot0_wxyz=[float(joint.GetLocalRot0Attr().Get().GetReal()),*map(float,joint.GetLocalRot0Attr().Get().GetImaginary())],local_rot1_wxyz=[float(joint.GetLocalRot1Attr().Get().GetReal()),*map(float,joint.GetLocalRot1Attr().Get().GetImaginary())])
   for body in bodies.values():body.initialize(view);body._contact_view.initialize(view)
   contact_patch_frames=[]
   result['contact_patch_observer']=dict(untruncated=True,all_sensor_rows=True,units='world m, signed normal N, friction vector N',actual_drive_torque='UNAVAILABLE_NOT_INFERRED_FROM_STIFFNESS',backend_solver_island_counts='NOT_ATTESTED')
   result['initial_object_dynamics']={}
   for name,body in bodies.items():
    com,_=body.get_coms();velocity=body.get_velocities()[0]
    result['initial_object_dynamics'][name]=dict(center_of_mass_body_m=np.asarray(com).reshape(-1,3)[0].tolist(),linear_velocity_m_s=velocity[:3].tolist(),angular_velocity_rad_s=velocity[3:].tolist())
   for name,body in bodies.items():
    result['initial_object_dynamics'][name]['runtime_mass_kg']=np.asarray(body.get_masses()).tolist()
    result['initial_object_dynamics'][name]['runtime_inertia_tensor']=np.asarray(body.get_inertias()).tolist()
   if a.render:
    import omni.replicator.core as rep
    from PIL import Image
    rp=rep.create.render_product('/World/Camera',(768,576));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([rp]);rep.orchestrator.step(delta_time=0,pause_timeline=True);Image.fromarray(rgb.get_data()[:,:,:3]).save(folder/'initial.png')
    if row['task_group'] in ('tennis_bat_swing','shoot_at_basket','bounce_ball'):
     camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'));old_matrix=camera.GetLocalTransformation();old_focal=camera.GetFocalLengthAttr().Get();center=palm[0][:3,3];eye=center+np.array([.45,-.55,.20]);camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float,eye)),Gf.Vec3d(*map(float,center)),Gf.Vec3d(0,0,1)).GetInverse());camera.GetFocalLengthAttr().Set(45);rep.orchestrator.step(delta_time=0,pause_timeline=True);Image.fromarray(rgb.get_data()[:,:,:3]).save(folder/'initial_hand.png');camera.MakeMatrixXform().Set(old_matrix);camera.GetFocalLengthAttr().Set(old_focal)
   order=[paths.index(path) for path in actor.prim_paths];hand_mounts,_=([],None) if finger_references else fixed_hand_mounts(list(actor.prim_paths),frames[:,order]);positions=positions[:,order];quats=quats[:,order];indices=np.arange(len(actor.prim_paths),dtype=np.uint32);actor.set_world_poses(positions[0],quats[0]);sim=omni.physx.get_physx_simulation_interface();clock=float(times[0]);trace={k:[] for k in ['time','position','quaternion_wxyz','linear_velocity','angular_velocity','hand_force','grip_force','floor_force','support_force','nonhand_robot_force','nonhand_robot_force_by_link','nonhand_grip_force']};finger_trace=[];dynamic_finger_positions=[];dynamic_finger_quaternions=[];max_error=0.;max_q_error=0.
   trace['hand_force_by_link']=[]
   measured_palm_paths=list(palm_observer.prim_paths)
   measured_palm_positions=[];measured_palm_quaternions=[]
   measured_wrist_positions=[];measured_wrist_quaternions=[];measured_wrist_velocities=[];commanded_wrist_positions=[];commanded_wrist_quaternions=[]
   wrist_actor_indices=[list(actor.prim_paths).index(path) for path in wrist_observer.prim_paths]
   joint_sampler=None
   if a.body_interpolation=='joint-c1' and not a.no_action:
    from source_joint_c1_sampling import NativeJointC1
    joint_sampler=NativeJointC1(source,graph,spec['initial_joint_positions_rad'],finger_references,wrist_references,list(actor.prim_paths),positions,quats)
    result['substep_body_interpolation']=dict(mode='PCHIP_JOINTS_AND_ROOT_POSITION_ROTATION_SPLINE_ROOT_ORIENTATION',derived=True,native_timestamps_and_joint_values_edited=False,native_link_arrays_returned_verbatim=True,maximum_native_model_position_difference_m=joint_sampler.maximum_native_model_position_difference_m,maximum_pose_calibration_m=joint_sampler.maximum_pose_calibration_m,maximum_rotation_calibration_rad=joint_sampler.maximum_rotation_calibration_rad,code_sha256=hashlib.sha256(Path(__file__).with_name('source_joint_c1_sampling.py').read_bytes()).hexdigest())
   else:result['substep_body_interpolation']=dict(mode='HELD_INITIAL_CONTROL' if a.no_action else 'LINEAR_POSITIONS_SLERP_ORIENTATIONS',derived=not a.no_action)
   for frame in range(len(times)-1):
    start=float(times[frame]);end=float(times[frame+1]);clock=start
    while clock<end-1e-10:
     step=min(dt,end-clock);u=(clock+step-start)/(end-start);target_p=positions[0] if a.no_action else between_positions(positions[frame],positions[frame+1],u);target_q=quats[0] if a.no_action else between_quaternions(quats[frame],quats[frame+1],u)
     if joint_sampler:target_p,target_q=joint_sampler.sample(clock+step)
     if wrist_references and not joint_sampler:
      wrist_values=wrist_references[0] if a.no_action else {name:(1-u)*wrist_references[frame][name]+u*wrist_references[frame+1][name] for name in wrist_references[0]}
      target_p,target_q=sample_wrists(target_p,target_q,list(actor.prim_paths),wrist_chains,wrist_values)
      fq={**spec['initial_joint_positions_rad'],**(finger_references[0] if a.no_action else {name:(1-u)*finger_references[frame][name]+u*finger_references[frame+1][name] for name in finger_references[0]})} if finger_references else spec['initial_joint_positions_rad']
      target_p,target_q=sample_articulated_hands(target_p,target_q,list(actor.prim_paths),hand_graphs,fq)
     if finger_references:
      fingers=joint_sampler.finger_values(clock+step) if joint_sampler else finger_references[0] if a.no_action else {name:(1-u)*finger_references[frame][name]+u*finger_references[frame+1][name] for name in finger_references[0]}
      target_p,target_q=sample_articulated_hands(target_p,target_q,list(actor.prim_paths),hand_graphs,{**spec['initial_joint_positions_rad'],**fingers})
     elif a.hand_interpolation=='rigid-mount':target_p,target_q=sample_rigid_hands(target_p,target_q,hand_mounts)
     if feedback:
      path_list=list(actor.prim_paths);pi=path_list.index(feedback.palm);palm_world=np.eye(4);palm_world[:3,3]=target_p[pi];palm_world[:3,:3]=Rotation.from_quat(target_q[pi][[1,2,3,0]]).as_matrix()
      rp,rq=bodies['tennis_racket'].get_world_poses();object_world=np.eye(4);object_world[:3,3]=rp[0];object_world[:3,:3]=Rotation.from_quat(rq[0][[1,2,3,0]]).as_matrix()
      fingers=feedback.advance(palm_world,object_world,grip_geometry[0],step)
      target_p,target_q=sample_articulated_hands(target_p,target_q,path_list,hand_graphs,{**spec['initial_joint_positions_rad'],**fingers})
      finger_trace.append([fingers[name] for name in feedback.names])
     if finger_drives:drive_fingers(finger_drives,{name:value+drive_preload.get(name,0.) for name,value in fingers.items()})
     actor._physics_view.set_kinematic_targets(np.c_[target_p,target_q[:,1:],target_q[:,0]].astype(np.float32),indices);sim.simulate(step,clock);sim.fetch_results();clock+=step
     if finger_actor:
      actual_fp,actual_fq=finger_actor.get_world_poses();dynamic_finger_positions.append(actual_fp.copy());dynamic_finger_quaternions.append(actual_fq.copy())
     actual_wp,actual_wq=wrist_observer.get_world_poses();measured_wrist_velocities.append(wrist_observer.get_velocities().copy())
     measured_wrist_positions.append(actual_wp.copy());measured_wrist_quaternions.append(actual_wq.copy());commanded_wrist_positions.append(target_p[wrist_actor_indices].copy());commanded_wrist_quaternions.append(target_q[wrist_actor_indices].copy())
     actual_pp,actual_pq=palm_observer.get_world_poses()
     measured_palm_positions.append(actual_pp.copy());measured_palm_quaternions.append(actual_pq.copy())
     trace['time'].append(clock);values={k:[] for k in trace if k!='time'}
     patch_frame=dict(time_s=clock,objects={})
     for name,body in bodies.items():
      nf,cp,cn,separation,counts,starts=body.get_contact_force_data(dt=step)
      ff,fp,fcounts,fstarts=body.get_friction_data(dt=step)
      nf=np.asarray(nf).reshape(-1);cp=np.asarray(cp);cn=np.asarray(cn);separation=np.asarray(separation).reshape(-1);counts=np.asarray(counts);starts=np.asarray(starts);ff=np.asarray(ff);fp=np.asarray(fp);fcounts=np.asarray(fcounts);fstarts=np.asarray(fstarts)
      patches=[]
      assert counts.shape==starts.shape and counts.shape[1]==len(filters)
      assert fcounts.shape==fstarts.shape and fcounts.shape[1]==len(filters)
      for row in range(counts.shape[0]):
       for col,path in enumerate(filters):
        count=int(counts[row,col]);first=int(starts[row,col]);fcount=int(fcounts[row,col]);ffirst=int(fstarts[row,col])
        if not(count or fcount):continue
        assert first>=0 and first+count<=len(nf) and ffirst>=0 and ffirst+fcount<=len(ff)
        patches.append(dict(sensor_row=row,filter_index=col,filter_path=path,normal_force_N=nf[first:first+count].tolist(),normal_world=cn[first:first+count].tolist(),point_world_m=cp[first:first+count].tolist(),separation_m=separation[first:first+count].tolist(),friction_force_world_N=ff[ffirst:ffirst+fcount].tolist(),friction_point_world_m=fp[ffirst:ffirst+fcount].tolist()))
      patch_frame['objects'][name]=dict(sensor_rows=int(counts.shape[0]),force_matrix_world_N=np.asarray(body.get_contact_force_matrix(dt=step)).tolist(),patches=patches)
      pos,q=body.get_world_poses();vel=body.get_velocities()[0];forces=np.linalg.norm(np.asarray(body.get_contact_force_matrix(dt=step))[0],axis=-1);hf=[float(forces[:len(sides['left'])].sum()),float(forces[len(sides['left']):nh].sum())];gf=[0.,0.];nonhand_grip_force=0.
      if name=='tennis_racket' and forces.max()>0:
       normal,points,_,_,counts,starts=body.get_contact_force_data(dt=step);normal=np.abs(np.asarray(normal).reshape(-1));points=np.asarray(points);counts=np.asarray(counts)[0];starts=np.asarray(starts)[0];rot=Rotation.from_quat(q[0][[1,2,3,0]])
       for h in range(nh):
        b=int(starts[h]);e=b+int(counts[h]);local=rot.inv().apply(points[b:e]-pos[0]);valid=on_grip(local,grip_geometry);gf[0 if h<len(sides['left']) else 1]+=float(normal[b:e][valid].sum())
       for h in range(nh+1+ns,len(filters)):
        b=int(starts[h]);e=b+int(counts[h])
        if e<=b:continue
        local=rot.inv().apply(points[b:e]-pos[0]);valid=on_grip(local,grip_geometry);nonhand_grip_force+=float(normal[b:e][valid].sum())
        events=result.setdefault('first_nonhand_contacts',[])
        if forces[h]>.01 and not any(v['link']==filters[h] and v['object']==name for v in events):
         k=int(np.argmax(normal[b:e]));events.append(dict(time_s=clock,object=name,link=filters[h],force_N=float(forces[h]),peak_contact_in_grip=bool(valid[k]),peak_contact_object_local_m=local[k].tolist()))
      data=dict(nonhand_grip_force=nonhand_grip_force,position=pos[0],quaternion_wxyz=q[0],linear_velocity=vel[:3],angular_velocity=vel[3:],hand_force=hf,hand_force_by_link=forces[:nh].copy(),grip_force=gf,floor_force=float(forces[nh]),support_force=float(forces[nh+1:nh+1+ns].sum()),nonhand_robot_force=float(forces[nh+1+ns:].sum()),nonhand_robot_force_by_link=forces[nh+1+ns:].copy())
      for key,value in data.items():values[key].append(value)
     contact_patch_frames.append(patch_frame)
     for key,value in values.items():trace[key].append(value)
    actual,actual_q=actor.get_world_poses();max_error=max(max_error,float(np.max(abs(actual-target_p))));max_q_error=max(max_q_error,float(np.minimum(np.linalg.norm(actual_q-target_q,axis=-1),np.linalg.norm(actual_q+target_q,axis=-1)).max()))
    if a.render and frame in [len(times)//2,len(times)-2]:
     rep.orchestrator.step(delta_time=0,pause_timeline=True);Image.fromarray(rgb.get_data()[:,:,:3]).save(folder/f'frame_{frame:04d}.png')
    if frame%15==0:app.update()
   patch_path=folder/'private_contact_patches.json';patch_path.write_text(json.dumps(dict(filters=filters,frames=contact_patch_frames),separators=(',',':')))
   result['contact_patch_observer']['sha256']=hashlib.sha256(patch_path.read_bytes()).hexdigest()
   arrays={k:np.asarray(v) for k,v in trace.items()};arrays['names']=np.array(names);
   arrays['hand_force_link_paths']=np.array(hands);arrays['measured_hand_palm_paths']=np.array(measured_palm_paths)
   arrays['measured_hand_palm_positions_m']=np.array(measured_palm_positions);arrays['measured_hand_palm_quaternions_wxyz']=np.array(measured_palm_quaternions)
   arrays['measured_wrist_velocities']=np.array(measured_wrist_velocities);arrays['measured_wrist_velocity_units']=np.array(['m/s','rad/s']);arrays['measured_wrist_paths']=np.array(wrist_observer.prim_paths);arrays['measured_wrist_positions_m']=np.array(measured_wrist_positions);arrays['measured_wrist_quaternions_wxyz']=np.array(measured_wrist_quaternions);arrays['commanded_wrist_positions_m']=np.array(commanded_wrist_positions);arrays['commanded_wrist_quaternions_wxyz']=np.array(commanded_wrist_quaternions)
   if feedback:
    arrays['inferred_finger_joint_names']=np.array(feedback.names);arrays['inferred_finger_positions_rad']=np.asarray(finger_trace);result['inferred_finger_feedback']['update_count']=feedback.update_count;result['inferred_finger_feedback']['initial_predicted_contact_gaps_m']=feedback.first_contact_gaps_m
   if finger_actor:
    arrays['dynamic_finger_body_paths']=np.array(finger_actor.prim_paths);arrays['dynamic_finger_positions_m']=np.array(dynamic_finger_positions);arrays['dynamic_finger_quaternions_wxyz']=np.array(dynamic_finger_quaternions)
   arrays['nonhand_robot_names']=np.array(other_robot);np.savez_compressed(folder/'private_object_trace.npz',**arrays);outcome=score(arrays,config);result.update(status='PASS' if max_error<1e-5 and max_q_error<1e-5 else 'SOURCE_REPLAY_ERROR',contact_replay_outcome=outcome,maximum_executed_reference_position_error_m=max_error,maximum_executed_reference_quaternion_chord_error=max_q_error,original_keyframe_count=len(times),original_timestamp_sha256=hashlib.sha256(times.tobytes()).hexdigest(),source_motion_sha256=before,source_file_unchanged=hashlib.sha256(motion.read_bytes()).hexdigest()==before,source_keyframes_and_timestamps_edited=False,policy_success_validated=False)
   result['measured_trace_sha256']=hashlib.sha256((folder/'private_object_trace.npz').read_bytes()).hexdigest()
   result['measurement_schema']='sports_physical_state_v2'
   result['source_motion_replayed']=not a.no_action
   if wrist_references or a.no_action:
    from inferred_wrist_adapter import reference_similarity
    result['executed_motion_similarity']=reference_similarity(source,wrist_references,static=a.no_action)
    result['actual_changed_joint_reference_count']=len(result['executed_motion_similarity']['changed_joint_names'])
   else:
    result['maximum_original_keyframe_position_error_m']=max_error;result['maximum_original_keyframe_quaternion_chord_error']=max_q_error
   (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');print('SCENE_REPLAY',n,result['status'],outcome['task_outcome'],outcome.get('failed_checks'),flush=True)
   if a.render:rgb.detach();rp.destroy()
  except Exception:result['error']=traceback.format_exc();print(result['error'],flush=True)
  finally:
   if world:world.stop()
   World.clear_instance();ctx.close_stage();(a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
finally:app.close()
