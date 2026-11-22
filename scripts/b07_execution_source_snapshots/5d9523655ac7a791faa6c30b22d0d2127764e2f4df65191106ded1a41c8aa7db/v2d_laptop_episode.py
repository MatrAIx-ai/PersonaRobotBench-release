"""Source-bound, free-base G1 laptop-family policy episode on CS01.

This is an independent policy execution, never replacement source motion.
Models receive robot-mounted RGB, measured proprioception and public source
context only. Object states/contact/criteria stay on the measured checker side.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
from persona_bridge.astra import atomic_json, validate_action
from persona_bridge.v2d import V2DHandoff
from v2d_profile_handoff import load_public_handoff, json_hash
from v2d_episode_persona import freeze_persona,score_persona
from v2d_laptop_checker import CONTRACT, score_trace
from v2d_laptop_reference import LAPTOP_USE_IDS,REFERENCE_QUERY_ID,REFERENCE_INPUT_SCENE_SHA256,verify_reference_inputs


class ModelActionError(ValueError):pass
class InferenceError(RuntimeError):pass


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment_binding(root,scene,build,clip_id):
    verify_reference_inputs(build)
    path=scene.parent/'policy_environment_binding.json'
    if not path.exists():
        if clip_id!=454:raise ValueError('Cross-query fixture requires an explicit shared environment binding')
        return {'scope':'legacy_single_query_policy_fixture','reference_clip_id':454,
                'scene_sha256':sha(scene),'captured_query_initial_state_preserved':False}
    value=json.loads(path.read_text())
    expected={'schema','scope','reference_clip_id','reference_query_id','family','allowed_query_ids',
              'scene_sha256','reference_input_scene_sha256','captured_query_initial_state_preserved','source_motion_used_as_controller'}
    if set(value)!=expected or value['schema']!='v2d_shared_policy_environment.v1' or value['scope']!='shared_initial_policy_fixture':
        raise ValueError('Invalid shared fixture contract')
    if value['scene_sha256']!=sha(scene) or value['reference_clip_id']!=454 or value['family']!='use laptop':
        raise ValueError('Shared fixture scene/reference/family mismatch')
    allowed=value['allowed_query_ids']
    if not isinstance(allowed,list) or any(type(i) is not int or i not in LAPTOP_USE_IDS for i in allowed) or len(allowed)!=len(set(allowed)) or clip_id not in allowed:
        raise ValueError('Query not authorized for this shared fixture')
    index=json.loads((root/'motion_player/index.json').read_text())['samples']
    reference=next(r for r in index if r['number']==454)
    if value['reference_query_id']!=REFERENCE_QUERY_ID or reference['sample_id']!=value['reference_query_id'] or reference['action']!='use laptop':
        raise ValueError('Shared fixture reference differs from the source registry')
    source_scene_hashes={v for k,v in build.get('input_sha256',{}).items() if Path(k).name=='scene.usdc'}
    if (value['reference_input_scene_sha256']!=REFERENCE_INPUT_SCENE_SHA256
        or value['reference_input_scene_sha256'] not in source_scene_hashes
        or value['captured_query_initial_state_preserved'] is not False or value['source_motion_used_as_controller'] is not False):
        raise ValueError('Shared policy fixture cannot claim per-query captured state or source replay')
    return {**value,'binding_sha256':sha(path)}


class ExternalPolicy:
    """No world, object state or private criteria are supplied to this class."""
    def __init__(self,public_context,*,exchange,metadata,horizon,base_controller='imu_ankle_feedback'):
        self.public_context=public_context;self.exchange=Path(exchange);self.metadata=metadata
        self.horizon=horizon;self.history=[];self.calls=[]
        self.base_controller=base_controller

    def step(self,observation,dt):
        from PIL import Image
        folder=self.exchange/f'{len(self.calls):03d}';folder.mkdir(parents=True,exist_ok=False)
        Image.fromarray(np.asarray(observation['cameras']['head'],dtype=np.uint8)).save(folder/'observation.png')
        request={'instruction':observation['instruction'],'robot_state':observation['robot'],
                 'metadata':self.metadata,'time_s':observation['time_s'],
                 'base_mode':'mobile','base_controller':self.base_controller,
                 'decision_horizon_s':self.horizon,'previous_actions':self.history[-3:]}
        atomic_json(folder/'request.json',request)
        atomic_json(folder/'ready.json',{'status':'READY','index':len(self.calls)})
        deadline=time.monotonic()+600
        while not ((folder/'action.json').exists() and (folder/'invocation.json').exists()):
            if (folder/'error.json').exists():
                failure=json.loads((folder/'error.json').read_text())
                if failure.get('completed_model_turns',0):
                    self.calls.append({'folder':str(folder),'failure_kind':failure.get('failure_kind'),
                                       'completed_model_turns':failure['completed_model_turns']})
                if failure.get('failure_kind')=='MODEL_PROTOCOL':raise ModelActionError('Completed model turn violated action protocol')
                raise InferenceError('Local broker infrastructure failed; retain error.json')
            if time.monotonic()>=deadline:raise InferenceError('Timed out waiting for real model; no fallback')
            time.sleep(.25)
        raw=(folder/'action.json').read_bytes();receipt=json.loads((folder/'invocation.json').read_text())
        if (receipt.get('status')!='INFERENCE_COMPLETE_NOT_EXECUTED' or receipt.get('model')!='gpt-6-astra'
            or receipt.get('reasoning_effort')!='medium' or receipt.get('input_sha256')!=sha(folder/'request.json')
            or receipt.get('image_sha256')!=sha(folder/'observation.png')
            or receipt.get('response_sha256')!=hashlib.sha256(raw).hexdigest()):
            raise InferenceError('Unbound or invalid model receipt')
        self.calls.append({'folder':str(folder),'receipt_sha256':sha(folder/'invocation.json'),
                           'observation_time_s':observation['time_s']})
        try:action=validate_action(json.loads(raw),self.metadata['controlled_joint_names'])
        except ValueError as error:raise ModelActionError(str(error)) from error
        self.history.append(action);return action


def create_external_policy(c,factory,clip_id):
    return c['handoff'].create_policy(factory,runtime_task_id=1000000+clip_id,
        folder=c.get('policy_folder',f'v2d_arctic_laptop{clip_id}'),
        joint_names=c['names'],physics_dt=c['physics_dt'])


def request_policy_action(c,observation):
    clock=c['world'].current_time
    action=c['policy'].step(observation,c['physics_dt'])
    assert c['world'].current_time==clock,'Inference must not advance physics'
    return action


def setup(root,handoff,scene,output,clip_id=454):
    if clip_id not in LAPTOP_USE_IDS:raise ValueError('Only declared B07 use-laptop policy tasks are supported')
    root=Path(root).resolve();scene=Path(scene).resolve(strict=True);out=Path(output).resolve()
    payload,_=load_public_handoff(handoff,clip_id,root)
    if payload['binding'].get('source_dataset','arctic')!='arctic' or payload.get('semantic_action')!='use laptop':
        raise ValueError('Only source-bound ARCTIC use-laptop tasks share this functional contract')
    build=json.loads((scene.parent/'build.json').read_text())
    if sha(scene)!=build['output_scene_sha256'] or not build['source_geometry_points_preserved']:
        raise ValueError('Scene build provenance mismatch')
    environment=environment_binding(root,scene,build,clip_id)
    out.mkdir(parents=True,exist_ok=False)
    contract=dict(CONTRACT,clip_id=clip_id)
    atomic_json(out/'frozen_contract.json',contract)
    atomic_json(out/'frozen_environment_binding.json',environment)
    baseline=V2DHandoff(json.dumps(payload))
    persona_binding=freeze_persona(handoff,baseline,out)
    adapted=baseline.payload
    adapted['raw_instruction']=contract['instruction']
    adapted['personalized_instruction']=contract['instruction']+'\nSource conditioning context:\n'+baseline.instruction
    adapted['instruction_origin']='Benchmark-authored G1 task interface; base source handoff SHA256 '+baseline.sha256+'. Not a released imperative or a persona preference.'
    policy_handoff=V2DHandoff(json.dumps(adapted))
    atomic_json(out/'policy_handoff.private.json',policy_handoff.payload)
    return {'root':root,'scene':scene,'out':out,'clip_id':clip_id,'contract':contract,'environment_binding':environment,
            'handoff':policy_handoff,'source_handoff_sha256':baseline.sha256,'persona_binding':persona_binding,
            'build':build,'source_scene_sha256':sha(scene),'time_s':0.,'trace':[],
            'terminated':False,'action_log':[],'model_status':'NOT_RUN','policy':None}


def object_hull_vertices(stage,path):
    """Include every enabled compound collider, including modeled grip pads."""
    from pxr import Usd,UsdGeom,UsdPhysics
    body=stage.GetPrimAtPath(path);cache=UsdGeom.XformCache();points=[]
    for prim in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
        if prim.IsA(UsdGeom.Mesh):vertices=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        elif prim.IsA(UsdGeom.Cube):
            h=float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2
            vertices=np.array([[x,y,z] for x in (-h,h) for y in (-h,h) for z in (-h,h)])
        else:continue
        matrix=np.asarray(cache.ComputeRelativeTransform(prim,body)[0])
        points.append(vertices@matrix[:3,:3]+matrix[3,:3])
    if not points:raise ValueError('Enabled measured object collision geometry required')
    from scipy.spatial import ConvexHull
    vertices=np.concatenate(points)
    return vertices[ConvexHull(vertices).vertices]


def assert_unanchored_robot(stage):
    from pxr import UsdPhysics
    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.FixedJoint):continue
        joint=UsdPhysics.Joint(p)
        if joint.GetJointEnabledAttr().Get() is False:continue
        targets=[joint.GetBody0Rel().GetTargets(),joint.GetBody1Rel().GetTargets()]
        robot=[bool(t and (str(t[0])=='/World/Robot' or str(t[0]).startswith('/World/Robot/'))) for t in targets]
        if any(robot) and not all(robot):raise ValueError('Robot fixed to world or external body: '+str(p.GetPath()))


def reset(c):
    from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation,RigidPrim
    ctx=omni.usd.get_context();ctx.open_stage(str(c['scene']))
    for _ in range(5):c['app'].update()
    stage=ctx.get_stage();stage.Load();stage.SetEditTarget(stage.GetSessionLayer());c['stage']=stage
    robot_prim=stage.GetPrimAtPath('/World/Robot');assert robot_prim
    assert_unanchored_robot(stage)
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath('/World/Robot/pelvis'))
    articulation=PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath('/World/Robot/pelvis'))
    articulation.CreateEnabledSelfCollisionsAttr(True)
    solver_position=int(c.get('solver_position_iterations',64));solver_velocity=int(c.get('solver_velocity_iterations',4))
    if not 4<=solver_position<=255 or not 1<=solver_velocity<=128:raise ValueError('Invalid explicit numerical solver adapter')
    articulation.CreateSolverPositionIterationCountAttr(solver_position);articulation.CreateSolverVelocityIterationCountAttr(solver_velocity)
    for prim in Usd.PrimRange(robot_prim):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            assert not UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(False)
        if prim.IsA(UsdPhysics.RevoluteJoint) and any(s in prim.GetName() for s in ('_hip_','_knee_','_ankle_')):
            drive=UsdPhysics.DriveAPI.Get(prim,'angular');drive.CreateDampingAttr(max(3.,float(drive.GetDampingAttr().Get() or 0.)))
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True)
    floor_top=float(cache.ComputeWorldBound(stage.GetPrimAtPath('/World/Floor')).ComputeAlignedBox().GetMax()[2])
    shapes=[p for p in Usd.PrimRange(robot_prim,Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)
            and any('/'+s+'_ankle_roll_link/' in str(p.GetPath()) for s in ('left','right'))]
    sole=min(float(cache.ComputeWorldBound(p).ComputeAlignedBox().GetMin()[2]) for p in shapes)
    M=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(robot_prim)).copy();M[3,2]+=floor_top+.004-sole
    UsdGeom.Xformable(robot_prim).MakeMatrixXform().Set(Gf.Matrix4d(M.tolist()))
    c['initial_expected_root_pose']=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Robot/pelvis'))).T.copy()
    robot_paths=[str(p.GetPath()) for p in Usd.PrimRange(robot_prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    hands=[p for p in robot_paths if '_hand/' in p];assert len(hands)==16
    desk=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Desk')) if p.HasAPI(UsdPhysics.CollisionAPI)]
    object_paths=['/World/object/bottom','/World/object/top'];filters=[*hands,'/World/Floor',*desk]
    scenes=[str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)];assert len(scenes)==1
    physics_hz=int(c.get('physics_hz',240))
    if physics_hz not in (240,480,960):raise ValueError('Unsupported explicit physics-rate adapter')
    c['physics_dt']=1/physics_hz
    world=World(physics_dt=c['physics_dt'],rendering_dt=1/60,physics_prim_path=scenes[0],device='cpu')
    robot=world.scene.add(Articulation('/World/Robot',name='g1'))
    bodies=world.scene.add(RigidPrim([*robot_paths,*object_paths],name='all_bodies',reset_xform_properties=False))
    floor_view=world.scene.add(RigidPrim(robot_paths,name='robot_floor',reset_xform_properties=False,track_contact_forces=True,
                      contact_filter_prim_paths_expr=[['/World/Floor'] for _ in robot_paths],max_contact_count=32768))
    environment_filters=['/World/Floor',*desk,*object_paths]
    environment_view=world.scene.add(RigidPrim(robot_paths,name='robot_environment',reset_xform_properties=False,
                      track_contact_forces=True,contact_filter_prim_paths_expr=[list(environment_filters) for _ in robot_paths],
                      max_contact_count=32768))
    objects=world.scene.add(RigidPrim(object_paths,name='objects',reset_xform_properties=False,track_contact_forces=True,
                      contact_filter_prim_paths_expr=[list(filters) for _ in object_paths],max_contact_count=32768))
    world.reset();names=list(robot.dof_names);assert len(names)==43
    q=np.asarray(robot.get_joint_positions())[0].copy()
    authored={p.GetName():UsdPhysics.DriveAPI.Get(p,'angular').GetTargetPositionAttr().Get() for p in Usd.PrimRange(robot_prim) if p.IsA(UsdPhysics.RevoluteJoint)}
    for i,name in enumerate(names):
        if authored.get(name) is not None:q[i]=np.deg2rad(authored[name])
    limits=np.asarray(robot.get_dof_limits())[0];assert np.all(q>=limits[:,0]-1e-6)&np.all(q<=limits[:,1]+1e-6)
    initial_hand_margin=float(c.get('initial_hand_margin',0.))
    if initial_hand_margin:
        for i,name in enumerate(names):
            if 'hand_' in name:
                if limits[i,1]-limits[i,0]<=2*initial_hand_margin:raise ValueError('Initial hand margin exceeds the real joint range')
                q[i]=np.clip(q[i],limits[i,0]+initial_hand_margin,limits[i,1]-initial_hand_margin)
    robot.set_joint_positions(q[None,:]);robot.set_joint_position_targets(q[None,:])
    if c.get('initialize_joint_velocities_zero',False):robot.set_joint_velocities(np.zeros_like(q)[None,:])
    root_q=np.asarray(robot.get_world_poses()[1])[0];heading=Rotation.from_euler('z',Rotation.from_quat(root_q[[1,2,3,0]]).as_euler('xyz')[2])
    collision=[p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)]
    disabled=sum(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False for p in collision)
    local=[]
    geometry={}
    from scipy.spatial import ConvexHull
    xform_cache=UsdGeom.XformCache()
    for path in object_paths:
        bound=cache.ComputeRelativeBound(stage.GetPrimAtPath(path),stage.GetPrimAtPath(path)).ComputeAlignedBox()
        local.append([list(bound.GetMin()),list(bound.GetMax())])
        geometry['object_'+str(len(local)-1)]=object_hull_vertices(stage,path)
    tabletop_prim=stage.GetPrimAtPath('/World/Desk/Model/Collision_00')
    table=cache.ComputeWorldBound(tabletop_prim).ComputeAlignedBox()
    matrix=np.asarray(xform_cache.GetLocalToWorldTransform(tabletop_prim))
    vertices=np.asarray(UsdGeom.Mesh(tabletop_prim).GetPointsAttr().Get())@matrix[:3,:3]+matrix[3,:3]
    hull=ConvexHull(vertices);top_faces=hull.simplices[hull.equations[:,2]>.95]
    assert len(top_faces),'Actual tabletop upward support faces required'
    zrange=[float(vertices[top_faces,2].min()),float(vertices[top_faces,2].max())]
    geometry['table_xy_equations']=ConvexHull(vertices[:,:2]).equations
    np.savez_compressed(c['out']/'private_geometry.npz',**geometry)
    c.update(world=world,robot=robot,bodies=bodies,objects=objects,floor_view=floor_view,
             environment_view=environment_view,environment_filters=environment_filters,names=names,limits=limits,
             target=q.copy(),home=q.copy(),previous_command=q.copy(),heading=heading,hands=hands,filters=filters,
             body_paths=list(bodies.prim_paths),robot_paths=list(floor_view.prim_paths),object_paths=list(objects.prim_paths),
             controlled=[n for n in names if '_ankle_' not in n],
             geometry=geometry,
             provenance={'collision_disabled_count':disabled,'collision_enabled_count':len(collision)-disabled,
                'table_xy_bounds_m':[list(table.GetMin())[:2],list(table.GetMax())[:2]],'object_local_bounds_m':local,
                'table_top_surface_z_range_m':zrange,'private_geometry_sha256':sha(c['out']/'private_geometry.npz'),
                'base_center_of_mass_local_m':list(UsdPhysics.MassAPI(stage.GetPrimAtPath(object_paths[0])).GetCenterOfMassAttr().Get()),
                'base_reference_point_origin':'Explicit authored USD model center of mass in base-body coordinates.',
                'physics_hz':physics_hz,'physics_dt_s':c['physics_dt'],
                'initial_hand_margin_rad':initial_hand_margin,
                'initial_joint_velocities_zeroed_before_recording':bool(c.get('initialize_joint_velocities_zero',False)),
                'runtime_object_pose_commands':0,'runtime_root_pose_commands':0,'external_object_forces':0,'hand_object_constraints':0,
                'robot_self_collisions_enabled':True})
    c['provenance']['contact_diagnostic_body_paths']=list(environment_view.prim_paths)
    c['provenance']['contact_diagnostic_environment_paths']=environment_filters
    c['provenance']['joint_max_velocities_rad_s']=np.asarray(robot.get_joint_max_velocities())[0].tolist()
    c['provenance']['joint_max_efforts_Nm']=np.asarray(robot.get_max_efforts())[0].tolist()
    c['provenance']['joint_armatures_kg_m2']=np.asarray(robot.get_armatures())[0].tolist()
    c['provenance']['projected_joint_force_note']='Solver-projected joint force, not isolated drive torque; actuator torque audit remains incomplete.'
    c['provenance']['robot_solver_iterations']={'position':solver_position,'velocity':solver_velocity,
        'reason':'Explicit solver-accuracy variant; physical joint ranges, speed/effort caps and task tolerances unchanged.'}
    assert c['object_paths']==object_paths,'Object order changed'
    import omni.replicator.core as rep
    # Geometry/configuration only, before transient renderer graphs exist.
    stage.Flatten().Export(str(c['out']/'asset_scene.usdc'))
    c['product']=rep.create.render_product('/World/Robot/torso_link/PolicyCamera',(640,480))
    c['rgb']=rep.AnnotatorRegistry.get_annotator('rgb');c['rgb'].attach([c['product']])
    # Save geometry/configuration, while all execution poses remain readbacks.
    advance(c,2.,q)
    c['start_index']=len(c['trace'])


def advance(c,seconds,target):
    robot,world=c['robot'],c['world'];start=c['target'].copy();dt=c.get('physics_dt',1/240);count=round(seconds/dt)
    for k in range(count):
        command=start+(target-start)*((k+1)/count)
        root_q=np.asarray(robot.get_world_poses()[1])[0]
        angles=(c['heading'].inv()*Rotation.from_quat(root_q[[1,2,3,0]])).as_euler('xyz')
        omega=c['heading'].inv().apply(np.asarray(robot.get_velocities())[0,3:])
        for kind,component in (('pitch',1),('roll',0)):
            residual=float(np.clip(1.25*angles[component]+.2*omega[component],-.35,.35))
            for side in ('left','right'):
                i=c['names'].index(side+'_ankle_'+kind+'_joint');desired=np.clip(c['home'][i]+residual,*c['limits'][i])
                command[i]=c['previous_command'][i]+np.clip(desired-c['previous_command'][i],-2*dt,2*dt)
        before=world.current_time;robot.set_joint_position_targets(command[None,:]);world.step(render=False)
        assert abs(world.current_time-before-dt)<1e-7,'Unexpected physics clock advance'
        c['time_s']=float(world.current_time);c['previous_command']=command.copy();c.get('record_fn',record)(c,command)
    c['target']=target.copy()


def initial_spawn_conformance(expected,measured):
    """Check importer coordinates before attributing a result to the policy."""
    expected=np.asarray(expected,float)
    position=float(np.linalg.norm(np.asarray(measured['root_position_m'])-expected[:3,3]))
    actual=Rotation.from_quat(np.asarray(measured['root_quaternion_wxyz'])[[1,2,3,0]])
    angle=float((Rotation.from_matrix(expected[:3,:3]).inv()*actual).magnitude())
    return {'position_error_m':position,'orientation_error_rad':angle,'position_tolerance_m':.03,
        'orientation_tolerance_rad':.05,'passed':position<=.03 and angle<=.05,
        'scope':'First measured physics pose versus declared floor-aligned scene root; not a task-success threshold'}


def initial_placement_gate(c):
    """Reject unstable/penetrating setup before spending model calls."""
    required=round(.5/c.get('physics_dt',1/240))
    rows=c['trace'][-required:];contract=c['contract']
    if len(rows)!=required:raise RuntimeError('Missing settled initialization measurements')
    q=np.asarray([r['joint_position_rad'] for r in rows])
    root_q=np.asarray([r['root_quaternion_wxyz'] for r in rows])
    tilt=np.arccos(np.clip(Rotation.from_quat(root_q[:,[1,2,3,0]]).apply([0,0,1])[:,2],-1,1))
    desk=[i for i,p in enumerate(c['environment_filters']) if p.startswith('/World/Desk/')]
    force=np.asarray([r['robot_environment_force_N'] for r in rows])
    equations=c['geometry']['table_xy_equations'];contained=True
    zmin,zmax=c['provenance']['table_top_surface_z_range_m'];height_valid=True
    for row in rows:
        for part in range(2):
            rot=Rotation.from_quat(row['object_quaternion_wxyz'][part][[1,2,3,0]])
            vertices=rot.apply(c['geometry']['object_'+str(part)])+row['object_position_m'][part]
            contained=contained and bool(np.all(vertices[:,:2]@equations[:,:2].T+equations[:,2]<=1e-6))
            low=float(vertices[:,2].min())
            height_valid=height_valid and low>=zmin-contract['support_height_slack_m']
            if part==0:height_valid=height_valid and low<=zmax+contract['support_height_slack_m']
    velocity=np.asarray([r['object_velocity'] for r in rows])
    checks={'upright':bool(tilt.max()<contract['root_tilt_rad']),
        'finite_measurements':all(np.isfinite(value).all() for row in rows for value in row.values()),
        'joint_limits':bool(np.maximum(c['limits'][:,0]-q,q-c['limits'][:,1]).max()<=contract['joint_tolerance_rad']),
        'no_nonfoot_floor':max(r['nonfoot_floor_force_N'] for r in rows)<contract['contact_N'],
        'no_initial_robot_desk_contact':bool(np.linalg.norm(force[:,:,desk],axis=-1).max()<contract['contact_N']),
        'no_loaded_deep_environment_penetration':max(r['loaded_robot_environment_penetration_m'] for r in rows)<=contract['loaded_penetration_m'],
        'object_on_tabletop':all(float(r['object_tabletop_support_force_N'].sum())>contract['contact_N'] for r in rows),
        'source_object_footprint_fully_on_tabletop':contained,
        'object_at_tabletop_height':bool(height_valid),
        'object_settled_linear':bool(np.linalg.norm(velocity[:,:,:3],axis=-1).max()<=contract['linear_speed_m_s']),
        'object_settled_angular':bool(np.linalg.norm(velocity[:,:,3:],axis=-1).max()<=contract['angular_speed_rad_s']),
        'no_loaded_deep_object_environment_penetration':max(r['loaded_object_environment_penetration_m'] for r in rows)<=contract['loaded_penetration_m'],
        'all_colliders_enabled':c['provenance']['collision_disabled_count']==0}
    spawn=None
    if 'initial_expected_root_pose' in c:
        spawn=initial_spawn_conformance(c['initial_expected_root_pose'],c['trace'][0]);checks['robot_spawn_matches_scene']=spawn['passed']
    atomic_json(c['out']/'initial_placement_gate.json',{'scope':'Settled initialization only, not task/physical acceptance',
        'checks':checks,'passed':all(checks.values()),'maximum_root_tilt_rad':float(tilt.max()),'spawn_pose_conformance':spawn})
    if not all(checks.values()):raise RuntimeError('Initial physical placement gate failed; no model call allowed')


def record(c,command):
    dt=c.get('physics_dt',1/240)
    p,q=c['bodies'].get_world_poses();op,oq=c['objects'].get_world_poses();ov=c['objects'].get_velocities()
    forces=np.asarray(c['objects'].get_contact_force_matrix(dt=dt));assert forces.shape==(2,len(c['filters']),3)
    normal,_,_,distance,counts,starts=c['objects'].get_contact_force_data(dt=dt)
    normal=np.asarray(normal).reshape(-1);distance=np.asarray(distance).reshape(-1);counts=np.asarray(counts);starts=np.asarray(starts)
    depth=0.;object_environment_depth=0.
    for part in range(2):
        for h in range(len(c['filters'])):
            a=int(starts[part,h]);b=a+int(counts[part,h])
            if b>a:
                valid=np.abs(normal[a:b])>.05
                if valid.any():
                    maximum=float(np.maximum(0,-distance[a:b][valid]).max())
                    if h<len(c['hands']):depth=max(depth,maximum)
                    else:object_environment_depth=max(object_environment_depth,maximum)
    ff=np.asarray(c['floor_view'].get_contact_force_matrix(dt=dt))
    environment_force=np.asarray(c['environment_view'].get_contact_force_matrix(dt=dt))
    en,_,_,ed,ec,es=c['environment_view'].get_contact_force_data(dt=dt)
    en=np.asarray(en).reshape(-1);ed=np.asarray(ed).reshape(-1);ec=np.asarray(ec);es=np.asarray(es)
    environment_depth=0.
    for count,start in zip(ec.reshape(-1),es.reshape(-1)):
        a,b=int(start),int(start+count)
        assert b<32768,'Contact diagnostic capacity reached; audit cannot silently truncate'
        if b>a:
            loaded=np.abs(en[a:b])>.05
            if loaded.any():environment_depth=max(environment_depth,float(np.maximum(0,-ed[a:b][loaded]).max()))
    nonfoot=[i for i,path in enumerate(c['robot_paths']) if not path.endswith(('left_ankle_roll_link','right_ankle_roll_link'))]
    hand=np.zeros((2,2));thumb=np.zeros((2,2,3));finger=np.zeros((2,2,3))
    for h,path in enumerate(c['hands']):
        side=0 if '/left_hand/' in path else 1;hand[:,side]+=np.linalg.norm(forces[:,h],axis=-1)
        if '_thumb_' in path:thumb[:,side]+=forces[:,h]
        elif '_index_' in path or '_middle_' in path:finger[:,side]+=forces[:,h]
    root_p,root_q=c['robot'].get_world_poses();root_v=c['robot'].get_velocities()
    c['trace'].append({'time_s':c['time_s'],'body_position_m':np.array(p),'body_quaternion_wxyz':np.array(q),
        'joint_position_rad':np.asarray(c['robot'].get_joint_positions())[0].copy(),
        'joint_velocity_rad_s':np.asarray(c['robot'].get_joint_velocities())[0].copy(),'commanded_joint_position_rad':command.copy(),
        'object_position_m':np.array(op),'object_quaternion_wxyz':np.array(oq),'object_velocity':np.array(ov),
        'hand_force_N':hand,'thumb_force_vector_N':thumb,'finger_force_vector_N':finger,
        'object_floor_force_N':np.linalg.norm(forces[:,len(c['hands'])],axis=-1),
        'object_support_force_N':np.linalg.norm(forces[:,len(c['hands'])+1:],axis=-1).sum(1),
        'object_tabletop_support_force_N':np.maximum(forces[:,c['filters'].index('/World/Desk/Model/Collision_00'),2],0),
        'nonfoot_floor_force_N':float(np.linalg.norm(ff[nonfoot,0],axis=-1).sum()),
        'robot_environment_force_N':environment_force.copy(),
        'loaded_robot_environment_penetration_m':environment_depth,
        'loaded_object_environment_penetration_m':object_environment_depth,
        'joint_projected_force_Nm':np.asarray(c['robot'].get_measured_joint_efforts())[0].copy(),
        'root_position_m':np.array(root_p[0]),'root_quaternion_wxyz':np.array(root_q[0]),'root_velocity':np.array(root_v[0]),
        'loaded_hand_penetration_m':depth})


def observe(c):
    before=c['world'].current_time
    before_q=np.asarray(c['robot'].get_joint_positions()).copy()
    before_v=np.asarray(c['robot'].get_joint_velocities()).copy()
    before_root_v=np.asarray(c['robot'].get_velocities()).copy()
    before_objects=np.asarray(c['objects'].get_world_poses()[0]).copy()
    before_object_v=np.asarray(c['objects'].get_velocities()).copy()
    c['world'].render();c['world'].pause()
    import omni.replicator.core as rep
    rep.orchestrator.step(rt_subframes=8,delta_time=0.,pause_timeline=True)
    c['world'].play()
    assert abs(c['world'].current_time-before)<1e-9,'RGB rendering advanced unrecorded physics'
    assert np.allclose(c['robot'].get_joint_positions(),before_q,atol=1e-7,rtol=0)
    assert np.allclose(c['robot'].get_joint_velocities(),before_v,atol=1e-7,rtol=0),'RGB altered joint velocities'
    assert np.allclose(c['robot'].get_velocities(),before_root_v,atol=1e-7,rtol=0),'RGB altered root velocity'
    assert np.allclose(c['objects'].get_world_poses()[0],before_objects,atol=1e-7,rtol=0)
    assert np.allclose(c['objects'].get_velocities(),before_object_v,atol=1e-7,rtol=0),'RGB altered object velocities'
    frame=np.asarray(c['rgb'].get_data(),dtype=np.uint8)[...,:3].copy();assert frame.shape==(480,640,3)
    r=c['trace'][-1]
    raw={'robot':{'joint_names':c['names'],'joint_positions_rad':r['joint_position_rad'].tolist(),
                  'joint_velocities_rad_s':r['joint_velocity_rad_s'].tolist(),
                  'base_position_m':r['root_position_m'].tolist(),'base_orientation_wxyz':r['root_quaternion_wxyz'].tolist(),
                  'base_linear_velocity_m_s':r['root_velocity'][:3].tolist(),'base_angular_velocity_rad_s':r['root_velocity'][3:].tolist()},
         'cameras':{'head':frame},'camera_metadata':{'head':{'time_s':c['time_s']}}}
    root_rotation=Rotation.from_quat(r['root_quaternion_wxyz'][[1,2,3,0]])
    for side in ('left','right'):
        j=c['body_paths'].index(f'/World/Robot/{side}_hand/{side}_hand_palm_link')
        raw['robot'][side+'_palm_position_base_m']=root_rotation.inv().apply(r['body_position_m'][j]-r['root_position_m']).tolist()
        palm=root_rotation.inv()*Rotation.from_quat(r['body_quaternion_wxyz'][j][[1,2,3,0]])
        raw['robot'][side+'_palm_orientation_base_wxyz']=palm.as_quat()[[3,0,1,2]].tolist()
    return c['handoff'].observation(raw,time_s=c['time_s'],camera_names=('head',))


def command_rate(c,name):
    rate=float(c.get('joint_command_rate_limits',{}).get(name,1. if 'hand_' in name else .4))
    if not np.isfinite(rate) or rate<=0:raise ValueError('Invalid explicit command speed limit')
    return rate


def act(c,action,horizon):
    action=validate_action(action,c['controlled']);target=c['target'].copy()
    for item in action['joint_targets_rad']:
        i=c['names'].index(item['joint']);value=item['position_rad']
        if not c['limits'][i,0]<=value<=c['limits'][i,1]:raise ModelActionError('Target outside USD limits')
        rate=command_rate(c,item['joint'])
        if abs(value-target[i])>horizon*rate+1e-6:raise ModelActionError('Target exceeds declared joint command rate')
        target[i]=value
    before=c['time_s'];advance(c,horizon,target)
    c['action_log'].append({'action':action,'start_s':before,'end_s':c['time_s']})
    return action['done']


def terminate(c):
    advance(c,1.1,c['target']);c['terminated']=True


def score(c):
    x={key:np.asarray([r[key] for r in c['trace']]) for key in c['trace'][0]}
    result=score_trace(x,start_index=c['start_index'],limits=c['limits'],provenance=c['provenance'],geometry=c['geometry'],contract=c['contract'])
    return score_persona(c,result,checker='v2d_laptop_checker:score_trace')


def replay(c):
    """Package all actual physics frames for the separate rendering command."""
    x={key:np.asarray([r[key] for r in c['trace']]) for key in c['trace'][0]}
    x['body_paths']=np.asarray(c['body_paths']);x['joint_names']=np.asarray(c['names'])
    np.savez_compressed(c['out']/'measured_state.npz',**x)


def finish_rejected_action(c,report,error,score_fn):
    """Retain a model rejection, but classify subsequent cleanup failures."""
    report.update(status='MODEL_ACTION_REJECTED',model_error=str(error))
    try:
        terminate(c);report.update(score_fn(c))
    except BaseException:
        import traceback
        report.update(status='ENGINEERING_ERROR',preceding_failure='MODEL_ACTION_REJECTED',error=traceback.format_exc())


def main(*,setup_fn=setup,score_fn=score,allowed_ids=LAPTOP_USE_IDS,dependency_modules=(),entrypoint_path=None,post_reset_fn=None,description=None,reset_fn=None,initial_gate_fn=None):
    entrypoint=Path(entrypoint_path or __file__)
    p=argparse.ArgumentParser(description=description or __doc__)
    for name in ('root','handoff','scene','output','shared-lock'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--mode',choices=('idle','rgb_idle','external'),required=True)
    p.add_argument('--max-decisions',type=int,default=12);p.add_argument('--horizon',type=float,default=3.)
    p.add_argument('--gpu',type=int,default=1);p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--ankle-controller',choices=('imu','posture_pd'),default='imu',help='Explicit independent posture-PD ankle controller; default preserves IMU feedback')
    p.add_argument('--id',type=int,choices=allowed_ids,default=allowed_ids[0]);a=p.parse_args()
    if not 1<=a.max_decisions<=24 or not .5<=a.horizon<=5:p.error('Invalid frozen decision budget')
    c=setup_fn(a.root,a.handoff,a.scene,a.output,a.id);report={'status':'QUEUED','owner_pid':os.getpid(),
        'id':a.id,'owner':'Zongtan Li','batch':'B07','mode':a.mode,'source_binding':c['handoff'].payload['binding'],
        'source_scene_sha256':c['source_scene_sha256'],'driver_sha256':sha(entrypoint),
        'contract_sha256':json_hash(c['contract']),'model_calls':0,'source_replay':False,'original_motion_modified':False,
        'runtime_task_identifier':c.get('runtime_task_identifier',f'v2d:arctic:{a.id}:g1_policy'),'max_decisions':a.max_decisions,'horizon_s':a.horizon,
        'physics_paused_during_inference':True,'complete_workflow_acceptance':False,
        'public_observation_protocol':'robot RGB, measured joints/base, measured palm poses in root frame; object states and contacts remain private'}
    report.update(source_handoff_sha256=c['source_handoff_sha256'],policy_handoff_sha256=c['handoff'].sha256,
                  task_instruction_origin=c['handoff'].payload['instruction_origin'],environment_binding=c['environment_binding'])
    save=lambda:atomic_json(c['out']/'episode.json',report)
    report['task_family']=c.get('family','use laptop')
    report['source_persona_binding']=c['persona_binding']
    report['ankle_controller']=a.ankle_controller
    save();(c['out']/'driver_snapshot.py').write_bytes(entrypoint.read_bytes())
    dependencies={}
    if a.ankle_controller=='posture_pd':
        import v2d_robot_com_balance
        dependency_modules=(*dependency_modules,'v2d_robot_com_balance')
    for module in dict.fromkeys(('persona_bridge.astra','persona_bridge.v2d','persona_bridge.runtime','persona_bridge.v2d_criteria','persona_bridge.instructions','v2d_episode_persona','v2d_laptop_checker','v2d_laptop_reference','v2d_profile_handoff',*dependency_modules)):
        path=Path(sys.modules[module].__file__)
        target=c['out']/('dependency_'+module.replace('.','_')+'.py')
        target.write_bytes(path.read_bytes());dependencies[module]=sha(target)
    report['dependency_sha256']=dependencies;save()
    if a.prepare_only:
        report['status']='PREPARED_NOT_EXECUTED';save();return 0
    import fcntl,subprocess
    with a.shared_lock.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        free=int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free<20000:raise RuntimeError('GPU busy, no concurrent physics start')
        from isaacsim import SimulationApp
        app=SimulationApp(dict(headless=True,renderer='RaytracedLighting',multi_gpu=False,active_gpu=a.gpu,physics_gpu=a.gpu,create_new_stage=False,limit_cpu_threads=6));c['app']=app
        try:
            (reset_fn or reset)(c);(initial_gate_fn or initial_placement_gate)(c)
            if post_reset_fn:post_reset_fn(c)
            c['initial_gate_passed']=True
            if a.ankle_controller=='posture_pd':
                report['controller_adapter'],c['finish_controller_adapter']=v2d_robot_com_balance.install(sys.modules[__name__],c,0.,imu_sign=0.)
                save()
            report.update(status='RUNNING',provenance=c['provenance'],joint_names=c['names'],joint_limits_rad=c['limits'].tolist(),
                start_index=c['start_index'],setup_end_time_s=c['time_s'],asset_scene_sha256=sha(c['out']/'asset_scene.usdc'));save()
            if a.mode in ('idle','rgb_idle'):
                if a.mode=='rgb_idle':
                    from PIL import Image
                    observation=observe(c)
                    Image.fromarray(observation['cameras']['head']).save(c['out']/'initial_live.png')
                    atomic_json(c['out']/'initial_robot_proprioception.json',observation['robot'])
                advance(c,a.horizon,c['target'])
            else:
                metadata={'controlled_joint_names':c['controlled'],
                          'joint_limits_rad':{n:c['limits'][c['names'].index(n)].tolist() for n in c['controlled']},
                          'joint_target_rate_limits_rad_s':{n:command_rate(c,n) for n in c['controlled']}}
                factory=lambda context:ExternalPolicy(context,exchange=c['out']/'policy_exchange',metadata=metadata,horizon=a.horizon,
                    base_controller='ankle_posture_pd' if a.ankle_controller=='posture_pd' else 'imu_ankle_feedback')
                c['policy']=create_external_policy(c,factory,a.id)
                for index in range(a.max_decisions):
                    report.update(status='WAITING_FOR_ASTRA',decision_index=index,simulation_time_s=c['time_s']);save()
                    observation=observe(c)
                    action=request_policy_action(c,observation)
                    report.update(status='EXECUTING_ASTRA',model_calls=len(c['policy'].calls));save()
                    if act(c,action,a.horizon):break
            terminate(c);report.update(score_fn(c));report['status']='MEASURED_POLICY_EPISODE' if a.mode=='external' else 'MEASURED_IDLE_CONTROL'
        except ModelActionError as error:
            finish_rejected_action(c,report,error,score_fn)
        except BaseException:
            import traceback
            report.update(status='ENGINEERING_ERROR',error=traceback.format_exc())
            if not c.get('initial_gate_passed'):
                report.update(task_status='NOT_EVALUATED',physical_quality='INITIALIZATION_REJECTED')
        finally:
            if c.get('finish_controller_adapter'):
                try:report['controller_adapter']=c['finish_controller_adapter']()
                except BaseException:
                    import traceback
                    report.update(status='ENGINEERING_ERROR',controller_adapter_sealing_error=traceback.format_exc())
            if c['trace']:
                replay(c);report['trace_sha256']=sha(c['out']/'measured_state.npz')
                report.update(provenance=c['provenance'],joint_names=c['names'],joint_limits_rad=c['limits'].tolist(),
                              start_index=c.get('start_index',len(c['trace'])))
                if (c['out']/'asset_scene.usdc').is_file():report['asset_scene_sha256']=sha(c['out']/'asset_scene.usdc')
            report.update(model_calls=len(c['policy'].calls) if c['policy'] else 0,actions=c['action_log'],
                          completed_model_turns=len(c['policy'].calls) if c['policy'] else 0,executed_action_segments=len(c['action_log']),
                          source_scene_unchanged=sha(c['scene'])==c['source_scene_sha256']);save();app.close()
    return 1 if report['status']=='ENGINEERING_ERROR' else 0


if __name__=='__main__':raise SystemExit(main())
