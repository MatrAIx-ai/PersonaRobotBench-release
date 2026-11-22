"""Source-bound mobile G1 sports interface; no NTU trajectory is replayed.

The policy sees source identity/context, RGB and robot proprioception. Object
states/contacts and authored success criteria remain private to the checker.
"""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
import v2d_laptop_episode as core
from persona_bridge.astra import atomic_json
from persona_bridge.v2d import V2DHandoff
from v2d_profile_handoff import load_public_handoff
from v2d_episode_persona import freeze_persona,score_persona
from v2d_sports_policy_checker import contract_for,score_trace

IDS=(605,606,607)


def setup(root,handoff,scene,output,clip_id):
    if clip_id not in IDS:raise ValueError('Unsupported B07 sports ID')
    root=Path(root).resolve();scene=Path(scene).resolve(strict=True);out=Path(output).resolve()
    payload,_=load_public_handoff(handoff,clip_id,root)
    action='bounce ball' if clip_id==607 else 'shoot at the basket'
    if payload['binding']['source_dataset']!='ntu120' or payload['semantic_action']!=action:
        raise ValueError('Source sports identity or intent differs')
    build=json.loads((scene.parent/'build.json').read_text())
    if build.get('schema')!='b07_mobile_g1_sports_scene.v1' or build['output_scene_sha256']!=core.sha(scene):raise ValueError('Unbound sports scene')
    config_path=scene.parent/'object_success.json'
    if core.sha(config_path)!=build['criteria_sha256']:raise ValueError('Sports criteria changed')
    config=json.loads(config_path.read_text());contract=contract_for(clip_id,config)
    out.mkdir(parents=True,exist_ok=False);atomic_json(out/'frozen_contract.json',contract)
    environment={'schema':'b07_sports_policy_binding.v1','scene_sha256':core.sha(scene),'criteria_sha256':build['criteria_sha256'],
        'task_group':config['task_group'],'source_motion_loaded':False,'captured_query_layout_preserved':False}
    atomic_json(out/'frozen_environment_binding.json',environment)
    original=V2DHandoff(json.dumps(payload));persona=freeze_persona(handoff,original,out)
    adapted=original.payload;adapted['raw_instruction']=contract['instruction']
    adapted['personalized_instruction']=contract['instruction']+'\nSource conditioning context:\n'+original.instruction
    adapted['instruction_origin']='Benchmark-authored sports goal using source action label, not an upstream success or persona preference label; source handoff '+original.sha256
    policy=V2DHandoff(json.dumps(adapted));atomic_json(out/'policy_handoff.private.json',policy.payload)
    return {'root':root,'scene':scene,'out':out,'clip_id':clip_id,'contract':contract,'environment_binding':environment,
        'handoff':policy,'source_handoff_sha256':original.sha256,'persona_binding':persona,'family':action,
        'policy_folder':f'v2d_ntu_sports{clip_id}','runtime_task_identifier':f'v2d:ntu120:{clip_id}:g1_policy',
        'build':build,'source_scene_sha256':core.sha(scene),'time_s':0.,'trace':[],'terminated':False,'action_log':[],'model_status':'NOT_RUN','policy':None}


def physics_step(c):
    hz=c.get('physics_hz',240)
    if type(hz) is not int or hz not in (240,480,960):raise ValueError('Explicit supported policy physics rate required')
    return 1/hz


def settled_window(c):
    dt=c['physics_dt'];count=round(.5/dt)
    if count not in (120,240,480) or abs(count*dt-.5)>1e-12:raise ValueError('Supported half-second physical gate required')
    rows=c['trace'][-count:]
    if len(rows)!=count or not np.allclose(np.diff([r['time_s'] for r in rows]),dt,atol=1e-7,rtol=0):raise RuntimeError('Complete settled half-second measurements missing')
    return rows


def reset(c):
    from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation,RigidPrim
    ctx=omni.usd.get_context();ctx.open_stage(str(c['scene']))
    for _ in range(5):c['app'].update()
    stage=ctx.get_stage();stage.Load();stage.SetEditTarget(stage.GetSessionLayer());c['stage']=stage
    robot_prim=stage.GetPrimAtPath('/World/Robot');assert robot_prim
    core.assert_unanchored_robot(stage)
    api=PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath('/World/Robot/pelvis'))
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath('/World/Robot/pelvis'))
    api.CreateEnabledSelfCollisionsAttr(True);api.CreateSolverPositionIterationCountAttr(64);api.CreateSolverVelocityIterationCountAttr(4)
    for p in Usd.PrimRange(robot_prim):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            assert not UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get()
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(False)
        if p.IsA(UsdPhysics.RevoluteJoint) and any(s in p.GetName() for s in ('_hip_','_knee_','_ankle_')):
            drive=UsdPhysics.DriveAPI.Get(p,'angular');drive.CreateDampingAttr(max(3.,float(drive.GetDampingAttr().Get() or 0.)))
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True)
    floor_top=float(cache.ComputeWorldBound(stage.GetPrimAtPath('/World/Floor')).ComputeAlignedBox().GetMax()[2])
    feet=[p for p in Usd.PrimRange(robot_prim,Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI) and any('/'+s+'_ankle_roll_link/' in str(p.GetPath()) for s in ('left','right'))]
    sole=min(float(cache.ComputeWorldBound(p).ComputeAlignedBox().GetMin()[2]) for p in feet)
    m=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(robot_prim)).copy();m[3,2]+=floor_top+.004-sole
    UsdGeom.Xformable(robot_prim).MakeMatrixXform().Set(Gf.Matrix4d(m.tolist()))
    robot_paths=[str(p.GetPath()) for p in Usd.PrimRange(robot_prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    hands=[p for p in robot_paths if '_hand/' in p];assert len(hands)==16
    supports=[str(p.GetPath()) for p in stage.Traverse() if str(p.GetPath()).startswith('/World/Supports/') and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    object_paths=['/World/Objects/basketball'];filters=[*hands,'/World/Floor',*supports];environment_filters=['/World/Floor',*supports,*object_paths]
    scenes=[str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)];assert len(scenes)==1
    dt=physics_step(c)
    world=World(physics_dt=dt,rendering_dt=1/60,physics_prim_path=scenes[0],device='cpu')
    robot=world.scene.add(Articulation('/World/Robot',name='g1'))
    bodies=world.scene.add(RigidPrim([*robot_paths,*object_paths],name='sports_bodies',reset_xform_properties=False))
    objects=world.scene.add(RigidPrim(object_paths,name='sports_ball',reset_xform_properties=False,track_contact_forces=True,
        contact_filter_prim_paths_expr=[filters],max_contact_count=32768))
    environment=world.scene.add(RigidPrim(robot_paths,name='sports_environment',reset_xform_properties=False,track_contact_forces=True,
        contact_filter_prim_paths_expr=[list(environment_filters) for _ in robot_paths],max_contact_count=32768))
    world.reset();names=list(robot.dof_names);assert len(names)==43
    q=np.asarray(robot.get_joint_positions())[0].copy()
    authored={p.GetName():UsdPhysics.DriveAPI.Get(p,'angular').GetTargetPositionAttr().Get() for p in Usd.PrimRange(robot_prim) if p.IsA(UsdPhysics.RevoluteJoint)}
    for i,n in enumerate(names):q[i]=np.deg2rad(authored[n])
    limits=np.asarray(robot.get_dof_limits())[0];assert np.all(q>=limits[:,0]-1e-6)&np.all(q<=limits[:,1]+1e-6)
    robot.set_joint_positions(q[None]);robot.set_joint_position_targets(q[None])
    root_q=np.asarray(robot.get_world_poses()[1])[0];heading=Rotation.from_euler('z',Rotation.from_quat(root_q[[1,2,3,0]]).as_euler('xyz')[2])
    colliders=[p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)]
    disabled=sum(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False for p in colliders)
    c.update(world=world,robot=robot,bodies=bodies,objects=objects,environment_view=environment,names=names,limits=limits,target=q.copy(),home=q.copy(),previous_command=q.copy(),heading=heading,
        hands=hands,filters=filters,environment_filters=environment_filters,robot_paths=robot_paths,body_paths=list(bodies.prim_paths),object_paths=object_paths,
        controlled=[n for n in names if '_ankle_' not in n],physics_dt=dt,record_fn=record)
    caps=np.asarray(robot.get_joint_max_velocities())[0]
    c['joint_command_rate_limits']={n:min(float(caps[i]),4. if 'hand_' in n else 10. if any(s in n for s in ('shoulder','elbow','wrist')) else .4) for i,n in enumerate(names)}
    c['provenance']={'collision_disabled_count':disabled,'collision_enabled_count':len(colliders)-disabled,'robot_self_collisions_enabled':True,
        'runtime_object_pose_commands':0,'runtime_root_pose_commands':0,'external_object_forces':0,'hand_object_constraints':0,
        'joint_max_velocities_rad_s':caps.tolist(),'joint_max_efforts_Nm':np.asarray(robot.get_max_efforts())[0].tolist(),
        'joint_armatures_kg_m2':np.asarray(robot.get_armatures())[0].tolist(),'contact_diagnostic_body_paths':robot_paths,
        'contact_diagnostic_environment_paths':environment_filters,'floor_top_m':floor_top,'initial_pose_origin':c['build']['initial_pose_origin'],
        'source_motion_loaded':False,'original_motion_modified':False,'physics_hz':round(1/dt),'physics_dt_s':dt,'projected_joint_force_note':'Solver-projected reaction; not isolated drive effort.'}
    stage.Flatten().Export(str(c['out']/'asset_scene.usdc'))
    import omni.replicator.core as rep
    c['product']=rep.create.render_product('/World/Robot/torso_link/PolicyCamera',(640,480));c['rgb']=rep.AnnotatorRegistry.get_annotator('rgb');c['rgb'].attach([c['product']])
    core.advance(c,2.,q);c['start_index']=len(c['trace'])


def loaded_depth(view,dt,*,hand_count=None):
    force,_,_,dist,counts,starts=view.get_contact_force_data(dt=dt)
    force=np.asarray(force).reshape(-1);dist=np.asarray(dist).reshape(-1);counts=np.asarray(counts);starts=np.asarray(starts)
    maximum=0.
    for index in np.ndindex(counts.shape):
        if hand_count is not None and index[-1]>=hand_count:continue
        a=int(starts[index]);b=a+int(counts[index])
        if not 0<=a<=b<=len(force):raise ValueError('Contact capacity/indices invalid')
        valid=np.abs(force[a:b])>.05
        if valid.any():maximum=max(maximum,float(np.maximum(0,-dist[a:b][valid]).max()))
    return maximum


def record(c,command):
    dt=c['physics_dt'];p,q=c['bodies'].get_world_poses();op,oq=c['objects'].get_world_poses();ov=c['objects'].get_velocities()
    f=np.asarray(c['objects'].get_contact_force_matrix(dt=dt));assert f.shape==(1,len(c['filters']),3)
    env=np.asarray(c['environment_view'].get_contact_force_matrix(dt=dt));assert env.shape==(len(c['robot_paths']),len(c['environment_filters']),3)
    hand=np.array([[sum(float(np.linalg.norm(f[0,i])) for i,path in enumerate(c['hands']) if '/'+side+'_hand/' in path) for side in ('left','right')]])
    nonfoot=[i for i,path in enumerate(c['robot_paths']) if not path.endswith(('left_ankle_roll_link','right_ankle_roll_link'))]
    nonhand=[i for i,path in enumerate(c['robot_paths']) if path not in c['hands']]
    rp,rq=c['robot'].get_world_poses();rv=c['robot'].get_velocities()
    c['trace'].append({'time_s':c['time_s'],'body_position_m':np.array(p),'body_quaternion_wxyz':np.array(q),
        'joint_position_rad':np.asarray(c['robot'].get_joint_positions())[0].copy(),'joint_velocity_rad_s':np.asarray(c['robot'].get_joint_velocities())[0].copy(),
        'commanded_joint_position_rad':command.copy(),'object_position_m':np.array(op),'object_quaternion_wxyz':np.array(oq),'object_velocity':np.array(ov),
        'hand_force_N':hand,'object_floor_force_N':np.linalg.norm(f[:,len(c['hands'])],axis=-1),
        'object_support_force_N':np.linalg.norm(f[:,len(c['hands'])+1:],axis=-1).sum(1),
        'nonfoot_floor_force_N':float(np.linalg.norm(env[nonfoot,0],axis=-1).sum()),
        'nonhand_object_force_N':float(np.linalg.norm(env[nonhand,-1],axis=-1).sum()),'robot_environment_force_N':env.copy(),
        'loaded_hand_penetration_m':loaded_depth(c['objects'],dt,hand_count=len(c['hands'])),
        'loaded_robot_environment_penetration_m':loaded_depth(c['environment_view'],dt),'loaded_object_environment_penetration_m':loaded_depth(c['objects'],dt),
        'joint_projected_force_Nm':np.asarray(c['robot'].get_measured_joint_efforts())[0].copy(),
        'root_position_m':np.array(rp[0]),'root_quaternion_wxyz':np.array(rq[0]),'root_velocity':np.array(rv[0])})


def initial_placement_gate(c):
    rows=settled_window(c)
    x={k:np.asarray([r[k] for r in rows]) for k in rows[0]};contract=c['contract'];q=x['joint_position_rad']
    tilt=np.arccos(np.clip(Rotation.from_quat(x['root_quaternion_wxyz'][:,[1,2,3,0]]).apply([0,0,1])[:,2],-1,1))
    checks={'finite_measurements':all(np.isfinite(v).all() for v in x.values()),'root_upright':bool(tilt.max()<contract['root_tilt_rad']),
        'joint_limits':bool(np.maximum(c['limits'][:,0]-q,q-c['limits'][:,1]).max()<=contract['joint_tolerance_rad']),
        'both_hands_physically_contact_ball':bool(np.all(x['hand_force_N'][:,0,:]>=contract['initial_hand_contact_N'])),
        'no_nonhand_ball_support':bool(x['nonhand_object_force_N'].max()<contract['contact_N']),
        'no_floor_or_prop_ball_support':bool(max(x['object_floor_force_N'].max(),x['object_support_force_N'].max())<contract['contact_N']),
        'ball_settled_linear':bool(np.linalg.norm(x['object_velocity'][:,:,:3],axis=-1).max()<=contract['initial_linear_speed_m_s']),
        'ball_settled_angular':bool(np.linalg.norm(x['object_velocity'][:,:,3:],axis=-1).max()<=contract['initial_angular_speed_rad_s']),
        'no_nonfoot_floor_contact':bool(x['nonfoot_floor_force_N'].max()<contract['contact_N']),
        'no_deep_loaded_contacts':bool(max(x['loaded_robot_environment_penetration_m'].max(),x['loaded_object_environment_penetration_m'].max())<=contract['loaded_penetration_m']),
        'all_colliders_enabled':c['provenance']['collision_disabled_count']==0}
    atomic_json(c['out']/'initial_placement_gate.json',{'checks':checks,'passed':all(checks.values()),'scope':'Held-ball physical initialization only; not task/persona success'})
    if not all(checks.values()):raise RuntimeError('Sports physical initialization rejected; no model call allowed')


def score(c):
    x={k:np.asarray([r[k] for r in c['trace']]) for k in c['trace'][0]}
    result=score_trace(x,start_index=c['start_index'],limits=c['limits'],provenance=c['provenance'],contract=c['contract'])
    return score_persona(c,result,checker='v2d_sports_policy_checker:score_trace')


observe=core.observe
act=core.act
terminate=core.terminate
replay=core.replay


if __name__=='__main__':
    raise SystemExit(core.main(setup_fn=setup,score_fn=score,allowed_ids=IDS,reset_fn=reset,initial_gate_fn=initial_placement_gate,
        dependency_modules=('v2d_laptop_episode','v2d_sports_policy_checker','sports_object_scoring'),entrypoint_path=__file__,description=__doc__))
