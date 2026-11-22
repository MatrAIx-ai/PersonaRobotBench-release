"""Restore real joints and measured hand mounts in an explicit derived scene.

No source poses, timestamps, joint frames or robot geometry are edited. Mobile
is the default; an explicit fixed-base diagnostic remains available. Actual
root tracking must be measured separately from body-joint agreement.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf,Sdf
from audit_source_policy_kinematics import inspect
from audit_initial_prop_overlaps import solid_points
from build_interaction_scenes import shape

def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--base-mode',choices=['mobile','fixed'],default='mobile');p.add_argument('--self-collisions',choices=['on','off'],default='on');p.add_argument('--controller-profile',choices=['diagnostic','isaaclab_leg_pd'],default='diagnostic');a=p.parse_args()
    assert not (a.output/'initial.usdc').exists(),'Use a fresh derived output'
    case=json.loads((a.scene/'case.json').read_text());report,times,coordinates=inspect(a.scene)
    assert report['maximum_joint_anchor_error_m']<1e-6 and report['maximum_joint_off_axis_rad']<1e-5
    assert all(r.get('maximum_limit_violation_rad',0)<1e-4 for r in report['joints'])
    assert all(v['position_variation_m']<1e-6 and v['rotation_variation_rad']<1e-6 for v in report['mounts'].values())
    source=Usd.Stage.Open(str(a.scene/'source_scene.usda'));stage=Usd.Stage.Open(source.Flatten())
    schema_repairs=[]
    # Old display composition incorrectly authored an Xform over a referenced
    # Cube floor. Restore its exact canonical type before physics; an enabled
    # CollisionAPI on an empty Xform is not a physical floor.
    canonical=Usd.Stage.Open(case['source_scene']) if case.get('source_scene') else None
    for name in ['Ground','Floor']:
        floor=stage.GetPrimAtPath('/World/SourceSceneCandidate/'+name)
        original=canonical.GetPrimAtPath('/World/'+name) if canonical else None
        if floor and original and original.IsA(UsdGeom.Boundable) and floor.GetTypeName()!=original.GetTypeName():
            schema_repairs.append({'path':str(floor.GetPath()),'from':floor.GetTypeName(),'to':original.GetTypeName()})
            floor.SetTypeName(original.GetTypeName())
    cache=UsdGeom.XformCache(0);pelvis=case['actor_prim_paths']['g1']['pelvis']
    matrix=cache.GetLocalToWorldTransform(stage.GetPrimAtPath(pelvis));base_position=matrix.ExtractTranslation();base_rotation=matrix.ExtractRotationQuat()
    initial={n:float(v[0]) for n,v in coordinates};joint_names=[n for n,v in coordinates]
    for prim in stage.Traverse():
        path=str(prim.GetPath())
        if '/Actors/' not in path:continue
        for attr in prim.GetAttributes():
            if attr.GetTimeSamples():
                value=attr.Get(0);attr.Clear();attr.Set(value)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            api=UsdPhysics.RigidBodyAPI(prim);api.CreateKinematicEnabledAttr(False);api.CreateRigidBodyEnabledAttr(True)
            prim.CreateAttribute('physxRigidBody:maxDepenetrationVelocity',Sdf.ValueTypeNames.Float).Set(1.)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(True)
            if prim.IsA(UsdGeom.Mesh):UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
        if prim.IsA(UsdPhysics.Joint):
            joint=UsdPhysics.Joint(prim);joint.CreateJointEnabledAttr(True);joint.CreateExcludeFromArticulationAttr(False)
            if a.base_mode=='mobile' and (not joint.GetBody0Rel().GetTargets() or not joint.GetBody1Rel().GetTargets()):joint.CreateJointEnabledAttr(False)
        if prim.IsA(UsdPhysics.RevoluteJoint):
            value=initial[prim.GetName()];hand='/Actors/g1/' not in path
            drive=UsdPhysics.DriveAPI.Apply(prim,'angular');drive.CreateTypeAttr('force')
            drive.CreateTargetPositionAttr(float(np.rad2deg(value)));drive.CreateTargetVelocityAttr(0)
            drive.CreateStiffnessAttr(20. if hand else 2000.);drive.CreateDampingAttr(1. if hand else 80.)
            if not hand and a.controller_profile=='isaaclab_leg_pd':
                if '_hip_' in prim.GetName():drive.CreateStiffnessAttr(100.);drive.CreateDampingAttr(2.5)
                elif '_knee_' in prim.GetName():drive.CreateStiffnessAttr(200.);drive.CreateDampingAttr(5.)
                elif '_ankle_' in prim.GetName():drive.CreateStiffnessAttr(20.);drive.CreateDampingAttr(.2 if '_pitch_' in prim.GetName() else .1)
            previous=drive.GetMaxForceAttr().Get();limit=2. if hand else 100.
            drive.CreateMaxForceAttr(float(min(previous,limit)) if previous and np.isfinite(previous) and previous>0 else limit)
            prim.AddAppliedSchema('PhysxJointStateAPI:angular')
            prim.CreateAttribute('state:angular:physics:position',Sdf.ValueTypeNames.Float).Set(float(np.rad2deg(value)))
            prim.CreateAttribute('state:angular:physics:velocity',Sdf.ValueTypeNames.Float).Set(0.)
    root='/World/Actors'
    for name,obj in case['object_scene_spec']['objects'].items():
        path=obj['path']
        if not stage.GetPrimAtPath(path):path=path.replace('/World/Objects/','/World/SourceSceneCandidate/Objects/')
        prim=stage.GetPrimAtPath(path);assert prim and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)
        UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(True)
    if a.base_mode=='fixed':
        anchor=UsdPhysics.FixedJoint.Define(stage,root+'/PolicyBaseAnchor');anchor.CreateBody1Rel().SetTargets([pelvis])
        anchor.CreateLocalPos0Attr(Gf.Vec3f(*base_position));anchor.CreateLocalRot0Attr(Gf.Quatf(base_rotation));articulation_prim=anchor.GetPrim()
    else:articulation_prim=stage.GetPrimAtPath(pelvis)
    UsdPhysics.ArticulationRootAPI.Apply(articulation_prim)
    articulation_prim.AddAppliedSchema('PhysxArticulationAPI')
    articulation_prim.CreateAttribute('physxArticulation:enabledSelfCollisions',Sdf.ValueTypeNames.Bool).Set(a.self_collisions=='on')
    articulation_prim.CreateAttribute('physxArticulation:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(32)
    articulation_prim.CreateAttribute('physxArticulation:solverVelocityIterationCount',Sdf.ValueTypeNames.Int).Set(8)
    for side,mount in report['mounts'].items():
        wrist=case['actor_prim_paths']['g1'][side+'_wrist_yaw_link']
        with np.load(case['motion_path'],allow_pickle=False) as z:name=z[side+'_link_names'].tolist()[0]
        hand=case['actor_prim_paths'][side][name]
        joint=UsdPhysics.FixedJoint.Define(stage,root+'/PolicyMount_'+side)
        joint.CreateBody0Rel().SetTargets([wrist]);joint.CreateBody1Rel().SetTargets([hand])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*mount['initial_position_local_m']))
        q=mount['initial_quaternion_local_xyzw'];joint.CreateLocalRot0Attr(Gf.Quatf(q[3],Gf.Vec3f(*q[:3])))
    # This environment-only floor edit never changes archived foot samples.
    # Mobile reset needs a supporting floor at the initial sole, not a floor
    # lowered to an unrelated future pose envelope. Report reference penetration
    # separately rather than moving the floor away from the initial robot.
    sole=[];initial_cache=UsdGeom.XformCache(0)
    for side in ['left','right']:
        foot=stage.GetPrimAtPath(case['actor_prim_paths']['g1'][side+'_ankle_roll_link'])
        sole.extend(solid_points(v,initial_cache) for v in Usd.PrimRange(foot) if v.HasAPI(UsdPhysics.CollisionAPI) and v.IsA(UsdGeom.Boundable))
    assert sole,'Missing physical foot collision geometry'
    desired_floor_top=float(np.concatenate(sole)[:,2].min())-.0003
    if not any(stage.GetPrimAtPath('/World/SourceSceneCandidate/'+n) for n in ['Ground','Floor']):
        parent=stage.GetPrimAtPath('/World/SourceSceneCandidate');pm=np.asarray(initial_cache.GetLocalToWorldTransform(parent)).T
        center=np.linalg.inv(pm)@np.r_[np.asarray(base_position)[:2],desired_floor_top-.05,1.]
        shape(stage,'/World/SourceSceneCandidate/Ground',center[:3],[8,8,.1],(.6,.65,.7))
    for name in ['Ground','Floor']:
        floor=stage.GetPrimAtPath('/World/SourceSceneCandidate/'+name)
        if floor and floor.IsA(UsdGeom.Cube):
            current_top=float(UsdGeom.BBoxCache(0,[UsdGeom.Tokens.default_]).ComputeWorldBound(floor).ComputeAlignedRange().GetMax()[2])
            parent_matrix=np.asarray(UsdGeom.XformCache(0).GetLocalToWorldTransform(floor.GetParent())).T
            delta=np.linalg.solve(parent_matrix[:3,:3],np.array([0.,0.,desired_floor_top-current_top]))
            translate=next(v for v in UsdGeom.Xformable(floor).GetOrderedXformOps() if v.GetOpType()==UsdGeom.XformOp.TypeTranslate)
            translate.Set(Gf.Vec3d(*(np.asarray(translate.Get())+delta)))
            assert floor.HasAPI(UsdPhysics.CollisionAPI)
            UsdPhysics.CollisionAPI(floor).CreateCollisionEnabledAttr(True)
    a.output.mkdir(parents=True,exist_ok=True)
    path=a.output/'initial.usdc';stage.SetStartTimeCode(0);stage.SetEndTimeCode(0);stage.GetRootLayer().Export(str(path))
    coordinates_path=a.output/'reference_joint_coordinates.npz'
    np.savez_compressed(coordinates_path,times=times,joint_names=np.asarray(joint_names),joint_positions_rad=np.stack([v for n,v in coordinates],axis=1))
    with np.load(case['motion_path'],allow_pickle=False) as z:
        from scipy.spatial.transform import Rotation
        i=z['g1_link_names'].tolist().index('pelvis');dt=float(times[1]-times[0])
        lin=(z['g1_positions_m'][1,i]-z['g1_positions_m'][0,i])/dt
        qr=Rotation.from_quat(z['g1_quaternions_wxyz'][:2,i][:,[1,2,3,0]]);angular=(qr[1]*qr[0].inv()).as_rotvec()/dt
    metadata={'number':case['number'],'scene':'initial.usdc','robot_path':root,'pelvis_path':pelvis,
              'initial_joint_positions_rad':initial,'source_motion_path':case['motion_path'],'source_sha256':case['motion_sha256'],
              'reference_coordinates':'reference_joint_coordinates.npz','source_actor_paths':case['actor_prim_paths'],
              'fixed_base':a.base_mode=='fixed','base_position_m':list(base_position),'base_quaternion_wxyz':[base_rotation.GetReal(),*base_rotation.GetImaginary()],'root_motion_preserved':False,
              'base_mode':a.base_mode,'base_tracking_validated':False,'runtime_base_pose_commands':False,
              'robot_self_collisions':a.self_collisions=='on','robot_object_collisions':True,'controller_profile':a.controller_profile,
              'initial_base_velocities':np.r_[lin,angular].tolist(),
              'initial_joint_velocities_rad_s':{n:float((v[1]-v[0])/dt) for n,v in coordinates},
              'source_scene_path':str(a.scene/'source_scene.usda'),'source_case_sha256':hashlib.sha256((a.scene/'case.json').read_bytes()).hexdigest(),
              'scene_schema_repairs':schema_repairs,
              'initial_floor_top_m':desired_floor_top,'floor_rule':'Initial physical sole minus0.3mm; no floor movement during episode',
              'hand_mounts':report['mounts'],'object_scene_spec':case['object_scene_spec'],
              'hand_object_constraints':False,'runtime_object_pose_commands':False,
              'source_arrays_unchanged':hashlib.sha256(Path(case['motion_path']).read_bytes()).hexdigest()==case['motion_sha256'],
              'status':'UNVALIDATED_POLICY_ARTICULATION','kinematic_audit':report}
    assert metadata['source_arrays_unchanged']
    (a.output/'policy_scene.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'number':case['number'],'actuated_joints':len(initial),'hand_mounts':len(report['mounts']),'scene':str(path)}),flush=True)
if __name__=='__main__':main()
