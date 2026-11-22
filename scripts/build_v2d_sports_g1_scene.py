"""New mobile-G1 sports policy initialization; never NTU motion replay.

Uses static vendor robot/sports assets only. IK authors the initial hand pose,
not a human trajectory. Original motion, time arrays and templates are untouched.
"""
import argparse
import hashlib
import json
from pathlib import Path


def configure_policy_camera(stage):
    """Mount a benchmark virtual wide-angle RGB sensor in front of the head."""
    import numpy as np
    from pxr import Usd,UsdGeom,Gf
    robot=stage.GetPrimAtPath('/World/Robot');cache=UsdGeom.XformCache()
    heads=[p for p in Usd.PrimRange(robot,Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh) and '/visuals/head_link/' in str(p.GetPath())];assert heads
    bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True)
    boxes=[bounds.ComputeWorldBound(p).ComputeAlignedBox() for p in heads]
    low=np.min([list(x.GetMin()) for x in boxes],axis=0);high=np.max([list(x.GetMax()) for x in boxes],axis=0)
    root=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Robot/pelvis'))).T
    forward=root[:2,0];forward=forward/np.linalg.norm(forward)
    midpoint=(low+high)/2;eye_xy=midpoint[:2]+forward*(np.sum(abs(forward)*(high-low)[:2]/2)+.025)
    eye=Gf.Vec3d(float(eye_xy[0]),float(eye_xy[1]),float(high[2]-.03))
    camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Robot/torso_link/PolicyCamera'));assert camera
    cache=UsdGeom.XformCache();parent=cache.GetLocalToWorldTransform(camera.GetPrim().GetParent())
    world=Gf.Matrix4d().SetLookAt(eye,eye+Gf.Vec3d(float(forward[0]*2.3),float(forward[1]*2.3),0.),Gf.Vec3d(0,0,1)).GetInverse()
    UsdGeom.Xformable(camera).MakeMatrixXform().Set(world*parent.GetInverse())
    camera.CreateFocalLengthAttr(10.);camera.CreateHorizontalApertureAttr(36.);camera.CreateVerticalApertureAttr(27.)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100.))
    return {'origin':'Benchmark virtual head-front RGB mount; not identified hardware camera calibration',
        'initial_eye_world_m':list(eye),'focal_length_mm':10.,'horizontal_aperture_mm':36.,'vertical_aperture_mm':27.,
        'vertical_field_of_view_deg':float(np.rad2deg(2*np.arctan(27/20))), 'near_far_m':[.01,100.]}


def align_goal_to_robot(stage,config):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import UsdGeom,Gf
    if config['task_group']!='shoot_at_basket':return None
    cache=UsdGeom.XformCache();goal=stage.GetPrimAtPath('/World/Supports/basketball_goal');assert goal
    rims=[stage.GetPrimAtPath(f'/World/Supports/basketball_goal/Rim{i}') for i in range(32)];assert all(rims)
    old_center=np.mean([list(cache.GetLocalToWorldTransform(p).ExtractTranslation()) for p in rims],axis=0)
    if not np.allclose(old_center,config['hoop_center_m'],atol=1e-6,rtol=0):raise ValueError('Criterion does not match actual rim geometry')
    root=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Robot/pelvis'))).T
    forward=root[:2,0];forward/=np.linalg.norm(forward);desired=np.r_[root[:2,3]+2.3*forward,3.05]
    old=np.asarray(cache.GetLocalToWorldTransform(goal)).T;heading=np.arctan2(old[1,0],old[0,0])
    delta=np.eye(4);delta[:3,:3]=Rotation.from_euler('z',np.arctan2(forward[1],forward[0])-heading).as_matrix()
    delta[:3,3]=desired-delta[:3,:3]@old_center
    parent=np.asarray(cache.GetLocalToWorldTransform(goal.GetParent())).T
    UsdGeom.Xformable(goal).MakeMatrixXform().Set(Gf.Matrix4d((np.linalg.inv(parent)@delta@old).T.tolist()))
    config['hoop_center_m']=desired.tolist();new=UsdGeom.XformCache()
    actual=np.mean([list(new.GetLocalToWorldTransform(p).ExtractTranslation()) for p in rims],axis=0)
    assert np.allclose(actual,desired,atol=1e-6,rtol=0)
    return {'actual_hoop_center_m':actual.tolist(),'height_m':3.05,'forward_distance_from_robot_m':2.3,
            'origin':'Static goal frame aligned to G1 local+X forward; standard height and2.3m horizontal distance retained.'}


def configure_overview_camera(stage):
    """Fit complete robot/workstation/goal inside the replay frame below its HUD."""
    import itertools
    import numpy as np
    from pxr import Usd,UsdGeom,Gf
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True)
    paths=['/World/Robot']
    for path in ('/World/Objects/basketball','/World/object','/World/Desk','/World/Supports/basketball_goal'):
        if stage.GetPrimAtPath(path):paths.append(path)
    boxes=[cache.ComputeWorldBound(stage.GetPrimAtPath(p)).ComputeAlignedBox() for p in paths]
    low=np.min([list(x.GetMin()) for x in boxes],axis=0);high=np.max([list(x.GetMax()) for x in boxes],axis=0)
    target=(low+high)/2;corners=np.array(list(itertools.product(*zip(low,high))))
    root=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Robot/pelvis'))).T
    forward=root[:3,0].copy();forward[2]=0.;forward/=np.linalg.norm(forward);right=np.cross(forward,[0,0,1.])
    direction=3.2*right+1.8*forward+np.array([0.,0.,1.]);direction/=np.linalg.norm(direction)
    unit=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(target+direction)),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse()
    rotation=np.asarray(unit).T[:3,:3];local=(corners-target)@rotation;focal=22.;horizontal=36.;vertical=27.
    distance=max(float(np.max(local[:,2]+abs(local[:,0])/(horizontal/(2*focal)*.90))),
                 float(np.max(local[:,2]+abs(local[:,1])/(vertical/(2*focal)*.82))))+.15
    eye=target+direction*distance;world=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse()
    camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/Cameras/Overview'));assert camera
    parent=UsdGeom.XformCache().GetLocalToWorldTransform(camera.GetPrim().GetParent())
    UsdGeom.Xformable(camera).MakeMatrixXform().Set(world*parent.GetInverse())
    camera.CreateFocalLengthAttr(focal);camera.CreateHorizontalApertureAttr(horizontal);camera.CreateVerticalApertureAttr(vertical)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100.))
    return {'scope':'Replay view only; complete robot/ball/goal bounds fit below the status HUD',
            'eye_world_m':eye.tolist(),'target_world_m':target.tolist(),'bounds_m':[low.tolist(),high.tolist()],
            'focal_length_native_usd_units':focal,'horizontal_aperture_native_usd_units':horizontal,'vertical_aperture_native_usd_units':vertical}


def build(fixture, sports, criteria, output, *, center=(0.,-.36,1.05), palm_extra=.018):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import Usd,UsdGeom,UsdPhysics,Gf,Sdf
    try:from .interaction_geometry import joint_graph,palm_ik,forward_kinematics,author_pose
    except ImportError:from interaction_geometry import joint_graph,palm_ik,forward_kinematics,author_pose
    fixture,sports,criteria=[Path(x).resolve(strict=True) for x in (fixture,sports,criteria)]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    hashes={str(p):sha(p) for p in (fixture,sports,criteria)}
    source=Usd.Stage.Open(str(sports));stage=Usd.Stage.Open(Usd.Stage.Open(str(fixture)).Flatten())
    assert UsdGeom.GetStageMetersPerUnit(source)==UsdGeom.GetStageMetersPerUnit(stage)==1
    assert UsdGeom.GetStageUpAxis(source)==UsdGeom.GetStageUpAxis(stage)=='Z'
    config=json.loads(criteria.read_text());assert config['task_group'] in ('shoot_at_basket','bounce_ball')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    for path in ('/World/Desk','/World/object','/World/Objects','/World/Supports'):
        if stage.GetPrimAtPath(path):stage.RemovePrim(path)
    flat=source.Flatten()
    for path in ('/World/Objects','/World/Friction','/World/BallMaterial'):
        assert source.GetPrimAtPath(path),path
        assert Sdf.CopySpec(flat,path,stage.GetRootLayer(),path)
    # Remove the equipment stand entirely: initialization must be supported by
    # physical hands, with no hidden prop or support underneath the ball.
    if config['task_group']=='shoot_at_basket':
        UsdGeom.Xform.Define(stage,'/World/Supports')
        path='/World/Supports/basketball_goal';assert Sdf.CopySpec(flat,path,stage.GetRootLayer(),path)
        goal=stage.GetPrimAtPath(path);old=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(goal)).T
        turn=np.eye(4);turn[:3,:3]=Rotation.from_euler('z',np.pi/2).as_matrix()
        UsdGeom.Xformable(goal).MakeMatrixXform().Set(Gf.Matrix4d((turn@old).T.tolist()))
        config['hoop_center_m']=(turn[:3,:3]@np.asarray(config['hoop_center_m'])).tolist()
        assert abs(config['hoop_center_m'][2]-3.05)<1e-9
    robot=stage.GetPrimAtPath('/World/Robot');assert robot
    assert not any(p.IsA(UsdPhysics.FixedJoint) and not UsdPhysics.Joint(p).GetBody0Rel().GetTargets() for p in Usd.PrimRange(robot))
    joints=[p for p in Usd.PrimRange(robot) if p.IsA(UsdPhysics.RevoluteJoint)];assert len(joints)==43
    root,graph=joint_graph(stage);q={p.GetName():float(np.deg2rad(UsdPhysics.DriveAPI.Get(p,'angular').GetTargetPositionAttr().Get() or 0.)) for p in joints}
    ball=stage.GetPrimAtPath('/World/Objects/basketball');sphere=UsdGeom.Sphere(stage.GetPrimAtPath('/World/Objects/basketball/Ball'))
    radius=float(sphere.GetRadiusAttr().Get());assert radius==config['ball_radius_m']==.105
    mass=float(UsdPhysics.MassAPI(ball).GetMassAttr().Get());assert abs(mass-.6)<1e-6
    UsdGeom.Xformable(ball).MakeMatrixXform().Set(Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(*map(float,center))))
    assert UsdPhysics.RigidBodyAPI(ball).GetKinematicEnabledAttr().Get() is not True
    # Retain the physical robot limits. A separate planner copy selects the
    # outward shoulder branch already tested in the independent G1 controls.
    planning=Usd.Stage.Open(stage.Flatten());planning.SetEditTarget(planning.GetSessionLayer())
    for p in Usd.PrimRange(planning.GetPrimAtPath('/World/Robot')):
        if p.GetName()=='left_shoulder_roll_joint':UsdPhysics.RevoluteJoint(p).CreateLowerLimitAttr(2.)
        if p.GetName()=='right_shoulder_roll_joint':UsdPhysics.RevoluteJoint(p).CreateUpperLimitAttr(-2.)
    orientation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    errors={};center=np.asarray(center,float)
    for side,sign in (('left',-1),('right',1)):
        target=center+np.array([sign*(radius+palm_extra),-.07,0.])
        q,error=palm_ik(planning,q,side,target,orientation,graph_data=(root,graph));errors[side]=error
        if error['position_m']>.01 or error['rotation_rad']>.08:raise ValueError('Initial hand IK failed: '+str(errors))
        for finger in ('index','middle'):
            for part in (0,1):q[f'{side}_hand_{finger}_{part}_joint']=sign*.45
        q[f'{side}_hand_thumb_0_joint']=0.
        for part in (1,2):q[f'{side}_hand_thumb_{part}_joint']=-sign*.8
    for p in joints:
        value=q[p.GetName()];limits=np.deg2rad([UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get(),UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get()])
        if not limits[0]-1e-6<=value<=limits[1]+1e-6:raise ValueError('Initial target outside original physical range')
        UsdPhysics.DriveAPI.Get(p,'angular').CreateTargetPositionAttr(float(np.rad2deg(value)))
        p.CreateAttribute('state:angular:physics:position',Sdf.ValueTypeNames.Float).Set(float(np.rad2deg(value)))
    author_pose(stage,forward_kinematics(root,graph,q))
    # Keep all inherited collisions enabled; source template collision/contact
    # materials are retained, including the standard ball and full-height goal.
    collisions=[p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert collisions and not any(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False for p in collisions)
    goal_bodies=[p for p in stage.Traverse() if str(p.GetPath()).startswith('/World/Supports/') and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    assert all(UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get() for p in goal_bodies)
    camera=stage.GetPrimAtPath('/World/Cameras/Overview')
    if camera:
        view=Gf.Matrix4d().SetLookAt(Gf.Vec3d(3.,1.8,2.5),Gf.Vec3d(0.,-1.,1.4),Gf.Vec3d(0,0,1)).GetInverse()
        UsdGeom.Xformable(camera).MakeMatrixXform().Set(view)
    goal_alignment=align_goal_to_robot(stage,config)
    policy_camera=configure_policy_camera(stage)
    target=out/'initial.usdc';stage.Export(str(target));assert all(sha(Path(p))==h for p,h in hashes.items())
    (out/'object_success.json').write_text(json.dumps(config,indent=2)+'\n')
    report={'schema':'b07_mobile_g1_sports_scene.v1','status':'BUILT_NOT_PHYSICALLY_ACCEPTED','input_sha256':hashes,
        'output_scene_sha256':sha(target),'criteria_sha256':sha(out/'object_success.json'),'task_group':config['task_group'],
        'ball_radius_m':radius,'ball_mass_kg':mass,'initial_ball_center_m':center.tolist(),'palm_extra_m':palm_extra,'ik_errors':errors,
        'joint_count':43,'initial_robot_joint_targets_rad':q,'mobile_unanchored_base':True,'collision_enabled_count':len(collisions),
        'equipment_stand_removed':True,'hand_object_constraints':0,'source_motion_loaded':False,'source_motion_modified':False,
        'initial_pose_origin':'Benchmark-authored IK initialization only; not NTU source motion or a derived human replay',
        'policy_acceptance':False,'source_persona_acceptance':False,'policy_camera':policy_camera,'goal_alignment':goal_alignment}
    (out/'build.json').write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('fixture','sports','criteria','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--palm-extra',type=float,default=.018)
    a=p.parse_args();r=build(a.fixture,a.sports,a.criteria,a.output,palm_extra=a.palm_extra)
    print(json.dumps({k:r[k] for k in ('status','joint_count','ball_radius_m','ball_mass_kg','ik_errors')}))
