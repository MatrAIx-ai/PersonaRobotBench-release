"""Inspect B07 sports USD assets before registering a policy environment.

Static geometry/physics declarations only, not measured contact or acceptance.
All source files are read-only; NTU motion archives are not loaded/exported.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics


def audit(root):
    groups={605:'shoot_at_basket',606:'shoot_at_basket',607:'bounce_ball'};rows=[]
    for number,group in groups.items():
        folder=root/'motion_player/task_models/groups'/group
        scene=folder/'initial.usda';config=folder/'object_success.json';spec=folder/'scene.json'
        before={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [scene,config,spec]}
        stage=Usd.Stage.Open(str(scene));assert stage
        cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True)
        matrix=UsdGeom.XformCache();robot=stage.GetPrimAtPath('/World/Robot')
        joints=[p for p in Usd.PrimRange(robot) if p.IsA(UsdPhysics.RevoluteJoint)]
        bodies=[p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        collision=[p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)]
        anchors=[str(p.GetPath()) for p in Usd.PrimRange(robot) if p.IsA(UsdPhysics.FixedJoint)
            and not UsdPhysics.Joint(p).GetBody0Rel().GetTargets() and UsdPhysics.Joint(p).GetJointEnabledAttr().Get() is not False]
        objects=[]
        for prim in stage.Traverse():
            if str(prim.GetPath()).startswith('/World/Robot/') or not prim.HasAPI(UsdPhysics.RigidBodyAPI):continue
            bound=cache.ComputeWorldBound(prim).ComputeAlignedBox()
            objects.append({'path':str(prim.GetPath()),'kinematic':UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get(),
                'mass_kg':UsdPhysics.MassAPI(prim).GetMassAttr().Get() if prim.HasAPI(UsdPhysics.MassAPI) else None,
                'world_bounds_m':[list(bound.GetMin()),list(bound.GetMax())],
                'world_origin_m':list(matrix.GetLocalToWorldTransform(prim).ExtractTranslation())})
        c=json.loads(config.read_text());ball=next((o for o in objects if 'basketball' in o['path'].lower()),None)
        hand_bounds=[]
        for p in bodies:
            if '_hand' in p.GetName():
                b=cache.ComputeWorldBound(p).ComputeAlignedBox();hand_bounds.append((str(p.GetPath()),np.asarray(b.GetMin()),np.asarray(b.GetMax())))
        distances=[]
        if ball:
            center=np.mean(ball['world_bounds_m'],axis=0);radius=c['ball_radius_m']
            for path,low,high in hand_bounds:
                # AABB distance is a conservative geometry diagnostic, not contact.
                distances.append({'path':path,'ball_surface_to_hand_aabb_lower_bound_m':float(np.linalg.norm(np.maximum(np.maximum(low-center,center-high),0))-radius)})
        after={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [scene,config,spec]};assert before==after
        rows.append({'id':number,'group':group,'source_file_sha256':before,'meters_per_unit':UsdGeom.GetStageMetersPerUnit(stage),
            'up_axis':str(UsdGeom.GetStageUpAxis(stage)),'revolute_joint_count':len(joints),'rigid_robot_body_count':len(bodies),
            'hand_body_count':len(hand_bounds),'world_anchors':anchors,'collision_shape_count':len(collision),
            'disabled_collision_shapes':[str(p.GetPath()) for p in collision if UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False],
            'objects':objects,'nearest_hand_bounds':sorted(distances,key=lambda r:r['ball_surface_to_hand_aabb_lower_bound_m'])[:4],
            'criteria':c,'physics_or_policy_calls':0,'source_modified':False,'policy_environment_accepted':False})
    return {'schema':'b07_sports_static_asset_audit.v1','scope':__doc__,'rows':rows}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();value=audit(a.root)
    with a.output.open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
    print(json.dumps([{k:r[k] for k in ['id','revolute_joint_count','hand_body_count','world_anchors','nearest_hand_bounds']} for r in value['rows']]))
