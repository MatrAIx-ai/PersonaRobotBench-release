"""Authored static object/workstation placement; no trajectory modification."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from v2d_arctic_policy_reference import verify_inputs,declare_binding


def same_authored_value(left,right):
    """Compare typed authored data, including numeric sign bits, without ASCII."""
    import numpy as np
    if type(left) is not type(right):return False
    if isinstance(left,dict):
        return left.keys()==right.keys() and all(same_authored_value(left[k],right[k]) for k in left)
    if isinstance(left,(list,tuple)):
        return len(left)==len(right) and all(same_authored_value(a,b) for a,b in zip(left,right))
    if hasattr(left,'GetReal') and hasattr(left,'GetImaginary'):
        return same_authored_value(left.GetReal(),right.GetReal()) and same_authored_value(left.GetImaginary(),right.GetImaginary())
    a,b=np.asarray(left),np.asarray(right)
    if a.dtype.kind in 'biufc' and b.dtype.kind in 'biufc':
        return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
    return bool(left==right)


def same_layer_content(before,after):
    """All specs, authored fields and child order must survive edit/revert."""
    from pxr import Sdf
    paths=[];other=[]
    before.Traverse(Sdf.Path.absoluteRootPath,paths.append)
    after.Traverse(Sdf.Path.absoluteRootPath,other.append)
    if set(paths)!=set(other):return False
    hidden_properties=set()
    for path in paths:
        a=before.pseudoRoot if path==Sdf.Path.absoluteRootPath else before.GetObjectAtPath(path)
        b=after.pseudoRoot if path==Sdf.Path.absoluteRootPath else after.GetObjectAtPath(path)
        if a is None or b is None:
            # Python does not expose relationship-target specs. Compare only
            # their small owning property; never serialize mesh-bearing prims.
            parent=path.GetParentPath()
            if a is not None or b is not None or not parent.IsPropertyPath():return False
            if parent not in hidden_properties:
                blocks=[]
                for source in (before,after):
                    small=Sdf.Layer.CreateAnonymous();Sdf.CreatePrimInLayer(small,parent.GetPrimPath())
                    if not Sdf.CopySpec(source,parent,small,parent):return False
                    blocks.append(small.ExportToString())
                if blocks[0]!=blocks[1]:return False
                hidden_properties.add(parent)
            continue
        if type(a) is not type(b) or set(a.ListInfoKeys())!=set(b.ListInfoKeys()):return False
        if any(not same_authored_value(a.GetInfo(k),b.GetInfo(k)) for k in a.ListInfoKeys()):return False
        for name in ('nameChildren','properties'):
            if hasattr(a,name) and list(getattr(a,name).keys())!=list(getattr(b,name).keys()):return False
    return True


def translate_world(stage,path,delta,yaw_rad=0.,pivot=None):
    import numpy as np
    from pxr import UsdGeom,Gf
    delta=np.asarray(delta,float)
    if delta.shape!=(3,) or not np.isfinite(delta).all() or not np.isfinite(yaw_rad):raise ValueError('Finite world transform required')
    prim=stage.GetPrimAtPath(path)
    if not prim:raise ValueError('Missing object root')
    cache=UsdGeom.XformCache();world=Gf.Matrix4d(cache.GetLocalToWorldTransform(prim))
    if yaw_rad:
        pivot=np.asarray(pivot,float)
        if pivot.shape!=(3,) or not np.isfinite(pivot).all():raise ValueError('Finite world rotation pivot required')
        before=Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(*map(float,-pivot)))
        turn=Gf.Matrix4d(1).SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),float(np.rad2deg(yaw_rad))))
        after=Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(*map(float,pivot)))
        world=world*before*turn*after
    position=world.ExtractTranslation()+Gf.Vec3d(*map(float,delta));world.SetTranslateOnly(position)
    local=world*cache.GetLocalToWorldTransform(prim.GetParent()).GetInverse()
    UsdGeom.Xformable(prim).MakeMatrixXform().Set(local)
    return list(position)


def stretch_desk_world(stage,delta):
    """Raise a flat desk's top by scaling world Z about its existing foot plane."""
    import numpy as np
    from pxr import Usd,UsdGeom,Gf
    delta=np.asarray(delta,float)
    if delta.shape!=(3,) or not np.isfinite(delta).all() or delta[2]<=0:raise ValueError('Positive finite desk height delta required')
    prim=stage.GetPrimAtPath('/World/Desk')
    if not prim:raise ValueError('Missing desk')
    box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True).ComputeWorldBound(prim).ComputeAlignedBox()
    lo,hi=float(box.GetMin()[2]),float(box.GetMax()[2]);height=hi-lo
    if not np.isfinite(height) or height<=0:raise ValueError('Finite nonzero desk height required')
    factor=(height+float(delta[2]))/height;cache=UsdGeom.XformCache()
    world=cache.GetLocalToWorldTransform(prim)
    before=Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(0,0,-lo))
    scale=Gf.Matrix4d(1).SetScale(Gf.Vec3d(1,1,factor))
    after=Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(float(delta[0]),float(delta[1]),lo))
    world=world*before*scale*after
    UsdGeom.Xformable(prim).MakeMatrixXform().Set(world*cache.GetLocalToWorldTransform(prim.GetParent()).GetInverse())
    return {'factor_z':factor,'original_foot_plane_world_z_m':lo,'original_top_world_z_m':hi,
            'new_top_world_z_m':hi+float(delta[2]),'initial_origin_world_m':list(world.ExtractTranslation()),
            'scope':'Explicit world-Z stretch of the complete static desk, including top thickness; foot plane remains anchored. Not an object/source-motion change.'}


def adapt(scene,output,family,delta,move_desk=False,desk_only=False,yaw_rad=0.,stretch_desk_height=False,*,move_robot=False):
    from pxr import Usd,UsdGeom,Sdf
    import numpy as np
    if move_desk and desk_only:raise ValueError('Choose workstation or desk-only translation')
    if move_robot:
        d=np.asarray(delta,float)
        if (move_desk or desk_only or stretch_desk_height or yaw_rad or d.shape!=(3,)
            or not np.isfinite(d).all() or d[2]!=0 or np.linalg.norm(d[:2])>.15):
            raise ValueError('Independent policy robot/object placement permits only<=150mm common XY translation,with original desk,orientation and floor height')
    if stretch_desk_height and (not move_desk or desk_only or yaw_rad):raise ValueError('Desk height stretch requires --with-desk and zero yaw')
    scene=Path(scene).resolve(strict=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    build=json.loads((scene.parent/'build.json').read_text());verify_inputs(build,family)
    if sha(scene)!=build['output_scene_sha256']:raise ValueError('Unbound input scene')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    stage=Usd.Stage.Open(Usd.Stage.Open(str(scene)).Flatten());layer=stage.GetRootLayer()
    if UsdGeom.GetStageMetersPerUnit(stage)!=1 or UsdGeom.GetStageUpAxis(stage)!='Z':raise ValueError('Meters/Z-up required')
    if move_robot and any(a.GetTimeSamples() for path in ('/World/Robot','/World/object')
                          for p in Usd.PrimRange(stage.GetPrimAtPath(path)) for a in p.GetAttributes()):
        raise ValueError('Policy-only initial placement cannot transform animated source motion')
    before=Sdf.Layer.CreateAnonymous();before.TransferContent(layer)
    saved=Sdf.Layer.CreateAnonymous()
    roots=['/World/Desk'] if desk_only else ['/World/object']+(['/World/Desk'] if move_desk else [])+(['/World/Robot'] if move_robot else [])
    box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True).ComputeWorldBound(stage.GetPrimAtPath('/World/object')).ComputeAlignedBox()
    pivot=list((box.GetMin()+box.GetMax())/2)
    for path in roots:
        if not stage.GetPrimAtPath(path):raise ValueError('Missing workstation root '+path)
        Sdf.CreatePrimInLayer(saved,path)
    paths=[Sdf.Path(root+'.'+name) for root in roots for name in ('xformOpOrder','xformOp:transform')]
    present={str(p):bool(layer.GetPropertyAtPath(p)) for p in paths}
    for p in paths:
        if present[str(p)]:Sdf.CopySpec(layer,p,saved,p)
    height_adapter={}
    def edit(path):
        if path=='/World/Desk' and stretch_desk_height:
            height_adapter.update(stretch_desk_world(stage,delta));return height_adapter['initial_origin_world_m']
        return translate_world(stage,path,delta,yaw_rad,pivot)
    for path in roots:edit(path)
    for p in paths:
        if present[str(p)]:Sdf.CopySpec(saved,p,layer,p)
        else:stage.GetPrimAtPath(p.GetPrimPath()).RemoveProperty(p.name)
    if not same_layer_content(before,layer):raise ValueError('Change beyond initial workstation transforms')
    centers={path:edit(path) for path in roots}
    target=out/'initial.usdc';stage.Export(str(target))
    if sha(scene)!=build['output_scene_sha256']:raise ValueError('Parent scene changed')
    build.update(status='EXPLICIT_WORKSTATION_PLACEMENT_VARIANT_NOT_ACCEPTED' if (move_desk or desk_only) else 'EXPLICIT_OBJECT_PLACEMENT_VARIANT_NOT_ACCEPTED',parent_scene=str(scene),parent_scene_sha256=sha(scene),
        output_scene_sha256=sha(target),object_initial_translation_world_m=[0.,0.,0.] if desk_only else list(map(float,delta)),
        desk_initial_translation_world_m=list(map(float,delta)) if (move_desk or desk_only) else [0.,0.,0.],
        object_initial_origin_world_m=list(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/object')).ExtractTranslation()),
        translated_initial_prim_paths=roots,initial_origins_world_m=centers,
        initial_world_yaw_rotation_rad=float(yaw_rad),initial_world_rotation_pivot_m=pivot,
        only_initial_object_transform_edited=not (move_desk or desk_only or move_robot),only_initial_workstation_transforms_edited=move_desk or desk_only,robot_subtree_unchanged_relative_to_parent=not move_robot,
        placement_adapter_sha256=sha(Path(__file__)),unchanged_properties_proof='All Sdf specs/authored fields/child order compared after edit/revert; numeric values compared bitwise without ASCII conversion',
        source_geometry_points_preserved=True,original_motion_modified=False,source_motion_modified=False,
        captured_query_initial_state_preserved=False,policy_binding_status='EXPLICIT_SOURCE_BOUND_SCENE_VARIANT_NOT_ACCEPTED')
    if move_robot:
        build.update(status='EXPLICIT_INDEPENDENT_POLICY_ROBOT_OBJECT_INITIAL_PLACEMENT_NOT_ACCEPTED',
            robot_initial_translation_world_m=list(map(float,delta)),only_initial_robot_and_object_world_placements_edited=True,
            robot_home_joints_and_physical_properties_unchanged=True,
            source_motion_replay_compatibility='NOT_EVALUATED;independent policy-fixture placement only,never a source trajectory/frame adapter')
    if stretch_desk_height:
        build.update(status='FLOOR_ANCHORED_DESK_HEIGHT_VARIANT_NOT_ACCEPTED',desk_height_adapter=height_adapter,desk_initial_translation_world_m=None)
    (out/'build.json').write_text(json.dumps(build,indent=2)+'\n')
    binding=declare_binding(target,family)
    (out/'articulated_policy_environment_binding.json').write_text(json.dumps(binding,indent=2)+'\n')
    return build


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--family',choices=('laptop','ketchup','capsulemachine','box'),required=True)
    p.add_argument('--delta',nargs=3,type=float,required=True)
    p.add_argument('--yaw-rad',type=float,default=0.,help='Initial world-Z rotation about the complete object bounding-box center; not a trajectory edit')
    p.add_argument('--stretch-desk-height',action='store_true',help='With --with-desk and positive delta Z: stretch the complete flat desk vertically about its existing foot plane instead of floating the whole desk')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--with-desk',action='store_true',help='Translate the existing desk with the object, preserving their relative support geometry')
    mode.add_argument('--desk-only',action='store_true',help='Translate only the existing desk; retain object and robot initialization')
    mode.add_argument('--with-robot',action='store_true',help='Explicit independent policy fixture only:translate robot+object initialXY together,<=150mm,desk/joints/physics unchanged. Not source-motion replay;source player defaults untouched.')
    a=p.parse_args();r=adapt(a.scene,a.output,a.family,a.delta,a.with_desk,a.desk_only,a.yaw_rad,a.stretch_desk_height,move_robot=a.with_robot)
    print(json.dumps({'status':r['status'],'scene_sha256':r['output_scene_sha256'],'translated_prims':r['translated_initial_prim_paths'],
        'object_delta_m':r['object_initial_translation_world_m'],'desk_delta_m':r['desk_initial_translation_world_m']}))
