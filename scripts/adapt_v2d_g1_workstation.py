"""Explicit scene-only workstation placement variant for a G1 policy task.

Translate the desk and/or source object, preserving CAD, physical parameters,
robot and all archived motion. Explicit separate object placement can bring a
task to the desk front without placing the desk beneath the starting hands.
No runtime support or robot command is added. Bounds are not collision proof.
"""
import argparse
import hashlib
import json
from pathlib import Path
try:
    from .v2d_laptop_reference import (LAPTOP_USE_IDS,REFERENCE_QUERY_ID,REFERENCE_INPUT_SCENE_SHA256,verify_reference_inputs)
except ImportError:
    from v2d_laptop_reference import (LAPTOP_USE_IDS,REFERENCE_QUERY_ID,REFERENCE_INPUT_SCENE_SHA256,verify_reference_inputs)


def adapt(scene,output,offset_y,object_offset_y=None,shared_laptop_family=False,object_yaw_deg=0.):
    import numpy as np
    from pxr import Usd,UsdGeom,Gf
    scene=Path(scene).resolve(strict=True);output=Path(output).resolve()
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    report=json.loads((scene.parent/'build.json').read_text())
    assert digest(scene)==report['output_scene_sha256']
    if not -.3<=offset_y<=0:raise ValueError('Expected a bounded approach toward G1 in negative world Y')
    if object_offset_y is None:object_offset_y=offset_y
    if not -.3<=object_offset_y<=0:raise ValueError('Expected bounded object placement toward G1')
    if not -180<=object_yaw_deg<=180:raise ValueError('Expected a bounded world-Z yaw variant')
    output.mkdir(parents=True,exist_ok=False)
    stage=Usd.Stage.Open(str(scene));assert stage
    stage=Usd.Stage.Open(stage.Flatten())
    robot=stage.GetPrimAtPath('/World/Robot');assert robot
    # Preserve the entire robot subtree independently of serialized layer order.
    from pxr import Sdf
    robot_layer=Sdf.Layer.CreateAnonymous();assert Sdf.CopySpec(stage.GetRootLayer(),robot.GetPath(),robot_layer,'/Robot')
    robot_before=robot_layer.ExportToString()
    cache=UsdGeom.XformCache();old={}
    deltas={path:Gf.Matrix4d().SetTranslate(Gf.Vec3d(0,dy,0)) for path,dy in
            [('/World/Desk',offset_y),('/World/object',object_offset_y)]}
    world_points=[]
    for name in ('bottom','top'):
        mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/World/object/'+name+'/Geometry'))
        matrix=np.asarray(cache.GetLocalToWorldTransform(mesh.GetPrim()))
        world_points.append(np.asarray(mesh.GetPointsAttr().Get())@matrix[:3,:3]+matrix[3,:3])
    vertices=np.concatenate(world_points);center=(vertices.min(0)+vertices.max(0))/2
    pivot=Gf.Vec3d(float(center[0]),float(center[1]),0.)
    rotation=Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),object_yaw_deg))
    deltas['/World/object']=Gf.Matrix4d().SetTranslate(-pivot)*rotation*Gf.Matrix4d().SetTranslate(pivot)*deltas['/World/object']
    for path in ('/World/Desk','/World/object'):
        prim=stage.GetPrimAtPath(path);assert prim
        xf=UsdGeom.Xformable(prim);old[path]=cache.GetLocalToWorldTransform(prim)
        # Both groups are direct children of the identity /World frame.
        parent=cache.GetLocalToWorldTransform(prim.GetParent())
        assert np.allclose(np.asarray(parent),np.eye(4))
        local=xf.GetLocalTransformation()
        xf.MakeMatrixXform().Set(local*deltas[path])
    cache.Clear()
    for path,matrix in old.items():
        assert np.allclose(np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))),np.asarray(matrix*deltas[path]))
    robot_after=Sdf.Layer.CreateAnonymous();assert Sdf.CopySpec(stage.GetRootLayer(),robot.GetPath(),robot_after,'/Robot')
    assert robot_after.ExportToString()==robot_before
    bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'],False,True)
    bounds={}
    for path in ('/World/Desk','/World/object','/World/Robot'):
        box=bbox.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedBox()
        bounds[path]=[list(box.GetMin()),list(box.GetMax())]
    target=output/'initial.usdc';stage.Export(str(target))
    assert digest(scene)==report['output_scene_sha256']
    report.update(status='SCENE_ONLY_WORKSTATION_VARIANT_NOT_PHYSICALLY_VERIFIED',
        parent_scene=str(scene),parent_scene_sha256=digest(scene),output_scene_sha256=digest(target),
        workstation_offset_world_m=[0,offset_y,0],robot_subtree_unchanged=True,
        object_offset_world_m=[0,object_offset_y,0],
        object_yaw_world_z_deg=object_yaw_deg,object_yaw_pivot_world_xy_m=list(center[:2]),
        object_relative_to_desk_unchanged=offset_y==object_offset_y and object_yaw_deg==0.,static_world_bounds_m=bounds,
        adaptation_rationale='Scene-only approach-distance variant. Geometry, mass, friction, hinge, robot and task thresholds unchanged; physical approach still needs validation.',
        static_bounds_warning='AABBs are placement diagnostics, not a collision or physical-control acceptance.',
        object_translation_m=[report['object_translation_m'][0],report['object_translation_m'][1]+object_offset_y,report['object_translation_m'][2]])
    report['measured_initial_bottom_world_translation_m']=list(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/object/bottom')).ExtractTranslation())
    report['object_translation_m']=report['measured_initial_bottom_world_translation_m']
    report['initial_object_frame_conversion']=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/object/bottom')))[:3,:3].T.tolist()
    parent_binding=scene.parent/'policy_environment_binding.json'
    binding=None
    if parent_binding.exists():
        binding=json.loads(parent_binding.read_text())
        if binding['scene_sha256']!=digest(scene):raise ValueError('Parent shared fixture binding mismatch')
        if binding.get('family')=='use laptop':
            verify_reference_inputs(report)
            if binding['reference_input_scene_sha256']!=REFERENCE_INPUT_SCENE_SHA256:
                raise ValueError('Parent fixture reference is not the approved454 source')
        report['parent_environment_binding_sha256']=digest(parent_binding)
    elif shared_laptop_family:
        verify_reference_inputs(report)
        source_hashes=[v for k,v in report['input_sha256'].items() if Path(k).name=='scene.usdc']
        if len(source_hashes)!=1:raise ValueError('Unambiguous reference source scene required')
        binding={'schema':'v2d_shared_policy_environment.v1','scope':'shared_initial_policy_fixture',
            'reference_clip_id':454,'reference_query_id':REFERENCE_QUERY_ID,'family':'use laptop',
            'allowed_query_ids':list(LAPTOP_USE_IDS),
            'reference_input_scene_sha256':source_hashes[0],
            'captured_query_initial_state_preserved':False,'source_motion_used_as_controller':False}
    if binding is not None:
        binding['scene_sha256']=digest(target)
        (output/'policy_environment_binding.json').write_text(json.dumps(binding,indent=2)+'\n')
        report['environment_binding_sha256']=digest(output/'policy_environment_binding.json')
    (output/'build.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--offset-y',type=float,required=True);p.add_argument('--object-offset-y',type=float)
    p.add_argument('--shared-laptop-family',action='store_true',help='Explicitly declare the shared454 policy fixture for the12 laptop query IDs')
    p.add_argument('--object-yaw-deg',type=float,default=0.,help='Rotate around the actual object XY center, preserving the support footprint for180degrees')
    a=p.parse_args()
    adapt(a.scene,a.output,a.offset_y,a.object_offset_y,a.shared_laptop_family,a.object_yaw_deg)
