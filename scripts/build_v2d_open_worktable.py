"""Explicit scene-only open worktable variant; archived motion is never loaded.

Replace the static desk, including its collision geometry, with a thin tabletop
and four open legs. Native object/robot geometry and physics stay unchanged.
This creates an unaccepted engineering variant; no policy default is changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
try:
    from .translate_v2d_policy_object import same_layer_content
    from .v2d_arctic_policy_reference import verify_inputs,declare_binding
except ImportError:
    from translate_v2d_policy_object import same_layer_content
    from v2d_arctic_policy_reference import verify_inputs,declare_binding


def build(scene,output,family,near_y,thickness=.025,*,near_extension_limit=0.):
    from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Sdf,Gf
    scene=Path(scene).resolve(strict=True);out=Path(output).resolve()
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    metadata=json.loads((scene.parent/'build.json').read_text())
    verify_inputs(metadata,family)
    if sha(scene)!=metadata['output_scene_sha256']:raise ValueError('Parent fingerprint differs')
    if not np.isfinite([near_y,thickness,near_extension_limit]).all() or not .015<=thickness<=.05 or not 0<=near_extension_limit<=.15:raise ValueError('Finite near edge,15–50 mm top and explicit0–150mm extension allowance required')
    stage=Usd.Stage.Open(Usd.Stage.Open(str(scene)).Flatten())
    if UsdGeom.GetStageMetersPerUnit(stage)!=1 or UsdGeom.GetStageUpAxis(stage)!='Z':raise ValueError('Meters/Z-up required')
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True)
    old=stage.GetPrimAtPath('/World/Desk')
    if not old:raise ValueError('Missing static desk')
    if any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in Usd.PrimRange(old)):raise ValueError('Desk must be static')
    contact_source=stage.GetPrimAtPath('/World/Desk/Model/Collision_00')
    if not contact_source:
        contact_source=next((p for p in Usd.PrimRange(old) if p.HasAPI(UsdPhysics.CollisionAPI)),None)
    material=None;material_path=None;material_copy=Sdf.Layer.CreateAnonymous();contact_properties=[];contact_schemas=[];material_parents=[]
    if contact_source:
        material,_=UsdShade.MaterialBindingAPI(contact_source).ComputeBoundMaterial('physics')
        if material:
            material_path=material.GetPath()
            if material_path.HasPrefix('/World/Desk'):
                parent=material_path.GetParentPath()
                while parent.HasPrefix('/World/Desk'):
                    material_parents.append((str(parent),stage.GetPrimAtPath(parent).GetTypeName() or 'Scope'));parent=parent.GetParentPath()
                Sdf.CreatePrimInLayer(material_copy,material_path.GetParentPath())
                if not Sdf.CopySpec(stage.GetRootLayer(),material_path,material_copy,material_path):raise ValueError('Cannot preserve desk physics material')
        contact_properties=[(a.GetName(),a.GetTypeName(),a.Get()) for a in contact_source.GetAttributes()
                            if a.GetName().startswith('physxCollision:') and a.HasAuthoredValueOpinion()]
        schemas=contact_source.GetMetadata('apiSchemas')
        contact_schemas=[s for s in schemas.GetAppliedItems() if s=='PhysxCollisionAPI'] if schemas else []
    b=cache.ComputeWorldBound(old).ComputeAlignedBox();lo=np.asarray(b.GetMin());hi=np.asarray(b.GetMax())
    if not near_y<hi[1]-.3 or (near_y<=lo[1] and (near_extension_limit==0 or lo[1]-near_y>near_extension_limit+1e-9)):
        raise ValueError('Near edge must stay inside desk or explicit extension allowance,with >=0.3m depth')
    top=float(hi[2]);floor=0.;width=float(hi[0]-lo[0]);depth=float(hi[1]-near_y)
    if top-thickness<=floor+.1:raise ValueError('Insufficient leg clearance')
    before=Sdf.Layer.CreateAnonymous();before.TransferContent(stage.GetRootLayer())
    stage.RemovePrim('/World/Desk');UsdGeom.Xform.Define(stage,'/World/Desk');UsdGeom.Xform.Define(stage,'/World/Desk/Model')
    if material_path and material_path.HasPrefix('/World/Desk'):
        for path,type_name in reversed(material_parents):
            parent=stage.GetPrimAtPath(path)
            if not parent or not parent.IsDefined():stage.DefinePrim(path,type_name)
        if not Sdf.CopySpec(material_copy,material_path,stage.GetRootLayer(),material_path):raise ValueError('Cannot restore desk physics material')
    preserved_material=UsdShade.Material(stage.GetPrimAtPath(material_path)) if material_path else None
    if preserved_material and not preserved_material.GetPrim().IsDefined():raise ValueError('Restored desk material must be fully defined')
    def cube(name,center,size,color):
        # The runner derives load-bearing surface polygons from mesh points.
        item=UsdGeom.Mesh.Define(stage,'/World/Desk/Model/'+name)
        item.CreatePointsAttr([Gf.Vec3f(*v) for v in [(-.5,-.5,-.5),(.5,-.5,-.5),(.5,.5,-.5),(-.5,.5,-.5),(-.5,-.5,.5),(.5,-.5,.5),(.5,.5,.5),(-.5,.5,.5)]])
        item.CreateFaceVertexCountsAttr([4]*6)
        item.CreateFaceVertexIndicesAttr([0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
        item.CreateSubdivisionSchemeAttr('none');item.CreateExtentAttr([Gf.Vec3f(-.5),Gf.Vec3f(.5)])
        item.AddTranslateOp().Set(Gf.Vec3d(*map(float,center)))
        item.AddScaleOp().Set(Gf.Vec3d(*map(float,size)))
        item.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdPhysics.CollisionAPI.Apply(item.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(item.GetPrim()).CreateApproximationAttr('convexHull')
        if preserved_material:UsdShade.MaterialBindingAPI.Apply(item.GetPrim()).Bind(preserved_material,materialPurpose='physics')
        for schema in contact_schemas:item.GetPrim().AddAppliedSchema(schema)
        for key,type_name,value in contact_properties:item.GetPrim().CreateAttribute(key,type_name,custom=False).Set(value)
    # Existing runner identifies the load-bearing tabletop by this prim path.
    cube('Collision_00',[(lo[0]+hi[0])/2,(near_y+hi[1])/2,top-thickness/2],[width,depth,thickness],[.62,.66,.70])
    leg=.045;height=top-thickness-floor;inset=.065
    for ix,x in enumerate([lo[0]+inset,hi[0]-inset]):
        for iy,y in enumerate([near_y+inset,hi[1]-inset]):cube(f'Leg{ix}{iy}',[x,y,floor+height/2],[leg,leg,height],[.25,.28,.31])
    # Remove only the intentionally replaced desk from both temporary layers.
    # Every remaining authored field, geometry array and relationship must match.
    check=Usd.Stage.Open(before);check.RemovePrim('/World/Desk')
    after=Sdf.Layer.CreateAnonymous();after.TransferContent(stage.GetRootLayer());check_after=Usd.Stage.Open(after);check_after.RemovePrim('/World/Desk')
    if not same_layer_content(before,after):raise ValueError('Undeclared change outside desk')
    out.mkdir(parents=True,exist_ok=False);target=out/'initial.usdc';stage.Export(str(target))
    if sha(scene)!=metadata['output_scene_sha256']:raise ValueError('Parent changed')
    metadata.update(status='EXPLICIT_OPEN_WORKTABLE_VARIANT_NOT_ACCEPTED',parent_scene=str(scene),parent_scene_sha256=sha(scene),output_scene_sha256=sha(target),
        worktable_adapter={'scope':__doc__,'near_y_m':float(near_y),'near_extension_limit_m':float(near_extension_limit),'actual_near_extension_m':max(0.,float(lo[1]-near_y)),'top_z_m':top,'top_thickness_m':float(thickness),'four_static_colliding_legs':True,'visible_collision_geometry_identical':True,'outside_desk_authored_fields_verified_identical':True,'original_desk_preserved_in_parent':True,
            'physics_material_preserved_from':str(material_path) if material_path else None,
            'authored_contact_properties_preserved':{key:value for key,_,value in contact_properties}},
        scene_adapter_sha256=sha(Path(__file__)),original_motion_modified=False)
    (out/'build.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (out/'articulated_policy_environment_binding.json').write_text(json.dumps(declare_binding(target,family),indent=2)+'\n')
    (out/'scene_adapter_snapshot.py').write_bytes(Path(__file__).read_bytes())
    return metadata


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--family',required=True);p.add_argument('--near-y',type=float,required=True);p.add_argument('--thickness',type=float,default=.025)
    p.add_argument('--near-extension-limit',type=float,default=0.,help='Explicit scene-only allowance to extend tabletop toward robot,meters; requires fresh collision/init/physical validation')
    a=p.parse_args();r=build(a.scene,a.output,a.family,a.near_y,a.thickness,near_extension_limit=a.near_extension_limit)
    print(json.dumps({'status':r['status'],'scene_sha256':r['output_scene_sha256'],'adapter':r['worktable_adapter']}))
