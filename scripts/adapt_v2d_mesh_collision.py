"""Explicit scene-only collision-cooking variant; native visuals/mass unchanged.

The initial G1 prototype used one convex hull per object part, which bridges
concave openings. The native ARCTIC replay packager uses convex decomposition.
Keep both variants; this adapter is not a physical acceptance certificate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def adapt(scene,output,approximation='convexDecomposition',tight_decomposition=False):
    from pxr import Usd,UsdGeom,UsdPhysics,Sdf
    scene=Path(scene).resolve(strict=True);out=Path(output).resolve()
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    build=json.loads((scene.parent/'build.json').read_text());assert sha(scene)==build['output_scene_sha256']
    if approximation not in ('convexHull','convexDecomposition'):raise ValueError('Unsupported collision variant')
    out.mkdir(parents=True,exist_ok=False);stage=Usd.Stage.Open(Usd.Stage.Open(str(scene)).Flatten())
    layer=Sdf.Layer.CreateAnonymous();assert Sdf.CopySpec(stage.GetRootLayer(),'/World/Robot',layer,'/Robot');robot=layer.ExportToString()
    mass_signature=lambda:[(str(p.GetPath()),[(n,str(p.GetAttribute(n).Get())) for n in UsdPhysics.MassAPI.GetSchemaAttributeNames(False)])
                           for p in stage.Traverse() if p.HasAPI(UsdPhysics.MassAPI)]
    before=mass_signature();changes=[]
    for part in ('bottom','top'):
        mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/World/object/'+part+'/Geometry'));assert mesh
        arrays=[np.array(a.Get()) for a in (mesh.GetPointsAttr(),mesh.GetFaceVertexCountsAttr(),mesh.GetFaceVertexIndicesAttr())]
        api=UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim());old=api.GetApproximationAttr().Get();api.CreateApproximationAttr(approximation)
        if tight_decomposition:
            if approximation!='convexDecomposition':raise ValueError('Tight cooking requires convex decomposition')
            prim=mesh.GetPrim();prim.AddAppliedSchema('PhysxConvexDecompositionCollisionAPI')
            for name,kind,value in [('shrinkWrap',Sdf.ValueTypeNames.Bool,True),('errorPercentage',Sdf.ValueTypeNames.Float,1.),
                                    ('maxConvexHulls',Sdf.ValueTypeNames.Int,64),('hullVertexLimit',Sdf.ValueTypeNames.Int,64),
                                    ('voxelResolution',Sdf.ValueTypeNames.Int,1000000)]:
                prim.CreateAttribute('physxConvexDecompositionCollision:'+name,kind).Set(value)
        assert all(np.array_equal(a,b.Get()) for a,b in zip(arrays,(mesh.GetPointsAttr(),mesh.GetFaceVertexCountsAttr(),mesh.GetFaceVertexIndicesAttr())))
        changes.append({'path':str(mesh.GetPath()),'old':old,'new':approximation})
    assert before==mass_signature()
    layer=Sdf.Layer.CreateAnonymous();assert Sdf.CopySpec(stage.GetRootLayer(),'/World/Robot',layer,'/Robot');assert robot==layer.ExportToString()
    target=out/'initial.usdc';stage.Export(str(target));assert sha(scene)==build['output_scene_sha256']
    build.update(status='EXPLICIT_COLLISION_COOKING_VARIANT_NOT_PHYSICALLY_ACCEPTED',parent_scene=str(scene),parent_scene_sha256=sha(scene),
                 output_scene_sha256=sha(target),collision_approximation=approximation,collision_cooking_changes=changes,
                 source_geometry_points_preserved=True,robot_subtree_unchanged=True,mass_inertia_materials_unchanged=True,
                 original_motion_modified=False,policy_binding_status='NOT_REGISTERED_AUXILIARY_VARIANT_ONLY')
    build['tight_decomposition']=tight_decomposition
    if tight_decomposition:
        build['decomposition_settings']={'shrinkWrap':True,'errorPercentage':1.,'maxConvexHulls':64,'hullVertexLimit':64,'voxelResolution':1000000}
        build['decomposition_settings_source']='https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/schemas/physxschema.html'
    (out/'build.json').write_text(json.dumps(build,indent=2)+'\n');return build


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--approximation',choices=('convexHull','convexDecomposition'),default='convexDecomposition')
    p.add_argument('--tight-decomposition',action='store_true',help='Project cooked hulls onto the mesh and use explicit1percent/1Mvoxel cooking, not a relaxed score tolerance')
    a=p.parse_args();d=adapt(a.scene,a.output,a.approximation,a.tight_decomposition);print(json.dumps({'status':d['status'],'changes':d['collision_cooking_changes']}))
