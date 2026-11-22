"""Export released head/torso surface vertices in measured rigid-parent frames.

CPU asset metrology only. No human eye/mouth/temple annotation is inferred.
These surfaces support subsequent explicit authored landmark calibration.
"""
import argparse
import hashlib
import json
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics, Gf


def export(stage_path):
    stage = Usd.Stage.Open(str(stage_path))
    if not stage:
        raise ValueError('missing released stage')
    cache = UsdGeom.XformCache()
    rows = []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        name = prim.GetName()
        if not (name.startswith('head_link') or name == 'torso_link'):
            continue
        body = prim
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body:
            raise ValueError('mesh lacks measured rigid parent')
        mesh = UsdGeom.Mesh(prim)
        matrix = cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse()
        points = [list(matrix.Transform(Gf.Vec3d(*x))) for x in mesh.GetPointsAttr().Get()]
        rows.append(dict(path=str(prim.GetPath()), rigid_parent=body.GetName(),
                         points_in_rigid_parent_m=points,
                         face_counts=list(mesh.GetFaceVertexCountsAttr().Get()),
                         face_indices=list(mesh.GetFaceVertexIndicesAttr().Get()),
                         collision_enabled=prim.HasAPI(UsdPhysics.CollisionAPI),
                         anatomical_status='SURFACE_ONLY_NO_HUMAN_FACE_FEATURE_LABEL'))
    if not any('head_link' in x['path'] for x in rows):
        raise ValueError('head surface missing')
    return dict(stage=str(stage_path),stage_sha256=hashlib.sha256(Path(stage_path).read_bytes()).hexdigest(),
                scope='Released mesh geometry in actual rigid parent coordinates; transform using measured parent pose. No source query fitting or anatomical feature inference.', meshes=rows)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=export(a.stage);a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f:json.dump(result,f,allow_nan=False)
    print([(x['path'],len(x['points_in_rigid_parent_m'])) for x in result['meshes']])
