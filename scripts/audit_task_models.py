"""Independent CPU composition, physical inventory and initial collision audit."""
import hashlib
import json
from pathlib import Path

import fcl
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation
from robot_collision_planner import convex_geometry

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'motion_player/task_models'


def collider(stage, prim, cache):
    matrix=np.asarray(cache.GetLocalToWorldTransform(prim)).T
    scale=np.linalg.norm(matrix[:3,:3],axis=0);rot=matrix[:3,:3]/scale
    if prim.IsA(UsdGeom.Cube):
        geometry=fcl.Box(*(float(UsdGeom.Cube(prim).GetSizeAttr().Get())*scale))
    elif prim.IsA(UsdGeom.Sphere) and np.ptp(scale)<1e-8:
        geometry=fcl.Sphere(float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())*scale[0])
    elif prim.IsA(UsdGeom.Cylinder):
        shape=UsdGeom.Cylinder(prim);axis={'X':0,'Y':1,'Z':2}[str(shape.GetAxisAttr().Get())]
        geometry=fcl.Cylinder(float(shape.GetRadiusAttr().Get())*max(np.delete(scale,axis)),float(shape.GetHeightAttr().Get())*scale[axis])
        if axis==0:rot=rot@Rotation.from_euler('y',np.pi/2).as_matrix()
        elif axis==1:rot=rot@Rotation.from_euler('x',-np.pi/2).as_matrix()
    elif prim.IsA(UsdGeom.Mesh):
        points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),float)*scale
        geometry=convex_geometry(points)
    else:
        raise ValueError('Unsupported collision geometry: '+str(prim.GetPath()))
    return fcl.CollisionObject(geometry,fcl.Transform(rot,matrix[:3,3]))


def owner(prim):
    current=prim
    while current and str(current.GetPath())!='/':
        if current.HasAPI(UsdPhysics.RigidBodyAPI):return str(current.GetPath())
        current=current.GetParent()
    return str(prim.GetPath())


def audit_group(group):
    folder=ROOT/group['scene'];spec=json.loads((folder/'scene.json').read_text())
    stage=Usd.Stage.Open(str(folder/'initial.usda'));assert stage
    errors=[str(e) for e in stage.GetCompositionErrors()]
    assert not errors,errors
    assert UsdGeom.GetStageUpAxis(stage)=='Z' and UsdGeom.GetStageMetersPerUnit(stage)==1
    assert len(spec['objects'])==group['object_count']
    for item in spec['objects'].values():
        prim=stage.GetPrimAtPath(item['path']);assert prim and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
        assert UsdPhysics.MassAPI(prim).GetMassAttr().Get()>0
        assert any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim))
    bonds={frozenset('/World/Objects/'+name for name in b['objects']) for b in spec['material_bonds']}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):continue
        paths=[str(x) for rel in [UsdPhysics.Joint(prim).GetBody0Rel(),UsdPhysics.Joint(prim).GetBody1Rel()] for x in rel.GetTargets()]
        assert not (any('/Robot/' in p for p in paths) and any('/Objects/' in p for p in paths)), 'Hand/object constraint forbidden'
    cache=UsdGeom.XformCache();shapes=[]
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()==False:continue
        path=str(prim.GetPath())
        if path.startswith(('/World/Robot/','/World/Objects/','/World/Supports/')):
            shapes.append((path,owner(prim),collider(stage,prim,cache)))
    overlaps=[]
    for i,(path,a,obj) in enumerate(shapes):
        for other,b,obj2 in shapes[i+1:]:
            if a==b or frozenset([a,b]) in bonds:continue
            if path.startswith('/World/Robot/') and other.startswith('/World/Robot/'):continue
            result=fcl.CollisionResult()
            if fcl.collide(obj,obj2,fcl.CollisionRequest(num_max_contacts=8,enable_contact=True),result):
                depth=max(c.penetration_depth for c in result.contacts)
                if depth>1e-5:overlaps.append(dict(paths=[path,other],penetration_m=depth))
    return dict(task_group=group['task_group'],status='PASS' if not overlaps else 'FAIL',
                scene_sha256=hashlib.sha256((folder/'initial.usda').read_bytes()).hexdigest(),
                clip_numbers=group['numbers'],dynamic_objects=len(spec['objects']),
                collision_shape_count=len(shapes),material_bond_count=len(bonds),
                initial_unintended_overlaps=overlaps,task_outcome='NOT_EVALUABLE')


def main():
    index=json.loads((BASE/'index.json').read_text());rows=[]
    assert len(index['samples'])==62 and len({r['number'] for r in index['samples']})==62
    for group in index['groups']:
        row=audit_group(group);rows.append(row);print(json.dumps(row),flush=True)
    clips=[]
    for item in index['samples']:
        folder=BASE/'clips'/f"{item['number']:03d}"
        stage=Usd.Stage.Open(str(folder/'initial.usda'));assert stage and not stage.GetCompositionErrors()
        spec=json.loads((ROOT/item['scene']/'scene.json').read_text())
        assert all(stage.GetPrimAtPath(o['path']) for o in spec['objects'].values())
        assert item['initial_usd_sha256']==hashlib.sha256((ROOT/item['scene']/'initial.usda').read_bytes()).hexdigest()
        clips.append(dict(number=item['number'],task_group=item['task_group'],shared_scene_sha256=item['initial_usd_sha256'],composition='PASS'))
    report=dict(status='PASS' if all(r['status']=='PASS' for r in rows) else 'FAIL',
                scope='CPU geometry and physical inventory; not simulation or task success',groups=rows,clips=clips)
    out=ROOT/'outputs/task_models62';out.mkdir(parents=True,exist_ok=True)
    (out/'cpu_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    assert report['status']=='PASS'


if __name__=='__main__':main()
