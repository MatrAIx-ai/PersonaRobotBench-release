"""Certify initial task solids have no cross-body penetrations.

Uses convex half-space feasibility after shrinking each solid by 0.3 mm.
Internal compound shapes belonging to one rigid body are intentionally exempt.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull,HalfspaceIntersection
from functools import lru_cache
from scipy.optimize import linprog
from pxr import Usd,UsdGeom,UsdPhysics

@lru_cache(maxsize=1)
def enclosing_unit_sphere():
    # Intersection of tangent planes encloses the sphere. An inscribed point
    # cloud would miss collisions between vertices and is unsuitable here.
    i=np.arange(128);z=1-2*(i+.5)/len(i);angle=i*np.pi*(3-np.sqrt(5));r=np.sqrt(1-z*z)
    normals=np.c_[r*np.cos(angle),r*np.sin(angle),z]
    return HalfspaceIntersection(np.c_[normals,-np.ones(len(normals))],np.zeros(3)).intersections


def solid_points(prim,cache):
    if prim.IsA(UsdGeom.Cube):
        h=float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2;v=np.array([[x,y,z] for x in [-h,h] for y in [-h,h] for z in [-h,h]])
    elif prim.IsA(UsdGeom.Cylinder):
        obj=UsdGeom.Cylinder(prim);r=float(obj.GetRadiusAttr().Get())/np.cos(np.pi/64);h=float(obj.GetHeightAttr().Get())/2;theta=np.arange(64)*2*np.pi/64;v=np.array([[r*np.cos(t),r*np.sin(t),z] for z in [-h,h] for t in theta]);axis=str(obj.GetAxisAttr().Get());v=v[:,[2,0,1]] if axis=='X' else v[:,[1,2,0]] if axis=='Y' else v
    elif prim.IsA(UsdGeom.Sphere):v=enclosing_unit_sphere()*float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
    elif prim.IsA(UsdGeom.Mesh):v=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
    else:raise ValueError('Unsupported collider '+str(prim.GetPath()))
    m=np.asarray(cache.GetLocalToWorldTransform(prim)).T;return v@m[:3,:3].T+m[:3,3]

def audit(stage,tolerance=.0003):
    cache=UsdGeom.XformCache(0);shapes=[]
    for prim in stage.Traverse():
        path=str(prim.GetPath())
        if '/SourceSceneCandidate/' not in path or not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()==False:continue
        owner=prim
        while owner and not owner.IsPseudoRoot() and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
        dynamic=bool(owner and not owner.IsPseudoRoot() and '/Objects/' in str(owner.GetPath()))
        points=solid_points(prim,cache);h=ConvexHull(points);shapes.append({'path':path,'owner':str(owner.GetPath()) if dynamic else path,'dynamic':dynamic,'lo':points.min(0),'hi':points.max(0),'equations':h.equations})
    overlaps=[];tests=0
    for i,left in enumerate(shapes):
        for right in shapes[i+1:]:
            if not (left['dynamic'] or right['dynamic']) or left['owner']==right['owner']:continue
            if np.any(left['lo']>=right['hi']-2*tolerance) or np.any(right['lo']>=left['hi']-2*tolerance):continue
            equations=np.r_[left['equations'],right['equations']];result=linprog(np.zeros(3),A_ub=equations[:,:3],b_ub=-equations[:,3]-tolerance,bounds=[(None,None)]*3,method='highs');tests+=1
            if result.status==0:overlaps.append({'left':left['path'],'right':right['path'],'left_owner':left['owner'],'right_owner':right['owner'],'interior_witness_m':result.x.tolist()})
            elif result.status!=2:raise RuntimeError('Indeterminate convex overlap solve: '+result.message)
    return {'method':'Convex solid half-space intersection; per-solid inward margin 0.3 mm; cylinders conservatively circumscribed by 64-sided prisms','cross_body_feasibility_tests':tests,'possible_penetrations':overlaps,'status':'FAIL' if overlaps else 'PASS'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scenes',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows=[]
    for row in json.loads((a.scenes/'scene_index.json').read_text()):
        result={'number':row['number'],'case_id':row.get('case_id',str(row['number'])),**audit(Usd.Stage.Open(row['scene']))};rows.append(result);print(result['case_id'],result['status'],len(result['possible_penetrations']),flush=True)
    a.output.write_text(json.dumps(rows,indent=2))
