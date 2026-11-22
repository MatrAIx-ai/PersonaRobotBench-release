"""Initial prop/robot/support penetration audit, independent of robot control."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
from pxr import Usd,UsdGeom,UsdPhysics
from audit_initial_prop_overlaps import solid_points
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();results=[]
for file in sorted(list(a.folder.glob('*/private_initial_scene.usdc'))+list(a.folder.glob('*/initial.usdc'))):
 stage=Usd.Stage.Open(str(file));cache=UsdGeom.XformCache();shapes=[]
 for v in stage.Traverse():
  path=str(v.GetPath())
  if not (v.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get()!=False and v.IsA(UsdGeom.Boundable)):continue
  owner=v
  while not owner.IsPseudoRoot() and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
  points=solid_points(v,cache);hull=ConvexHull(points);shapes.append(dict(path=path,owner=str(owner.GetPath()),prop='/World/Objects/' in path,lo=points.min(0),hi=points.max(0),equations=hull.equations))
 overlaps=[];positive=[]
 for i,left in enumerate(shapes):
  for right in shapes[i+1:]:
   if not (left['prop'] or right['prop']) or left['owner']==right['owner'] or np.any(left['lo']>=right['hi']) or np.any(right['lo']>=left['hi']):continue
   equations=np.r_[left['equations'],right['equations']];solve=linprog([0,0,0,-1],A_ub=np.c_[equations[:,:3],np.ones(len(equations))],b_ub=-equations[:,3],bounds=[(None,None)]*3+[(0,None)],method='highs')
   if solve.success and solve.x[3]>1e-8:
    item=dict(left=left['path'],right=right['path'],shared_interior_radius_mm=float(solve.x[3]*1000));positive.append(item)
    if solve.x[3]>.0003:overlaps.append(item)
 disabled=[str(v.GetPath()) for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Objects')) if v.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get()==False]
 result={'number':int(file.parent.name),'collider_count':len(shapes),'disabled_object_colliders':disabled,'positive_interior_overlaps':sorted(positive,key=lambda r:-r['shared_interior_radius_mm']),'penetrations_over_0_3mm':sorted(overlaps,key=lambda r:-r['shared_interior_radius_mm'])};results.append(result)
 print(json.dumps(result),flush=True)
(a.folder/'initial_geometry_audit.json').write_text(json.dumps(results,indent=2)+'\n')
