"""Read-only initial water point versus actual solid vessel collider audit."""
import argparse,json
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics
p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);a=p.parse_args();s=Usd.Stage.Open(str(a.scene));cache=UsdGeom.XformCache(Usd.TimeCode(0));points=np.asarray(UsdGeom.Points(s.GetPrimAtPath('/World/MaterialParticles')).GetPointsAttr().Get());findings=[]
for prim in Usd.PrimRange(s.GetPrimAtPath('/World/SourceSceneCandidate/Objects/pitcher')):
 if not prim.IsA(UsdGeom.Cube) or not prim.HasAPI(UsdPhysics.CollisionAPI):continue
 inverse=np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(prim)).T);local=points@inverse[:3,:3].T+inverse[:3,3];inside=(abs(local)<float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2-1e-7).all(1)
 if inside.any():findings.append({'solid':str(prim.GetPath()),'initial_points_inside':int(inside.sum())})
report={'scope':'Actual initial point centers inside solid Cube colliders, independent of scorer vessel regions','particle_count':len(points),'solid_overlap_findings':findings};(a.scene.parent/'initial_fluid_solid_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);assert not findings,'Initial water inside solid geometry'
