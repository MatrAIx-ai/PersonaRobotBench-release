"""CPU-only released wrist/forearm collision surfaces for generic body contact metrology."""
import argparse,json,hashlib
from pathlib import Path
from pxr import Usd,UsdGeom,UsdPhysics,Gf

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();s=Usd.Stage.Open(str(a.stage));cache=UsdGeom.XformCache();meshes=[]
 for prim in Usd.PrimRange.Stage(s,Usd.TraverseInstanceProxies()):
  if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):continue
  approximation=str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
  
  body=prim
  while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):body=body.GetParent()
  if not body:raise ValueError('collision mesh without rigid parent')
  if body.GetName() not in {side+'_'+part+'_link' for side in ['left','right'] for part in ['elbow','wrist_roll','wrist_pitch','wrist_yaw']}:continue
  if approximation!='convexHull':raise ValueError('unsupported arm collision approximation: '+approximation)
  transform=cache.GetLocalToWorldTransform(prim)*cache.GetLocalToWorldTransform(body).GetInverse();points=[list(transform.Transform(Gf.Vec3d(*x))) for x in UsdGeom.Mesh(prim).GetPointsAttr().Get()]
  meshes.append(dict(path=str(prim.GetPath()),body=body.GetName(),collision_approximation=approximation,points_local_m=points))
 if not meshes:raise ValueError('missing meshes')
 assets=Path('examples/real_human/signing_humanoid_cohort24/shared/assets');r=dict(meshes=meshes,stage=str(a.stage),stage_sha256=hashlib.sha256(a.stage.read_bytes()).hexdigest(),asset_hashes={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in assets.iterdir() if x.is_file()},scope='Released wrist/forearm collision hulls for generic distance queries, transformed by measured rigid states. No human skin landmarks, force contact or self-collision simulation claim.',numerical_uncertainty='Per frame 8 float32 eps times max(1,max absolute world mesh coordinate), conservative transform rounding; not a permissible physical penetration depth.')
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,indent=2));print(len(meshes))
if __name__=='__main__':main()
