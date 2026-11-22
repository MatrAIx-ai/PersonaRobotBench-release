"""Object-only authored radius variants for bounded G1 grip diagnostics.

Retain the original scene and standard-ball controls. No source/robot motion
or task threshold is rewritten; geometric radius in each config follows USD.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,sys
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,Gf
from fit_racket_scene_objects import matrix_pose,fingerprint
from fit_sports_initial_contact import source_for
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--radii',type=float,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert len(set(a.radii))==len(a.radii) and all(.025<=x<=.05 for x in a.radii)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();src,motion,digest=source_for(606);oldscene=a.base/'scene/606';files=[motion,a.base/'report.json',a.base/'finger_adapter.json',Path(__file__)]+[x for x in oldscene.rglob('*') if x.is_file()];dependencies={str(x):sha(x) for x in files}
for name in ('fit_racket_scene_objects','fit_sports_initial_contact'):
 f=Path(sys.modules[name].__file__).resolve();dependencies[str(f)]=sha(f)
a.output.mkdir(parents=True,exist_ok=False);(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes());rows=[]
for radius in a.radii:
 folder=a.output/f'radius_{radius:.3f}';scene=folder/'scene/606';scene.mkdir(parents=True);stage=Usd.Stage.Open(Usd.Stage.Open(str(oldscene/'initial.usdc')).Flatten());before=fingerprint(stage);ball=stage.GetPrimAtPath('/World/Objects/basketball');sphere=next(v for v in Usd.PrimRange(ball) if v.IsA(UsdGeom.Sphere));oldradius=float(UsdGeom.Sphere(sphere).GetRadiusAttr().Get());assert radius<oldradius;ratio=radius/oldradius
 for v in Usd.PrimRange(ball):
  if not v.IsA(UsdGeom.Boundable):continue
  assert v.IsA(UsdGeom.Sphere) or v.IsA(UsdGeom.Cylinder)
  m=np.asarray(UsdGeom.Xformable(v).GetLocalTransformation()).T;m[:3,3]*=ratio;matrix_pose(v,m)
  if v.IsA(UsdGeom.Sphere):UsdGeom.Sphere(v).GetRadiusAttr().Set(UsdGeom.Sphere(v).GetRadiusAttr().Get()*ratio)
  else:
   g=UsdGeom.Cylinder(v);g.GetRadiusAttr().Set(g.GetRadiusAttr().Get()*ratio);g.GetHeightAttr().Set(g.GetHeightAttr().Get()*ratio)
  UsdGeom.Boundable(v).GetExtentAttr().Clear()
 mass=.6*(radius/.105)**3;inertia=.4*mass*radius**2;api=UsdPhysics.MassAPI.Apply(ball);api.CreateMassAttr(mass);api.CreateDiagonalInertiaAttr(Gf.Vec3f(inertia,inertia,inertia));assert before==fingerprint(stage)
 assert not UsdPhysics.RigidBodyAPI(ball).GetKinematicEnabledAttr().Get();assert all(UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get() is not False for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Objects')) if v.HasAPI(UsdPhysics.CollisionAPI))
 stage.GetRootLayer().Export(str(scene/'initial.usdc'));shutil.copyfile(a.base/'finger_adapter.json',folder/'finger_adapter.json');config=json.loads((oldscene/'private_scoring_config.json').read_text());config['ball_radius_m']=radius;(scene/'private_scoring_config.json').write_text(json.dumps(config,indent=2));fit=json.loads((oldscene/'fit.json').read_text());fit['g1_ball_variant'].update(radius_m=radius,mass_kg=mass,diagonal_inertia_kg_m2=[inertia]*3,authored_not_source_measured=True);(scene/'fit.json').write_text(json.dumps(fit,indent=2))
 row=dict(number=606,radius_m=radius,mass_kg=mass,robot_fingerprint_unchanged=True,source_body23_wrists_finger_arrays_and_clock_preserved=True,physical_success='NOT_VALIDATED',purpose='Initial grasp search only; smaller size does not claim contact or task success',scene_sha256=sha(scene/'initial.usdc'));(folder/'report.json').write_text(json.dumps(row,indent=2));rows.append(row)
assert all(sha(Path(p))==h for p,h in dependencies.items());report=dict(status='PREPARED_AUTHORED_OBJECT_VARIANTS_NOT_PHYSICAL_SUCCESS',dependencies=dependencies,samples=rows,source_file_unchanged=True,canonical_standard_ball_replaced=False,physical_success='NOT_VALIDATED');(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='dependencies'}),flush=True)
