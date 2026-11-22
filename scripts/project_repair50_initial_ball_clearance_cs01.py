"""Object-only bounded initial translation; no finger, wrist or source edits."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from scipy.optimize import minimize
from pxr import Usd, UsdGeom, UsdPhysics
from fit_repair50_bimanual_ball_cs01 import ConvexSurface
from fit_racket_scene_objects import fingerprint, matrix_pose
from audit_initial_prop_overlaps import solid_points

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--span-m',type=float,default=.01);a=p.parse_args()
assert 0<a.span_m<=.02 and not a.output.exists()
stage=Usd.Stage.Open(Usd.Stage.Open(str(a.input)).Flatten());cache=UsdGeom.XformCache()
robot=fingerprint(stage);ball=stage.GetPrimAtPath('/World/Objects/basketball')
colliders=[prim for prim in Usd.PrimRange(ball) if prim.HasAPI(UsdPhysics.CollisionAPI)]
assert len(colliders)==1 and colliders[0].IsA(UsdGeom.Sphere)
collider=colliders[0];radius=float(UsdGeom.Sphere(collider).GetRadiusAttr().Get())
matrix=np.asarray(cache.GetLocalToWorldTransform(ball)).T
sphere_matrix=np.asarray(cache.GetLocalToWorldTransform(collider)).T
assert np.allclose(np.linalg.svd(sphere_matrix[:3,:3])[1],1.)
center=sphere_matrix[:3,3];shapes=[]
for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
    points=solid_points(prim,cache)
    lower=np.linalg.norm(np.maximum(np.maximum(points.min(0)-center,center-points.max(0)),0))
    if lower<=radius+np.sqrt(3)*a.span_m+.002:
        shapes.append((str(prim.GetPath()),ConvexSurface(points)))
assert shapes
def gaps(c):return np.array([shape.query_signed(c)[0]-radius for _,shape in shapes])
def jacobian(c):return np.array([shape.query_signed(c)[1] for _,shape in shapes])
initial=gaps(center);fits=[]
seeds=[np.zeros(3)]+[np.eye(3)[i]*sign*a.span_m*.5 for i in range(3) for sign in [-1,1]]
for seed in seeds:
    fit=minimize(lambda delta:.5*float(delta@delta),seed,jac=lambda delta:delta,
        bounds=[(-a.span_m,a.span_m)]*3,
        constraints=[dict(type='ineq',fun=lambda delta:gaps(center+delta)-.00015,jac=lambda delta:jacobian(center+delta))],
        method='SLSQP',options=dict(maxiter=120,ftol=1e-12))
    fits.append(fit)
valid=[f for f in fits if gaps(center+f.x).min()>=.00015-1e-8]
best=min(valid,key=lambda f:np.linalg.norm(f.x)) if valid else max(fits,key=lambda f:gaps(center+f.x).min())
newcenter=center+best.x;final=gaps(newcenter)
matrix[:3,3]+=best.x;matrix_pose(ball,matrix)
assert fingerprint(stage)==robot
a.output.mkdir(parents=True);scene=a.output/'private_adapted_initial.usdc';stage.GetRootLayer().Export(str(scene))
report=dict(status='CLEAR_INITIAL_BALL_GEOMETRY_CANDIDATE' if valid else 'UNRESOLVED_INITIAL_BALL_OVERLAP',
    input_scene_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),output_scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
    original_center_m=center.tolist(),candidate_center_m=newcenter.tolist(),translation_m=best.x.tolist(),
    maximum_translation_per_axis_m=a.span_m,radius_m=radius,initial_minimum_gap_m=float(initial.min()),final_minimum_gap_m=float(final.min()),
    checked_colliders=[dict(path=path,initial_gap_m=float(initial[i]),final_gap_m=float(final[i])) for i,(path,_) in enumerate(shapes)],
    method='Minimum translation satisfying all nearby sphere/convex signed-distance constraints; omitted collider AABB proves distance beyond full search box',
    robot_fingerprint_before_and_after=robot,robot_fingers_and_wrists_changed=False,source_motion_or_clock_changed=False,
    model_mass_material_radius_or_shape_changed=False,physics_task_success='NOT_VALIDATED',
    geometry_only=True,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='checked_colliders'},indent=2))
