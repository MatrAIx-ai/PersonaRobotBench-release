"""Explicit smaller rigid-ball scene variant; unchanged task/contact thresholds.

This is an authored prop-size experiment for G1 morphology, not a claim that
the NTU source used a mini ball. Preserve the 0.105 m-radius baseline privately.
"""
from pathlib import Path
import argparse,json,hashlib,shutil,numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,Gf
from fit_racket_scene_objects import matrix_pose,fingerprint

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--radius',type=float,default=.075);a=p.parse_args();assert .06<=a.radius<=.105
a.output.mkdir(parents=True,exist_ok=False);stage=Usd.Stage.Open(Usd.Stage.Open(str(a.input/'initial.usdc')).Flatten())
before=fingerprint(stage);meta=json.loads((a.input/'fit.json').read_text());record=meta['objects'][0]
old_radius=record['radius_m'];assert a.radius<old_radius
ball=stage.GetPrimAtPath('/World/Objects/basketball');sphere=next(v for v in Usd.PrimRange(ball) if v.IsA(UsdGeom.Sphere))
assert UsdPhysics.CollisionAPI(sphere).GetCollisionEnabledAttr().Get()!=False
normal=np.array(record['normal']);assert abs(np.linalg.norm(normal)-1)<1e-6
matrix=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(ball)).T
matrix[:3,3]-=(old_radius-a.radius)*normal;matrix_pose(ball,matrix)
UsdGeom.Sphere(sphere).GetRadiusAttr().Set(a.radius);UsdGeom.Sphere(sphere).CreateExtentAttr([Gf.Vec3f(-a.radius),Gf.Vec3f(a.radius)])
mass=UsdPhysics.MassAPI(ball).GetMassAttr().Get();newmass=float(mass)*(a.radius/old_radius)**3
UsdPhysics.MassAPI(ball).GetMassAttr().Set(newmass)
record.update(radius_m=a.radius,position_m=matrix[:3,3].tolist())
meta['object_geometry_variant']={'name':'AUTHORED_SMALL_BALL_G1_MORPHOLOGY_EXPERIMENT','baseline_radius_m':old_radius,
    'radius_m':a.radius,'mass_kg':newmass,'mass_method':'Same authored baseline density; cubic volume scaling',
    'initial_center_method':'Internal tangent to old clear sphere; smaller sphere contained in baseline, same contact normal',
    'source_ball_size_observed':False,'source_motion_and_timestamps_changed':False,'physical_success':'NOT_VALIDATED'}
assert before==fingerprint(stage)
config=json.loads((a.input/'private_scoring_config.json').read_text());previous=dict(config);config['ball_radius_m']=a.radius
assert {k:v for k,v in config.items() if k!='ball_radius_m'}=={k:v for k,v in previous.items() if k!='ball_radius_m'}
stage.GetRootLayer().Export(str(a.output/'initial.usdc'))
(a.output/'fit.json').write_text(json.dumps(meta,indent=2));(a.output/'private_scoring_config.json').write_text(json.dumps(config,indent=2))
print(json.dumps(meta['object_geometry_variant']))
