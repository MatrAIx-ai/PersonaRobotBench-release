"""Separate bounded physical-finger preload candidate, not source motion."""
from pathlib import Path
import argparse,json,sys,numpy as np
from scipy.optimize import least_squares
from pxr import Usd,UsdGeom,UsdPhysics
from interaction_geometry import hand_collision_samples,forward_kinematics
from fit_sports_in_hand import surface,distance

p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--hand',choices=['left','right'],default='left');p.add_argument('--si-gains',action='store_true')
p.add_argument('--closure-gap-m',type=float,default=.001,help='Unconstrained servo target closure; actual contact prevents interpenetration, original initial pose is unchanged')
a=p.parse_args();assert 0<a.closure_gap_m<=.004
r=Path(__file__).resolve().parents[1];record=json.loads((a.folder/'finger_adapter.json').read_text());assert record['number']==607
row=next(x for x in json.loads((r/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==607)
asset=Usd.Stage.Open(str(r/row['scene']/'initial.usda'));stage=Usd.Stage.Open(str(a.folder/'private_adapted_initial.usdc'));cache=UsdGeom.XformCache()
palm,graph,samples=hand_collision_samples(asset,a.hand);m=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(palm))).T
sphere=next(x for x in Usd.PrimRange(stage.GetPrimAtPath('/World/Objects/basketball')) if x.IsA(UsdGeom.Sphere))
c=(np.asarray(cache.GetLocalToWorldTransform(sphere)).T[:3,3]-m[:3,3])@m[:3,:3];radius=float(UsdGeom.Sphere(sphere).GetRadiusAttr().Get())
names=[j[2] for j in graph if j[5]];initial=np.array([record['finger_positions_rad'][n] for n in names])
joints={x.GetName():UsdPhysics.RevoluteJoint(x) for x in asset.Traverse() if x.IsA(UsdPhysics.RevoluteJoint)}
lo=np.maximum(initial-.06,np.deg2rad([joints[n].GetLowerLimitAttr().Get() for n in names])+1e-7)
hi=np.minimum(initial+.06,np.deg2rad([joints[n].GetUpperLimitAttr().Get() for n in names])-1e-7)
geometry=[(path,surface({'points':points})) for path,points in samples if path.endswith(('thumb_2_link','index_1_link','middle_1_link'))]
def gaps(x):
 poses=forward_kinematics(np.eye(4),graph,dict(zip(names,x)),palm)
 return np.array([distance((c-poses[path][:3,3])@poses[path][:3,:3],g)-radius for path,g in geometry])
fit=least_squares(lambda x:np.r_[(gaps(x)+a.closure_gap_m)*200,.05*(x-initial)],np.clip(initial,lo+1e-9,hi-1e-9),bounds=(lo,hi))
record.update(dynamic_finger_hands=[a.hand],finger_drive_preload_rad=dict(zip(names,map(float,fit.x-initial))),
 physical_preload_provenance='Geometry-inferred constant drive target, max displacement 0.06 rad. Initial collider pose unchanged. Object forces/constraints are not authored; measured contacts required.',
 predicted_unconstrained_target_gap_m=gaps(fit.x).tolist(),physical_success='NOT_VALIDATED')
record['unconstrained_servo_closure_m']=a.closure_gap_m
if a.si_gains:record.update(finger_drive_gain_units='SI_RADIANS',gain_unit_provenance='Installed one-axis PhysX fixture confirms USD gains per degree; explicitly convert 5 Nm/rad and 0.05 Nm*s/rad to USD angular units. No source reference, scene threshold, or object force changes.')
with a.output.open('x') as f:json.dump(record,f,indent=2)
print(json.dumps({'preload':record['finger_drive_preload_rad'],'target_gaps':gaps(fit.x).tolist()}))
