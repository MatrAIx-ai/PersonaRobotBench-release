"""Infer drive preload from this grasp, never from another clip's hand shape.

Includes active proximal and distal finger colliders. Native inferred references
and scene bytes remain unchanged. Negative target
gaps are unconstrained servo goals, not commanded collider penetration; dynamic
contacts and the existing torque cap must be measured independently.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,sys
import numpy as np
from scipy.optimize import least_squares
from pxr import Usd,UsdGeom,UsdPhysics
from fit_sports_initial_contact import source_for
from inferred_finger_adapter import load_adapter
from interaction_geometry import hand_collision_samples,forward_kinematics
from audit_initial_prop_overlaps import solid_points
from convex_signed_distance_coal import convex
from sphere_convex_contact import query
p=argparse.ArgumentParser();p.add_argument('--number',type=int,choices=[606,607],required=True)
p.add_argument('--preparation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--closure-gap-m',type=float,default=.001);a=p.parse_args();assert 0<a.closure_gap_m<=.004
r=Path(__import__('fit_sports_initial_contact').__file__).resolve().parents[1]
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
source,motion,digest=source_for(a.number)
refs,record=load_adapter(a.preparation/'finger_adapter.json',source,digest,a.number)
row=next(x for x in json.loads((r/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==a.number)
asset=(r/row['scene']/'initial.usda').resolve();scene=a.preparation/'scene'/str(a.number)
dependencies={str(f):sha(f) for f in [motion,asset,scene/'initial.usdc',scene/'fit.json',scene/'private_scoring_config.json',a.preparation/'finger_adapter.json',a.preparation/'report.json',Path(__file__)]}
for module in ['fit_sports_initial_contact','inferred_finger_adapter','interaction_geometry','audit_initial_prop_overlaps','convex_signed_distance_coal','sphere_convex_contact']:
    f=Path(sys.modules[module].__file__).resolve();dependencies[str(f)]=sha(f)
model=Usd.Stage.Open(str(asset));stage=Usd.Stage.Open(str(scene/'initial.usdc'));cache=UsdGeom.XformCache()
palm,graph,_=hand_collision_samples(model,'right');names=[j[2] for j in graph if j[5]]
anchor=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(palm))).T
sphere=next(v for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Objects/basketball')) if v.IsA(UsdGeom.Sphere))
center=np.asarray(cache.GetLocalToWorldTransform(sphere)).T[:3,3];radius=float(UsdGeom.Sphere(sphere).GetRadiusAttr().Get())
colliders=[]
for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot/right_hand')):
    if not v.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get() is False:continue
    owner=v
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
    if owner.GetName().endswith('palm_link'):continue
    m=np.asarray(cache.GetLocalToWorldTransform(owner)).T
    vertices=(solid_points(v,cache)-m[:3,3])@m[:3,:3]
    gap,_,_=query(convex(vertices),m,radius,center)
    if gap<=.001:colliders.append((str(owner.GetPath()),convex(vertices),str(v.GetPath())))
assert len(colliders)>=3
q0=np.array([refs[0][n] for n in names]);allq=np.array([[row[n] for n in names] for row in refs])
joints={v.GetName():UsdPhysics.RevoluteJoint(v) for v in model.Traverse() if v.IsA(UsdPhysics.RevoluteJoint)}
lo,hi=np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()] for n in names]).T
lower=np.maximum(-.06,lo-allq.min(0));upper=np.minimum(.06,hi-allq.max(0))
assert np.all(lower<upper) and np.all(lower<=0) and np.all(upper>=0)
def gaps(delta):
    poses=forward_kinematics(anchor,graph,dict(zip(names,q0+delta)),palm)
    return np.array([query(shape,poses[owner],radius,center)[0] for owner,shape,_ in colliders])
seed=np.clip(np.zeros(len(names)),lower+1e-10,upper-1e-10)
def residual(delta):
    return np.r_[(gaps(delta)+a.closure_gap_m)*200,.05*delta]
def jacobian(delta):
    before=residual(delta);columns=[]
    for j in range(len(delta)):
        step=min(1e-4,upper[j]-delta[j]) if upper[j]-delta[j]>=min(1e-4,delta[j]-lower[j]) else -min(1e-4,delta[j]-lower[j])
        assert abs(step)>1e-12
        after=delta.copy();after[j]+=step;columns.append((residual(after)-before)/step)
    return np.asarray(columns).T
fit=least_squares(residual,seed,jac=jacobian,bounds=(lower,upper),max_nfev=100)
delta=fit.x;assert np.all(allq+delta>=lo-1e-9) and np.all(allq+delta<=hi+1e-9)
old=record.get('finger_drive_preload_rad',{});new=dict(zip(names,map(float,delta)))
record.update(finger_drive_preload_rad=new,physical_success='NOT_VALIDATED',geometry_matched_preload=dict(parent_preload_rad=old,closure_gap_m=a.closure_gap_m,maximum_delta_rad=.06,predicted_unconstrained_target_gaps_m=gaps(delta).tolist(),initial_geometry_changed=False,native_reference_arrays_changed=False,object_state_feedback=False,task_outcome_used=False,optimizer_converged=bool(fit.success),not_measured_hardware_calibration=True))
a.output.mkdir(parents=True,exist_ok=False);shutil.copytree(a.preparation/'scene',a.output/'scene')
f=a.output/'finger_adapter.json';f.write_text(json.dumps(record,indent=2));actual,_=load_adapter(f,source,digest,a.number);assert actual==refs
for sourcefile in scene.rglob('*'):
    if sourcefile.is_file():assert sha(sourcefile)==sha(a.output/'scene'/str(a.number)/sourcefile.relative_to(scene))
assert all(sha(Path(f))==h for f,h in dependencies.items())
(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes())
report=dict(number=a.number,status='GRASP_SPECIFIC_PRELOAD_REQUIRES_REFERENCE_AND_ACTUAL_PHYSICAL_AUDITS',dependencies=dependencies,source_motion_sha256=digest,source_arrays_or_timestamps_modified=False,finger_native_reference_arrays_changed=False,scene_files_byte_identical=True,finger_adapter_sha256=sha(f),old_preload_rad=old,new_preload_rad=new,initial_contact_gaps_m=gaps(np.zeros(len(names))).tolist(),predicted_unconstrained_target_gaps_m=gaps(delta).tolist(),optimizer_converged=bool(fit.success),task_success=False)
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='dependencies'}),flush=True)
