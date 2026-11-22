"""Actual substep hand-joint geometry and source-rate diagnostics.

No new task thresholds. Pose constraints are measured from recorded rigid-body
poses, not assumed from joint reference arrays or reconstructed hand FK.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdPhysics

p=argparse.ArgumentParser();p.add_argument('--trial',type=Path,required=True)
p.add_argument('--baseline',type=Path,help='Observer-free control with identical physics')
p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
report_file=a.trial/'report.json';m=json.loads(report_file.read_text())
assert m['status']=='MEASURED_PHYSICAL_CONTACT_REPLAY' and 'full_hand_pose_measurement' in m
trace=a.trial/'private_measured_trace.npz';assert sha(trace)==m['measured_trace_sha256']
with np.load(trace,allow_pickle=False) as z:x={k:z[k].copy() for k in z.files}
names=x['all_hand_body_paths'].tolist();time=x['time'];position=x['all_hand_position_m'];q=x['all_hand_quaternion_wxyz']
assert position.shape==(len(time),len(names),3) and q.shape==(len(time),len(names),4)
assert np.isfinite(position).all() and np.isfinite(q).all() and np.max(abs(np.linalg.norm(q,axis=-1)-1))<1e-4
rotations=Rotation.from_quat(q[:,:,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(len(time),len(names),3,3)
scene=a.trial/'private_physical_initial.usdc';assert sha(scene)==m['initial_physical_scene_sha256']
stage=Usd.Stage.Open(str(scene));rows=[]
def matrix(quaternion):return Rotation.from_quat([*quaternion.GetImaginary(),quaternion.GetReal()]).as_matrix()
def residual(relative,theta):
    rz=Rotation.from_rotvec(np.c_[np.zeros(len(theta)),np.zeros(len(theta)),theta]).as_matrix()
    return Rotation.from_matrix(np.swapaxes(rz,-1,-2)@relative).magnitude()
for prim in stage.Traverse():
    if not prim.IsA(UsdPhysics.RevoluteJoint):continue
    joint=UsdPhysics.RevoluteJoint(prim);one=joint.GetBody0Rel().GetTargets();two=joint.GetBody1Rel().GetTargets()
    if not one or not two or str(one[0]) not in names or str(two[0]) not in names:continue
    assert joint.GetAxisAttr().Get()=='Z'
    parent,child=names.index(str(one[0])),names.index(str(two[0]))
    rp=rotations[:,parent]@matrix(joint.GetLocalRot0Attr().Get())
    rc=rotations[:,child]@matrix(joint.GetLocalRot1Attr().Get())
    relative=np.swapaxes(rp,-1,-2)@rc
    # Closest unrestricted Z rotation in SO(3); atan2(R10,R00) alone can be
    # misleading when the observed joint has an off-axis constraint residual.
    theta=np.arctan2(relative[:,1,0]-relative[:,0,1],relative[:,0,0]+relative[:,1,1])
    lower,upper=np.deg2rad([joint.GetLowerLimitAttr().Get(),joint.GetUpperLimitAttr().Get()])
    candidates=[np.clip(theta+shift,lower,upper) for shift in (-2*np.pi,0,2*np.pi)]
    feasible_error=np.min(np.stack([residual(relative,v) for v in candidates]),axis=0)
    axial_error=residual(relative,theta)
    p0=position[:,parent]+np.einsum('nij,j->ni',rotations[:,parent],np.asarray(joint.GetLocalPos0Attr().Get()))
    p1=position[:,child]+np.einsum('nij,j->ni',rotations[:,child],np.asarray(joint.GetLocalPos1Attr().Get()))
    pivot=np.linalg.norm(p0-p1,axis=1);worst=int(np.argmax(feasible_error))
    index=x['finger_joint_names'].tolist().index(prim.GetName())
    initial=np.deg2rad(float(prim.GetAttribute('state:angular:physics:position').Get()))
    clock=np.r_[0.,x['finger_readback_times_seconds']]
    reference=np.r_[initial,x['source_finger_joint_references_rad_native'][:,index]]
    speed_attr=prim.GetAttribute('physxJoint:maxJointVelocity').Get()
    speed=np.deg2rad(float(speed_attr)) if speed_attr is not None else None
    rates=abs(np.diff(reference)/np.diff(clock))
    rows.append(dict(joint=prim.GetName(),limits_rad=[float(lower),float(upper)],
        maximum_measured_pivot_separation_m=float(pivot.max()),
        maximum_off_axis_rotation_residual_rad=float(axial_error.max()),
        maximum_distance_to_allowed_joint_rotation_rad=float(feasible_error.max()),
        p95_distance_to_allowed_joint_rotation_rad=float(np.percentile(feasible_error,95)),
        worst_time_s=float(time[worst]),worst_unrestricted_axis_angle_rad=float(theta[worst]),
        maximum_source_reference_rate_rad_s=float(rates.max()),authored_joint_velocity_limit_rad_s=speed,
        maximum_source_rate_to_authored_velocity_ratio=float(rates.max()/speed) if speed else None))
assert len(rows)==44
comparison=None
if a.baseline:
    bm=json.loads((a.baseline/'report.json').read_text());file=a.baseline/'private_measured_trace.npz'
    assert bm['measured_trace_sha256']==sha(file)
    with np.load(file,allow_pickle=False) as z:
        equal={name:bool(name in x and np.array_equal(z[name],x[name])) for name in z.files}
    comparison=dict(baseline_trace_sha256=sha(file),all_original_trace_fields_bit_identical=all(equal.values()),fields=equal)
out=dict(schema='measured_full_hand_joint_constraint_audit_v1',id=m['id'],control=m['control'],
    measurement_report_sha256=sha(report_file),trace_sha256=sha(trace),scene_sha256=sha(scene),
    source_motion_sha256=m['input_motion_sha256'],substeps=len(time),recorded_hand_bodies=len(names),
    scope='Measured rigid-body pivot/rotation consistency and frozen-source rate diagnostics, not actual motor torque or task success',
    no_source_motion_or_timestamps_modified=True,task_success='NOT_DETERMINED_BY_THIS_DIAGNOSTIC',
    maximum_measured_pivot_separation_m=max(r['maximum_measured_pivot_separation_m'] for r in rows),
    maximum_off_axis_rotation_residual_rad=max(r['maximum_off_axis_rotation_residual_rad'] for r in rows),
    maximum_distance_to_allowed_joint_rotation_rad=max(r['maximum_distance_to_allowed_joint_rotation_rad'] for r in rows),
    source_joints_with_reference_rate_above_authored_limit=sum((r['maximum_source_rate_to_authored_velocity_ratio'] or 0)>1 for r in rows),
    observer_only_comparison=comparison,joints=rows)
with a.output.open('x') as stream:json.dump(out,stream,indent=2)
print(json.dumps({k:v for k,v in out.items() if k not in ('joints','observer_only_comparison')}))
