"""Verify runtime DOF interpretation against actual body poses and authored USD."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdPhysics

p=argparse.ArgumentParser();p.add_argument('--trial',type=Path,required=True)
p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();assert not a.output.exists();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
report=json.loads((a.trial/'report.json').read_text());assert report['status']=='MEASURED_PHYSICAL_CONTACT_REPLAY'
file=a.trial/'private_measured_trace.npz';assert sha(file)==report['measured_trace_sha256']
with np.load(file,allow_pickle=False) as z:x={k:z[k].copy() for k in z.files}
names=x['finger_joint_names'].tolist();bodies=x['all_hand_body_paths'].tolist();time=x['time']
position=x['runtime_hand_dof_position_rad'];velocity=x['runtime_hand_dof_velocity_rad_s']
assert position.shape==velocity.shape==(len(time),44)
rotation=Rotation.from_quat(x['all_hand_quaternion_wxyz'][:,:,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(len(time),len(bodies),3,3)
stage=Usd.Stage.Open(str(a.trial/'private_physical_initial.usdc'))
def matrix(q):return Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
models={}
for side,data in report['runtime_hand_dof_model'].items():
    for j,name in enumerate(data['names']):models[name]=(np.array(data['limits_rad'][j]),data['maximum_velocity_rad_s'][j],data['initial_position_rad'][j])
rows=[]
for prim in stage.Traverse():
    if prim.GetName() not in names or not prim.IsA(UsdPhysics.RevoluteJoint):continue
    joint=UsdPhysics.RevoluteJoint(prim);name=prim.GetName();index=names.index(name)
    parent=bodies.index(str(joint.GetBody0Rel().GetTargets()[0]));child=bodies.index(str(joint.GetBody1Rel().GetTargets()[0]))
    relative=np.swapaxes(rotation[:,parent]@matrix(joint.GetLocalRot0Attr().Get()),-1,-2)@(rotation[:,child]@matrix(joint.GetLocalRot1Attr().Get()))
    body_angle=np.arctan2(relative[:,1,0]-relative[:,0,1],relative[:,0,0]+relative[:,1,1])
    discrepancy=np.arctan2(np.sin(position[:,index]-body_angle),np.cos(position[:,index]-body_angle))
    limits,vmax,initial=models[name]
    authored=np.deg2rad([joint.GetLowerLimitAttr().Get(),joint.GetUpperLimitAttr().Get()])
    authored_vmax=np.deg2rad(float(prim.GetAttribute('physxJoint:maxJointVelocity').Get()))
    original_initial=np.deg2rad(float(prim.GetAttribute('state:angular:physics:position').Get()))
    violation=np.maximum(np.maximum(limits[0]-position[:,index],position[:,index]-limits[1]),0)
    worst=int(np.argmax(violation))
    rows.append(dict(joint=name,maximum_sdk_to_body_angle_difference_rad=float(abs(discrepancy).max()),
        runtime_vs_authored_limit_difference_rad=float(abs(limits-authored).max()),
        runtime_vs_authored_velocity_difference_rad_s=float(abs(vmax-authored_vmax)),
        runtime_initial_vs_source_initial_difference_rad=float(abs(initial-original_initial)),
        maximum_runtime_position_limit_violation_rad=float(violation.max()),worst_time_s=float(time[worst]),
        worst_runtime_position_rad=float(position[worst,index]),runtime_limits_rad=limits.tolist(),
        maximum_runtime_speed_to_limit_ratio=float(abs(velocity[:,index]).max()/vmax)))
assert len(rows)==44
baseline=a.baseline/'private_measured_trace.npz';br=json.loads((a.baseline/'report.json').read_text())
assert sha(baseline)==br['measured_trace_sha256']
with np.load(baseline,allow_pickle=False) as z:same={key:bool(np.array_equal(z[key],x[key])) for key in z.files}
out=dict(schema='runtime_hand_dof_interpretation_audit_v1',id=report['id'],report_sha256=sha(a.trial/'report.json'),
    trace_sha256=sha(file),maximum_sdk_to_body_angle_difference_rad=max(r['maximum_sdk_to_body_angle_difference_rad'] for r in rows),
    maximum_runtime_vs_authored_limit_difference_rad=max(r['runtime_vs_authored_limit_difference_rad'] for r in rows),
    maximum_runtime_vs_authored_velocity_difference_rad_s=max(r['runtime_vs_authored_velocity_difference_rad_s'] for r in rows),
    maximum_runtime_initial_vs_source_initial_difference_rad=max(r['runtime_initial_vs_source_initial_difference_rad'] for r in rows),
    maximum_runtime_position_limit_violation_rad=max(r['maximum_runtime_position_limit_violation_rad'] for r in rows),
    observer_only_all_previous_trace_fields_bit_identical=all(same.values()),observer_only_fields=same,joints=rows,
    source_motion_or_timestamps_modified=False,physical_task_success='NOT_DETERMINED_BY_THIS_DIAGNOSTIC',
    scope='Backend DOF state versus actual pose geometry and authored limits; no actual motor torque readback')
with a.output.open('x') as stream:json.dump(out,stream,indent=2)
print(json.dumps({k:v for k,v in out.items() if k not in ('joints','observer_only_fields')}))
