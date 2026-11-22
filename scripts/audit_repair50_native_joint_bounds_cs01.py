"""Necessary endpoint bounds under archived clocks; no retiming or motion edits.

Kinematic replay is not evidence of compliance with articulated joint speed
limits. Endpoint average speed above a bound cannot be fixed by choosing a
different continuous interpolant through the same joint values and times.
This does not establish object-task infeasibility under kinematic body replay.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from pxr import Usd,UsdPhysics
from fit_sports_initial_contact import source_for

root=Path(__file__).resolve().parents[1];out=root/'outputs/repair50_20261019/ntu3_native_joint_bounds_v1'
out.mkdir(exist_ok=False);(out/'audit_snapshot.py').write_bytes(Path(__file__).read_bytes())
index=json.loads((root/'motion_player/task_models/index.json').read_text())['samples'];rows=[]
for number in [605,606,607]:
    source,file,sha=source_for(number);row=next(v for v in index if v['number']==number)
    scene=root/row['scene']/'initial.usda';stage=Usd.Stage.Open(str(scene))
    joints={p.GetName():p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    bounds=[];position_failures=[];speed_failures=[]
    times=source['target_times_seconds'];assert np.all(np.diff(times)>0)
    for j,name in enumerate(source['joint_names']):
        if '_wrist_' in name:continue
        prim=joints[name];joint=UsdPhysics.RevoluteJoint(prim)
        lo,hi=np.deg2rad([joint.GetLowerLimitAttr().Get(),joint.GetUpperLimitAttr().Get()])
        q=source['joint_positions_rad'][:,j];invalid=np.flatnonzero((q<lo-1e-5)|(q>hi+1e-5))
        if len(invalid):position_failures.append(dict(joint=str(name),frames=invalid.tolist()))
        raw_limit=prim.GetAttribute('physxJoint:maxJointVelocity').Get();assert raw_limit and raw_limit>0
        limit=float(np.deg2rad(raw_limit));speed=abs(np.diff(q))/np.diff(times)
        violating=np.flatnonzero(speed>limit+1e-5)
        bounds.append(dict(joint=str(name),speed_bound_rad_s=limit,position_range_rad=[float(lo),float(hi)]))
        for k in violating:
            speed_failures.append(dict(joint=str(name),start_frame=int(k),end_frame=int(k+1),start_s=float(times[k]),end_s=float(times[k+1]),
                source_joint_values_rad=[float(q[k]),float(q[k+1])],necessary_average_speed_rad_s=float(speed[k]),asset_speed_bound_rad_s=limit,ratio=float(speed[k]/limit)))
    assert len(bounds)==23 and hashlib.sha256(file.read_bytes()).hexdigest()==sha
    rows.append(dict(id=number,evidence_link=f'https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{number}',
        source_motion_sha256=sha,archived_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),
        clock_provenance='Archived nominal 30 Hz, not measured capture timing; preserved exactly',
        nonwrist_joints=23,position_violations=position_failures,velocity_interval_violations=speed_failures,
        distinct_speed_violating_joints=sorted({r['joint'] for r in speed_failures}),asset_joint_bounds=bounds,
        necessary_bound_status='VIOLATED' if speed_failures or position_failures else 'NO_NECESSARY_BOUND_VIOLATION_FOUND',
        meaning='Necessary configured-model bound only; no full dynamic feasibility or task-success proof',
        source_arrays_or_timestamps_modified=False))
report=dict(status='COMPLETED_NATIVE_ENDPOINT_BOUND_AUDIT',
    schema_units_source='https://docs.omniverse.nvidia.com/kit/docs/omni_usd_schema_physics/latest/physxschema/class_physx_schema_physx_joint_a_p_i.html',
    max_joint_velocity_angular_units='degrees/second converted to rad/second',
    scope='Configured G1 nonwrist joint bounds under immutable archived clocks; independent of kinematic object-task outcome',
    samples=rows,source_arrays_or_timestamps_modified=False,task_success_claim=False)
(out/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps([dict(id=r['id'],status=r['necessary_bound_status'],speed_violating_joints=r['distinct_speed_violating_joints'],violating_intervals=len(r['velocity_interval_violations'])) for r in rows],indent=2))
