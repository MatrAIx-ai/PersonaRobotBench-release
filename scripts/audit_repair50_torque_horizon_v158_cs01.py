"""Fixed initial contact-cone counterfactual, never a motion or task score.

The ball is mathematically attached only to diagnose pre-release loads. No
attachment is executed. Point contacts and friction polygons are optimistic;
this excludes drive limits, changing finger geometry and real contact patches.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics
from contact_wrench_torque_budget import minimum_contact_torque_factor

p=argparse.ArgumentParser()
p.add_argument('--preparation',type=Path,required=True)
p.add_argument('--trial',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
rp=a.preparation/'report.json';tp=a.trial/'private_object_trace.npz'
rf=a.trial/'result.json';ip=a.trial/'private_initial_scene.usdc'
r=json.loads(rp.read_text());result=json.loads(rf.read_text())
assert r['number']==result['number']==607 and result['source_motion_replayed']
assert sha(tp)==result['measured_trace_sha256'] and result['source_file_unchanged']
assert not result['source_keyframes_and_timestamps_edited']
deps={str(f):sha(f) for f in (rp,tp,rf,ip,Path(__file__),Path(__file__).with_name('contact_wrench_torque_budget.py'))}
with np.load(tp,allow_pickle=False) as z: trace={k:z[k].copy() for k in z.files}
stage=Usd.Stage.Open(str(ip));cache=UsdGeom.XformCache()
palm_path='/World/Robot/right_hand/right_hand_palm_link'
pm=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(palm_path))).T
ball=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Objects/basketball'))).T
local=np.linalg.inv(pm)@ball
def matrix(pos,q):
    m=np.eye(4);m[:3,3]=pos;m[:3,:3]=Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix();return m
wi=list(trace['measured_hand_palm_paths']).index(palm_path)
palms=np.array([matrix(pos,q) for pos,q in zip(trace['measured_hand_palm_positions_m'][:,wi],trace['measured_hand_palm_quaternions_wxyz'][:,wi])])
desired=np.concatenate([ball[None],palms@local]);t=np.r_[0.,trace['time']];dt=np.diff(t)
v=np.diff(desired[:,:3,3],axis=0)/dt[:,None]
w=(Rotation.from_matrix(desired[1:,:3,:3])*Rotation.from_matrix(desired[:-1,:3,:3]).inv()).as_rotvec()/dt[:,None]
dyn=result['initial_object_dynamics']['basketball']
massapi=UsdPhysics.MassAPI(stage.GetPrimAtPath('/World/Objects/basketball'))
mass=float(massapi.GetMassAttr().Get())
inertia=np.diag(list(massapi.GetDiagonalInertiaAttr().Get()))
assert np.isclose(mass,r['variant']['mass_kg']) and np.allclose(np.diag(inertia),r['variant']['diagonal_inertia_kg_m2'])
assert np.allclose(inertia,np.eye(3)*inertia[0,0])
force=mass*(np.diff(v,axis=0,prepend=np.asarray(dyn['linear_velocity_m_s'])[None])/dt[:,None]+[0,0,9.81])
torque=inertia[0,0]*np.diff(w,axis=0,prepend=np.asarray(dyn['angular_velocity_rad_s'])[None])/dt[:,None]
near_cutoff=.0003+1e-7  # Initial designed clearance plus numeric geometry tolerance; not a success threshold.
contacts=[x for x in r['initial_ball_robot_gaps'] if x['gap_m']<=near_cutoff and '/right_hand/' in x['owner']]
assert len(contacts)>=3
normals=np.array([x['normal_world'] for x in contacts])@pm[:3,:3]
normals/=np.linalg.norm(normals,axis=1)[:,None]
radius=r['variant']['radius_m'];rows=[]
parent={};joints={}
for prim in stage.Traverse():
    if not prim.IsA(UsdPhysics.Joint):continue
    j=UsdPhysics.Joint(prim);a0=j.GetBody0Rel().GetTargets();a1=j.GetBody1Rel().GetTargets()
    if len(a0)!=1 or len(a1)!=1:continue
    owner=str(a1[0]);name=prim.GetName();parent[owner]=(str(a0[0]),name)
    if not prim.IsA(UsdPhysics.RevoluteJoint) or not name.startswith('right_hand_'):continue
    q=j.GetLocalRot0Attr().Get();rot=Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
    m=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(a0[0]))).T
    axis=m[:3,:3]@rot@np.eye(3)['XYZ'.index(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get())]
    pos=m[:3,:3]@np.array(j.GetLocalPos0Attr().Get())+m[:3,3]
    joints[name]=dict(axis=pm[:3,:3].T@axis,position=pm[:3,:3].T@(pos-pm[:3,3]),cap_Nm=1.4)
assert len(joints)==7
candidates=[]
for c,n in zip(contacts,normals):
    owner=c['owner'];ancestors=[];visited=set()
    while owner in parent:
        assert owner not in visited;visited.add(owner)
        owner,name=parent[owner]
        if name in joints:ancestors.append(name)
    candidates.append(dict(normal=n,point=local[:3,3]-radius*n,ancestors=ancestors))
for mu in (.5,.8):
    for mode in ('gravity_only','source_attached_counterfactual'):
        snapshots=[]
        for i in np.flatnonzero(trace['time']<=16/30+1e-9):
            rot=palms[i,:3,:3]
            fw=np.array([0.,0.,mass*9.81]) if mode=='gravity_only' else force[i]
            tw=np.zeros(3) if mode=='gravity_only' else torque[i]
            fit=minimum_contact_torque_factor(candidates,joints,rot.T@fw,rot.T@tw,local[:3,3],friction=mu)
            feasible=fit['status']=='OPTIMISTIC_POINT_CONTACT_MODEL_FEASIBLE'
            snapshots.append(dict(time_s=float(trace['time'][i]),model_feasible=feasible,
                minimum_normalized_contact_moment=fit.get('minimum_normalized_contact_moment'),
                joint_contact_moments_Nm=fit.get('joint_contact_moments_Nm'),
                equality_residual=fit.get('equality_residual')))
        values=[x for x in snapshots if x['model_feasible']]
        peak=max(values,key=lambda x:x['minimum_normalized_contact_moment']) if values else None
        rows.append(dict(friction_assumed=mu,mode=mode,samples=len(snapshots),
            infeasible_samples=len(snapshots)-len(values),
            over_declared_contact_only_torque_cap_samples=sum(x['minimum_normalized_contact_moment']>1 for x in values),
            peak_normalized_contact_moment=peak['minimum_normalized_contact_moment'] if peak else None,
            peak_time_s=peak['time_s'] if peak else None,snapshots=snapshots))
assert all(sha(Path(f))==h for f,h in deps.items())
a.output.mkdir(parents=True,exist_ok=False)
out=dict(number=607,dependencies=deps,source_arrays_or_timestamps_modified=False,
    task_acceptance=False,contact_count=len(contacts),initial_contact_gap_cutoff_m=near_cutoff,
    closed_until_s=16/30,source_motion_sha256=result['source_motion_sha256'],
    scope='Five near contacts with positive initial gaps are assumed active and fixed in MEASURED palm coordinates. Contact-only motor moments normalized by authored1.4Nm cap; excludes finger gravity/inertia, compliance, geometry changes and contact activation. Inscribed friction polygon, no normal-force cap. Assumed friction sensitivity, not measured motor feasibility, global impossibility or task success. Palm-attached counterfactual derivatives contain solver jitter and depend on permitted interpolation. No synthetic reference exported or executed.',
    samples=rows)
(a.output/'report.json').write_text(json.dumps(out,indent=2))
print(json.dumps({**{k:v for k,v in out.items() if k not in ('dependencies','samples')},'samples':[{k:v for k,v in row.items() if k!='snapshots'} for row in rows]}),flush=True)
