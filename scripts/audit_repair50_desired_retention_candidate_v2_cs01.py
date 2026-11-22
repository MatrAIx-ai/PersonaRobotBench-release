"""Desired source-attached ball load, never a reconstructed/executed motion.

This arithmetic counterfactual diagnoses the pre-release grasp load. It must
not be written back to source arrays, played as a reference, or scored as success.
"""
from pathlib import Path
import hashlib,json,argparse
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom

parser=argparse.ArgumentParser();parser.add_argument('--scene',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
ram=Path('/dev/shm/robobench_repair50_20261019')
d=ram/'grip607_contact_patches240_source_v4'
z=np.load(d/'607/private_object_trace.npz',allow_pickle=False)
report=json.loads((d/'report.json').read_text())['samples'][0]
mount=next(m for m in report['solver_convergence_probe']['fixed_mount_frames'].values() if 'right_hand' in m['body1'][0])
def matrix(p,q):
    m=np.broadcast_to(np.eye(4),(len(p),4,4)).copy();m[:,:3,3]=p;m[:,:3,:3]=Rotation.from_quat(np.asarray(q)[:,[1,2,3,0]]).as_matrix();return m
def fixed(p,q):return matrix(np.array([p]),np.array([q]))[0]
stage=Usd.Stage.Open(str(args.scene));cache=UsdGeom.XformCache()
w0=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(mount['body0'][0]))).T
p0=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(mount['body1'][0]))).T
b0=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Objects/basketball'))).T
local=np.linalg.inv(p0)@b0
wi=list(z['measured_wrist_paths']).index(mount['body0'][0])
sent=matrix(z['commanded_wrist_positions_m'][:,wi],z['commanded_wrist_quaternions_wxyz'][:,wi])
palm=sent@fixed(mount['local_pos0'],mount['local_rot0_wxyz'])@np.linalg.inv(fixed(mount['local_pos1'],mount['local_rot1_wxyz']))
desired=np.concatenate([b0[None],palm@local]);t=np.r_[0.,z['time']];dt=np.diff(t)
v=np.diff(desired[:,:3,3],axis=0)/dt[:,None]
omega=(Rotation.from_matrix(desired[1:,:3,:3])*Rotation.from_matrix(desired[:-1,:3,:3]).inv()).as_rotvec()/dt[:,None]
# Initial velocity is the exact same source-derived initial object twist used
# in the physical source/held pair. First finite difference is not silently zero.
dyn=report['initial_object_dynamics']['basketball'];mass=float(dyn['runtime_mass_kg'][0]);inertia=np.array(dyn['runtime_inertia_tensor'][0]).reshape(3,3)
assert np.allclose(inertia,np.eye(3)*inertia[0,0])
acc=np.diff(v,axis=0,prepend=np.array(dyn['linear_velocity_m_s'])[None])/dt[:,None]
alpha=np.diff(omega,axis=0,prepend=np.array(dyn['angular_velocity_rad_s'])[None])/dt[:,None]
force=mass*(acc+[0,0,9.81]);torque=inertia[0,0]*alpha
closed=z['time']<=16/30+1e-9
indices=np.flatnonzero(closed);snapshots=[]
for i in indices:
    snapshots.append(dict(time_s=float(z['time'][i]),required_contact_force_world_N=force[i].tolist(),required_contact_torque_world_Nm=torque[i].tolist(),desired_palm_quaternion_wxyz=np.r_[Rotation.from_matrix(palm[i,:3,:3]).as_quat()[3],Rotation.from_matrix(palm[i,:3,:3]).as_quat()[:3]].tolist()))
out=dict(scope='Arithmetic desired rigid retention before inferred release; no new motion/reference file or playback; finite-difference impulse depends on original allowed substep interpolation',candidate_scene_sha256=hashlib.sha256(args.scene.read_bytes()).hexdigest(),source_motion_sha256=report['source_motion_sha256'],source_timestamp_sha256=report['original_timestamp_sha256'],input_trace_sha256=hashlib.sha256((d/'607/private_object_trace.npz').read_bytes()).hexdigest(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_arrays_or_timestamps_modified=False,retention_initial_ball_in_palm_m=local[:3,3].tolist(),closed_until_s=16/30,mass_kg=mass,inertia_isotropic_kg_m2=float(inertia[0,0]),maximum_required_contact_force_N=float(np.linalg.norm(force[closed],axis=1).max()),maximum_required_contact_torque_Nm=float(np.linalg.norm(torque[closed],axis=1).max()),snapshots=snapshots,task_acceptance=False)
path=args.output;assert not path.exists();path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='snapshots'},indent=2))
for target in [.295833,.3,.304167,.308333,.333333]:
    print(min(snapshots,key=lambda x:abs(x['time_s']-target)))
