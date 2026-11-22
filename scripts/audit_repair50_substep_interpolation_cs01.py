"""Read-only interpolation comparison; no physics or success/source-persona claim."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdPhysics
from fit_sports_initial_contact import source_for
from interaction_geometry import joint_graph,forward_kinematics
from inferred_finger_adapter import load_adapter as load_fingers,sample_articulated_hands
from inferred_wrist_adapter import load_adapter as load_wrists,wrist_graphs,sample_wrists
from source_pose_sampling import between_positions,between_quaternions
from source_joint_c1_sampling import NativeJointC1

p=argparse.ArgumentParser();p.add_argument('--fingers',type=Path,required=True);p.add_argument('--wrists',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);root=Path(__file__).resolve().parents[1]
(a.output/'audit_snapshot.py').write_bytes(Path(__file__).read_bytes())
source,file,sha=source_for(607);fingers,_=load_fingers(a.fingers,source,sha,607);wrists,_=load_wrists(a.wrists,source,sha,607)
row=next(r for r in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if r['number']==607)
stage=Usd.Stage.Open(str(root/row['scene']/'initial.usda'));spec=json.loads((root/row['scene']/'scene.json').read_text())
_,graph=joint_graph(stage);paths=[str(v.GetPath()) for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if v.HasAPI(UsdPhysics.RigidBodyAPI)]
names=source['g1_link_names'].tolist();times=source['target_times_seconds'];root_index=names.index('pelvis');positions=[];quaternions=[]
for k in range(len(times)):
    m=np.eye(4);m[:3,3]=source['g1_positions_m'][k,root_index];m[:3,:3]=Rotation.from_quat(source['g1_quaternions_wxyz'][k,root_index][[1,2,3,0]]).as_matrix()
    fk=forward_kinematics(m,graph,{**spec['initial_joint_positions_rad'],**dict(zip(source['joint_names'],source['joint_positions_rad'][k])),**wrists[k],**fingers[k]})
    pp=np.array([fk[path][:3,3] for path in paths]);qq=Rotation.from_matrix(np.array([fk[path][:3,:3] for path in paths])).as_quat()[:,[3,0,1,2]]
    for j,name in enumerate(names):
        if '_wrist_' in str(name):continue
        i=paths.index('/World/Robot/'+name);pp[i]=source['g1_positions_m'][k,j];qq[i]=source['g1_quaternions_wxyz'][k,j]
    positions.append(pp);quaternions.append(qq)
positions=np.array(positions);quaternions=np.array(quaternions)
curve=NativeJointC1(source,graph,spec['initial_joint_positions_rad'],fingers,wrists,paths,positions,quaternions)
native_exact=all(np.array_equal(curve.sample(float(t))[0],positions[k]) and np.array_equal(curve.sample(float(t))[1],quaternions[k]) for k,t in enumerate(times))
assert native_exact
hand_graphs={side:[j for j in graph if j[1].startswith('/World/Robot/'+side+'_hand/') and (j[0].startswith('/World/Robot/'+side+'_hand/') or j[0]=='/World/Robot/'+side+'_wrist_yaw_link')] for side in ['left','right']}
wc=wrist_graphs(graph);grid=[];linear=[];smooth=[];max_delta=0.;max_angle=0.
for k in range(len(times)-1):
    for i in range(8):
        u=i/8.;t=float(times[k]+u*(times[k+1]-times[k]));grid.append(t)
        pp=between_positions(positions[k],positions[k+1],u);qq=between_quaternions(quaternions[k],quaternions[k+1],u)
        w={n:(1-u)*wrists[k][n]+u*wrists[k+1][n] for n in wrists[k]};f={n:(1-u)*fingers[k][n]+u*fingers[k+1][n] for n in fingers[k]}
        pp,qq=sample_wrists(pp,qq,paths,wc,w);pp,qq=sample_articulated_hands(pp,qq,paths,hand_graphs,{**spec['initial_joint_positions_rad'],**f})
        cp,cq=curve.sample(t);linear.append(pp);smooth.append(cp)
        max_delta=max(max_delta,float(np.linalg.norm(cp-pp,axis=-1).max()))
        angle=(Rotation.from_quat(qq[:,[1,2,3,0]]).inv()*Rotation.from_quat(cq[:,[1,2,3,0]])).magnitude();max_angle=max(max_angle,float(angle.max()))
grid.append(float(times[-1]));linear.append(positions[-1]);smooth.append(positions[-1]);grid=np.array(grid);linear=np.array(linear);smooth=np.array(smooth)
palm_index=paths.index('/World/Robot/right_hand/right_hand_palm_link');metrics={}
for label,data in [('linear_slerp',linear),('c1_keyframe_interpolant',smooth)]:
    velocity=np.gradient(data[:,palm_index],grid,axis=0);acceleration=np.gradient(velocity,grid,axis=0);early=grid<=.35
    metrics[label]=dict(max_palm_speed_first_035s_m_s=float(np.linalg.norm(velocity[early],axis=1).max()),
        max_palm_acceleration_first_035s_m_s2=float(np.linalg.norm(acceleration[early],axis=1).max()))
assert hashlib.sha256(file.read_bytes()).hexdigest()==sha
out=dict(id=607,status='READ_ONLY_KEYFRAME_EXACT_INTERPOLATION_COMPARISON',source_motion_sha256=sha,
    source_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),source_arrays_or_timestamps_modified=False,
    native_keyframes_verbatim=native_exact,native_frames=len(times),maximum_between_frame_link_position_difference_m=max_delta,
    maximum_between_frame_link_orientation_difference_rad=max_angle,source_model_native_fk_error_m=curve.maximum_native_model_position_difference_m,
    metrics=metrics,physical_experiment_run=False,task_or_persona_success_claim=False,
    caveat='Frame-interior paths differ and are unobserved; this audit proves preservation only, not permission, physical validity or success')
(a.output/'report.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
