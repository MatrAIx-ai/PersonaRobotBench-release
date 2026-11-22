"""Explicit source-position morphology adapter, never a task-success reference.

Only ARCTIC454-500, which have no archived G1 body mapping.
This explicit uniform coordinate/morphology scale is applied to the whole
source coordinate system (future hand/object replay must use the same scale),
not an object-goal fit. Raw human data and timestamps remain immutable. Existing NTU G1
arrays are never read for targets or overwritten. All licensed human frames,
root motion, and nominal clock remain the baseline. This adapter does not yet
mount or replace the existing Sharpa hands, validate physical support, or claim
full human axial-rotation fidelity. No objects or task goals enter its fit.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdPhysics
from interaction_geometry import joint_graph, forward_kinematics

parser=argparse.ArgumentParser()
parser.add_argument('--number',type=int,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
assert 454<=args.number<=500,'Never remap existing archived NTU body23'
args.output.mkdir(exist_ok=False)
(args.output/'mapper_snapshot.py').write_bytes(Path(__file__).read_bytes())
root=Path(__file__).resolve().parents[1]
source_root=Path('/dev/shm/robobench_repair50_resume_20261020/smplx_source47_v3')
source_path=source_root/str(args.number)/'source_body_geometry.npz'
decode_path=source_path.parent/'source_decode.json'
decode=json.loads(decode_path.read_text())
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
decode_sha=sha(decode_path)
assert decode['id']==args.number and decode['status']=='PASS_SOURCE_SMPLX_FK'
source_sha=sha(source_path)
assert source_sha==decode['output_sha256']
with np.load(source_path,allow_pickle=False) as archive:
    human=archive['smplx_joints_world_m'].copy()
    poses=archive['smplx_full_pose_axis_angle'].copy()
    times=archive['target_times_seconds'].copy()
    source_indices=archive['source_frame_indices'].copy()
assert np.array_equal(source_indices,np.arange(len(times)))
assert hashlib.sha256(times.tobytes()).hexdigest()==decode['original_archive_clock_sha256']
catalog=json.loads((root/'motion_player/task_models/index.json').read_text())
row=next(row for row in catalog['samples'] if row['number']==606)
asset_path=root/row['scene']/'initial.usda'
stage=Usd.Stage.Open(str(asset_path))
flat_sha=hashlib.sha256(stage.Flatten().ExportToString().encode()).hexdigest()
_,graph=joint_graph(stage)
graph=[joint for joint in graph if '/left_hand/' not in joint[1] and '/right_hand/' not in joint[1]]
joint_paths={p.GetName():p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
joint_names=[joint[2] for joint in graph if joint[5] and '_hand_' not in joint[2]]
assert len(joint_names)==29 and len(set(joint_names))==29
active=np.array([i for i,name in enumerate(joint_names) if '_wrist_' not in name])
assert len(active)==23
lower,upper=np.deg2rad([[UsdPhysics.RevoluteJoint(joint_paths[n]).GetLowerLimitAttr().Get(),
                        UsdPhysics.RevoluteJoint(joint_paths[n]).GetUpperLimitAttr().Get()] for n in joint_names]).T
steps=[(a,b,joint_names.index(name) if name in joint_names else None,j0,np.linalg.inv(j1),'XYZ'.index(axis) if axis else None)
       for a,b,name,j0,j1,axis in graph]

def fk(root_pose,q):
    out={'/World/Robot/pelvis':root_pose.copy()}
    todo=steps.copy()
    while todo:
        remaining=[]
        for a,b,j,j0,j1,axis in todo:
            if a not in out:remaining.append((a,b,j,j0,j1,axis));continue
            turn=np.eye(4)
            if axis is not None:
                c=np.cos(q[j]);s=np.sin(q[j]);i=(axis+1)%3;k=(axis+2)%3
                turn[i,i]=turn[k,k]=c;turn[i,k]=-s;turn[k,i]=s
            out[b]=out[a]@j0@turn@j1
        assert len(remaining)<len(todo),'Unresolved body graph'
        todo=remaining
    return out

def unit(v):
    norms=np.linalg.norm(v,axis=-1,keepdims=True)
    assert np.all(norms>1e-6),'Degenerate released anatomy; do not invent targets'
    return v/norms

segments=[]
for side,indices in [('left',[16,18,20,1,4,7,10]),('right',[17,19,21,2,5,8,11])]:
    shoulder,elbow,wrist,hip,knee,ankle,toe=indices
    for label,parent,child,a,b,offset in [
        ('upper_arm','shoulder_roll_link','elbow_link',shoulder,elbow,None),
        ('forearm','elbow_link','wrist_yaw_link',elbow,wrist,None),
        ('thigh','hip_pitch_link','knee_link',hip,knee,None),
        ('shin','knee_link','ankle_pitch_link',knee,ankle,None),
        ('foot','ankle_roll_link','ankle_roll_link',ankle,toe,[.08,0.,-.03])]:
        segments.append((side+'_'+label,'/World/Robot/'+side+'_'+parent,'/World/Robot/'+side+'_'+child,a,b,
                         None if offset is None else np.array(offset)))
goals=np.stack([unit(human[:,b]-human[:,a]) for _,_,_,a,b,_ in segments],axis=1)
torso_up=unit(human[:,12]-human[:,0]);torso_left=unit(human[:,16]-human[:,17])
roots=np.broadcast_to(np.eye(4),(len(times),4,4)).copy()
human_root_rotations=Rotation.from_rotvec(poses[:,:3]).as_matrix()
# Official SMPL-X rest basis: +X anatomical left, +Y up, +Z forward.
# G1 rest basis: +X forward, +Y left, +Z up. Compose, do not apply a
# source SMPL-X root rotation directly to a Z-up G1 rest skeleton.
rest_basis=np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])
assert np.linalg.det(rest_basis)==1 and np.array_equal(rest_basis.T@rest_basis,np.eye(3))
source_hip_left=unit(human[:,1]-human[:,2])
root_basis_audit=dict(
    median_source_root_x_dot_anatomical_left=float(np.median(np.sum(human_root_rotations[:,:,0]*source_hip_left,axis=1))),
    median_source_root_y_dot_spine_up=float(np.median(np.sum(human_root_rotations[:,:,1]*torso_up,axis=1))))
assert root_basis_audit['median_source_root_x_dot_anatomical_left']>.5
assert root_basis_audit['median_source_root_y_dot_spine_up']>.5
roots[:,:3,:3]=human_root_rotations@rest_basis
roots[:,:3,3]=human[:,0]
q=np.clip(np.zeros(29),lower+1e-7,upper-1e-7)
fk_comparisons=[]
for seed in range(3):
    test=q.copy() if seed==0 else np.random.default_rng(5900+seed).uniform(lower,upper)
    fast=fk(roots[0],test)
    independent=forward_kinematics(roots[0],graph,dict(zip(joint_names,test)))
    maximum=max(float(np.max(abs(matrix-independent[path]))) for path,matrix in fast.items())
    assert maximum<1e-10,'Fast FK disagrees with independent USD joint-frame FK'
    fk_comparisons.append(maximum)
neutral_transforms=fk(roots[0],q)
robot_arm_lengths=[]
for side in ('left','right'):
    prefix='/World/Robot/'+side+'_'
    robot_arm_lengths.append(float(np.linalg.norm(neutral_transforms[prefix+'shoulder_roll_link'][:3,3]-neutral_transforms[prefix+'elbow_link'][:3,3])+
                                   np.linalg.norm(neutral_transforms[prefix+'elbow_link'][:3,3]-neutral_transforms[prefix+'wrist_yaw_link'][:3,3])))
robot_arm_scale=float(np.mean(robot_arm_lengths))
assert .15<robot_arm_scale<.8
# A single robust body-length scale, never fitted against task objects or scores.
human_arm_lengths=np.stack([np.linalg.norm(human[:,s]-human[:,e],axis=1)+np.linalg.norm(human[:,e]-human[:,w],axis=1) for s,e,w in ((16,18,20),(17,19,21))],axis=1)
human_arm_scale=float(np.median(human_arm_lengths))
assert .3<human_arm_scale<1.
coordinate_scale=robot_arm_scale/human_arm_scale
assert .4<coordinate_scale<1.5
human=human*coordinate_scale
roots[:,:3,3]=human[:,0]
# Root orientations and frame times remain native. This copied position array
# is an explicit derived coordinate adapter, not an edited source archive.

# Unitless4 gives native source wrists priority relative to direction priors;
# normalization comes only from the robot arm length, never objects/outcomes.
absolute_wrist_position_weight=4./robot_arm_scale
absolute_elbow_position_weight=.5/robot_arm_scale
direction_weights=np.array([.25 if tag.endswith(('upper_arm','forearm')) else .5 if tag.endswith('foot') else 1. for tag,*_ in segments])
output=[];world=[];errors=[];wrist_errors=[];diagnostics=[];torso_errors=[]
body_paths=None
for frame in range(len(times)):
    previous=q.copy()
    def residual(values):
        q=np.zeros(29);q[active]=values
        transforms=fk(roots[frame],q)
        directions=unit(np.array([(transforms[child][:3,:3]@offset if offset is not None
                                  else transforms[child][:3,3]-transforms[parent][:3,3])
                                 for _,parent,child,_,_,offset in segments]))
        torso=transforms['/World/Robot/torso_link'][:3,:3]
        wrist_position=np.concatenate([transforms['/World/Robot/'+side+'_wrist_yaw_link'][:3,3]-human[frame,index]
                                       for side,index in [('left',20),('right',21)]])
        elbow_position=np.concatenate([transforms['/World/Robot/'+side+'_elbow_link'][:3,3]-human[frame,index]
                                       for side,index in [('left',18),('right',19)]])
        return np.r_[((directions-goals[frame])*direction_weights[:,None]).ravel(),
                     absolute_wrist_position_weight*wrist_position,
                     absolute_elbow_position_weight*elbow_position,
                     .7*(torso[:,2]-torso_up[frame]),.4*(torso[:,1]-torso_left[frame]),
                     .025*(q[active]-previous[active]),.005*q[active]]
    fit=least_squares(residual,np.clip(previous[active],lower[active]+1e-7,upper[active]-1e-7),
                      bounds=(lower[active]+1e-7,upper[active]-1e-7),max_nfev=100,
                      ftol=1e-7,xtol=1e-7,gtol=1e-7)
    q=np.zeros(29);q[active]=fit.x
    transforms=fk(roots[frame],q)
    paths=list(transforms)
    if body_paths is None:body_paths=paths
    assert body_paths==paths
    directions=unit(np.array([(transforms[child][:3,:3]@offset if offset is not None
                              else transforms[child][:3,3]-transforms[parent][:3,3])
                             for _,parent,child,_,_,offset in segments]))
    angles=np.rad2deg(np.arccos(np.clip(np.sum(directions*goals[frame],axis=1),-1,1)))
    wrist_errors.append([float(np.linalg.norm(transforms['/World/Robot/'+side+'_wrist_yaw_link'][:3,3]-human[frame,j]))
                         for side,j in [('left',20),('right',21)]])
    torso=transforms['/World/Robot/torso_link'][:3,:3]
    torso_errors.append([float(np.rad2deg(np.arccos(np.clip(np.dot(torso[:,2],torso_up[frame]),-1,1)))),float(np.rad2deg(np.arccos(np.clip(np.dot(torso[:,1],torso_left[frame]),-1,1))))])
    output.append(q.copy());world.append([transforms[path] for path in body_paths]);errors.append(angles)
    diagnostics.append(dict(frame=frame,optimizer_converged=bool(fit.success),nfev=int(fit.nfev)))
    if frame%30==0:
        progress=dict(status='RUNNING_DERIVED_POSITION_ADAPTER_NOT_ACCEPTED',frames_completed=frame+1,total_frames=len(times),
                      max_latest_direction_error_degrees=float(angles.max()),latest_wrist_errors_m=wrist_errors[-1])
        (args.output/'progress.json').write_text(json.dumps(progress,indent=2))
        print('SOURCE_BODY_ADAPTER',args.number,frame+1,len(times),wrist_errors[-1],flush=True)
output=np.array(output);world=np.array(world);errors=np.array(errors);wrist_errors=np.array(wrist_errors)
assert np.isfinite(world).all() and np.all(output>=lower) and np.all(output<=upper)
assert np.array_equal(output[:,[i for i,n in enumerate(joint_names) if '_wrist_' in n]],np.zeros((len(times),6)))
assert sha(source_path)==source_sha and sha(decode_path)==decode_sha
destination=args.output/'private_body_position_adapter.npz'
np.savez_compressed(destination,target_times_seconds=times,source_frame_indices=source_indices,
                    joint_names=np.array(joint_names),derived_joint_positions_rad=output,
                    body_link_paths=np.array(body_paths),derived_body_world_matrices=world,
                    source_bone_direction_targets=goals,derived_root_world_matrices=roots,source_root_rotation_matrices=human_root_rotations,source_uniform_coordinate_scale=np.array(coordinate_scale),
                    mapping_direction_errors_degrees=errors,source_wrist_position_errors_m=wrist_errors,torso_direction_errors_degrees=np.array(torso_errors))
summary=lambda values:dict(median=float(np.median(values)),p95=float(np.percentile(values,95)),max=float(np.max(values)))
report=dict(id=args.number,evidence_link=decode['evidence_link'],
            status='COMPLETED_SOURCE_POSITION_MORPHOLOGY_ADAPTER_DIAGNOSTIC_NOT_REPLAY_ACCEPTANCE',
            frames=len(times),source_body_decode_sha256=source_sha,source_body_parameters_sha256=decode['source_body_sha256'],
            source_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),output_sha256=sha(destination),
            model_flattened_layer_sha256=flat_sha,body_joint_names=joint_names,
            independent_fk_max_matrix_errors=fk_comparisons,
            existing_source_G1_arrays_modified=False,human_source_arrays_or_timestamps_modified=False,
            native_source_root_position_preserved=False,source_root_position_relation="uniform_world_coordinate_morphology_scale",source_uniform_coordinate_scale=coordinate_scale,human_arm_scale_m=human_arm_scale,coordinate_transform_origin_m=[0.,0.,0.],all_future_hand_object_geometry_must_share_transform=True,source_root_rotation_parameters_unchanged=True,fixed_SMPLX_to_G1_rest_basis=rest_basis.tolist(),root_basis_convention_audit=root_basis_audit,
            wrist_joints='Neutral unobserved robot baseline; not yet inferred from source hand orientations',
            root_height_or_floor_fitted=False,source_position_targets='Uniformly morphology-scaled SMPL-X wrists20/21 and elbows18/19; MANO targets not substituted',source_mapping_weights=dict(robot_arm_scale_m=robot_arm_scale,wrist_position_per_m=absolute_wrist_position_weight,elbow_position_per_m=absolute_elbow_position_weight,direction_weights=direction_weights.tolist(),choice_independent_of_task_outcomes=True),authored_robot_foot_direction_prior_m=[.08,0.,-.03],torso_direction_error_degrees={axis:summary(np.array(torso_errors)[:,j]) for j,axis in enumerate(('up','left'))},object_or_task_outcomes_used=False,
            direction_error_degrees={seg[0]:summary(errors[:,j]) for j,seg in enumerate(segments)},
            scaled_source_wrist_position_error_m={side:summary(wrist_errors[:,j]) for j,side in enumerate(('left','right'))},
            maximum_derived_body_joint_speed_rad_s=float(np.max(abs(np.diff(output,axis=0)/np.diff(times)[:,None]))),
            nonconverged_frames=[x['frame'] for x in diagnostics if not x['optimizer_converged']],
            mapping_limitations=['Position-direction morphology does not claim human axial bone twist fidelity',
                                 'G1 segment proportions differ from human despite a uniform whole-scene scale; no ground contact verified',
                                 'Existing Sharpa hand world trajectories not attached or changed',
                                 'No whole-body collision, balance, source-persona or physical task acceptance'],
            task_success='NOT_VALIDATED',full_G1_task_replay='NOT_VALIDATED')
(args.output/'report.json').write_text(json.dumps(report,indent=2))
print('COMPLETED_SOURCE_BODY_ADAPTER',args.number,json.dumps(report['scaled_source_wrist_position_error_m']),flush=True)
