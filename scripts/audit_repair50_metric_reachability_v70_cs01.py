"""Source-only neutral anatomy/root-height calibration and necessary reach bounds.

Keep canonical source/object metric scale. Reconstruct neutral anatomy from
released source FK/local rotations, not task outcomes. No replay is replaced.
Bounds are necessary conditions only; absence of violation is not IK proof.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd
from interaction_geometry import joint_graph, forward_kinematics

parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();args.output.mkdir(exist_ok=False)
(args.output/'auditor_snapshot.py').write_bytes(Path(__file__).read_bytes())
root=Path(__file__).resolve().parents[1]
source_root=Path('/dev/shm/robobench_repair50_resume_20261020/smplx_source47_v3')
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
source_report=json.loads((source_root/'report.json').read_text())
assert {r['id'] for r in source_report['samples']}==set(range(454,501))
catalog=json.loads((root/'motion_player/task_models/index.json').read_text())
row=next(r for r in catalog['samples'] if r['number']==606)
stage=Usd.Stage.Open(str(root/row['scene']/'initial.usda'))
_,graph=joint_graph(stage)
graph=[j for j in graph if '/left_hand/' not in j[1] and '/right_hand/' not in j[1]]
neutral=forward_kinematics(np.eye(4),graph,{j[2]:0. for j in graph})
parents=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
C=np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])
g1_ankle_z=np.mean([neutral['/World/Robot/'+side+'_ankle_pitch_link'][2,3] for side in ('left','right')])
by_child={j[1]:j for j in graph}
def chain_length(child,ancestor):
    length=0.
    while child!=ancestor:
        parent,_,_,j0,j1,_=by_child[child]
        length+=float(np.linalg.norm(j0[:3,3])+np.linalg.norm(j1[:3,3]));child=parent
    return length
root_bounds={side:chain_length('/World/Robot/'+side+'_wrist_yaw_link','/World/Robot/pelvis') for side in ('left','right')}
arm_bounds={side:chain_length('/World/Robot/'+side+'_wrist_yaw_link','/World/Robot/'+side+'_shoulder_roll_link') for side in ('left','right')}
stats=lambda x:dict(min=float(np.min(x)),median=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(np.max(x)))
rows=[]
for original in source_report['samples']:
    n=original['id'];path=source_root/str(n)/'source_body_geometry.npz'
    assert sha(path)==original['output_sha256']
    with np.load(path,allow_pickle=False) as archive:
        points=archive['smplx_joints_world_m'][:,:22].copy()
        poses=archive['smplx_full_pose_axis_angle'][:,:66].copy()
        times=archive['target_times_seconds'].copy()
        assert np.array_equal(archive['source_frame_indices'],np.arange(len(times)))
    assert hashlib.sha256(times.tobytes()).hexdigest()==original['original_archive_clock_sha256']
    local=Rotation.from_rotvec(poses.reshape(-1,3)).as_matrix().reshape(len(times),22,3,3)
    global_rot=local.copy();rest=np.zeros((22,3));maximum_rest_bone_deviation=0.
    for j in range(1,22):
        parent=parents[j]
        global_rot[:,j]=global_rot[:,parent]@local[:,j]
        bones=np.einsum('nji,nj->ni',global_rot[:,parent],points[:,j]-points[:,parent])
        bone=np.median(bones,axis=0)
        maximum_rest_bone_deviation=max(maximum_rest_bone_deviation,float(np.linalg.norm(bones-bone,axis=1).max()))
        rest[j]=rest[parent]+bone
    assert maximum_rest_bone_deviation<1e-5,'Released source FK/rest skeleton relation inconsistent'
    rest_zup=rest@C
    human_ankle_z=float(np.mean(rest_zup[[7,8],2]))
    root_height_delta=float(human_ankle_z-g1_ankle_z)
    corrected_root=points[:,0]+np.array([0.,0.,root_height_delta])
    robot_root_rotation=global_rot[:,0]@C
    necessary={};neutral_only={}
    for side,index in [('left',20),('right',21)]:
        distance=np.linalg.norm(points[:,index]-corrected_root,axis=1)
        necessary[side]=dict(root_chain_upper_bound_m=root_bounds[side],target_distance_m=stats(distance),
                             violating_frames=np.flatnonzero(distance>root_bounds[side]+1e-6).tolist())
        offset=neutral['/World/Robot/'+side+'_shoulder_roll_link'][:3,3]
        shoulder=corrected_root+np.einsum('nij,j->ni',robot_root_rotation,offset)
        distance=np.linalg.norm(points[:,index]-shoulder,axis=1)
        neutral_only[side]=dict(arm_chain_upper_bound_m=arm_bounds[side],target_distance_m=stats(distance),
                               violating_frames=np.flatnonzero(distance>arm_bounds[side]+1e-6).tolist(),
                               meaning='Neutral torso only; waist motion may change this bound, not proof of whole-body unreachability')
    result=dict(id=n,user_id=original['user_id'],evidence_link=original['evidence_link'],frames=len(times),
        source_decode_sha256=original['output_sha256'],subject_template_sha256=original['subject_template_sha256'],
        neutral_rest_bone_reconstruction_max_deviation_m=maximum_rest_bone_deviation,
        source_root_to_neutral_ankle_z_m=human_ankle_z,g1_root_to_neutral_ankle_z_m=float(g1_ankle_z),
        candidate_constant_root_height_delta_m=root_height_delta,
        calibration_definition='Align mean neutral ankle-pitch joint height, using source template anatomy and unchanged G1 geometry; not sole/floor calibration',
        root_displacement_and_turning_unchanged_by_constant_offset=True,
        source_hand_and_object_metric_scale=1.,canonical_scene_or_object_changed=False,
        necessary_root_chain_bounds=necessary,neutral_torso_only_bounds=neutral_only,
        source_frame_order_or_clock_modified=False,task_success='NOT_VALIDATED')
    rows.append(result)
    assert sha(path)==original['output_sha256']
    print('METRIC_REACH_CALIBRATION',n,root_height_delta,{s:len(necessary[s]['violating_frames']) for s in necessary},flush=True)
by_subject={}
for row in rows:by_subject.setdefault(row['user_id'],[]).append(row)
subjects=[]
for user,items in sorted(by_subject.items()):
    offsets=np.array([r['candidate_constant_root_height_delta_m'] for r in items])
    assert float(np.ptp(offsets))<1e-5,'Same released subject template produced inconsistent neutral anatomy'
    subjects.append(dict(user_id=user,ids=[r['id'] for r in items],
                         root_height_delta_m=float(np.median(offsets)),within_subject_range_m=float(np.ptp(offsets))))
report=dict(status='COMPLETE_NEUTRAL_CALIBRATION_AND_NECESSARY_BOUNDS_NOT_IK_OR_PHYSICS_ACCEPTANCE',
            samples=sorted(rows,key=lambda x:x['id']),subjects=subjects,
            source_arrays_or_timestamps_modified=False,canonical_object_or_scene_scale_modified=False,
            fixed_root_height_candidate_not_applied_to_baseline=True,
            G1_replay_or_task_success='NOT_VALIDATED')
(args.output/'report.json').write_text(json.dumps(report,indent=2))
