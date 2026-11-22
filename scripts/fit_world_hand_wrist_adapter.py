"""Task-independent, explicit wrist completion from tracked world hand landmarks.

No shoulder/forearm plane is required: a straight elbow does not invalidate an
otherwise tracked wrist/hand-tip/thumb frame. This is inferred morphology data,
not observed robot wrist angles or a task-success optimization.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdPhysics
from interaction_geometry import joint_graph, forward_kinematics, hand_collision_samples
from inferred_wrist_adapter import NAMES, wrist_graphs, kinematic_signature
from fit_sports_initial_contact import source_for


def observed_frames(source, side, proximal=False):
    names=list(source['source_joint_names'])
    ids=[names.index(n+side.title()) for n in ('Wrist','Hand' if proximal else 'HandTip','Thumb')]
    xyz=source['source_positions_m'] @ source['camera_to_replay_rotation'].T
    frames=[]
    for points,states in zip(xyz[:,ids],source['source_tracking_states'][:,ids]):
        wrist,tip,thumb=points;x=tip-wrist;y=thumb-wrist;reasons=[]
        if np.any(states!=2):reasons.append('not_all_hand_landmarks_tracked')
        if not (.025 if proximal else .035) < np.linalg.norm(x) < (.16 if proximal else .25):reasons.append('hand_length')
        if not .015 < np.linalg.norm(y) < .22:reasons.append('thumb_length')
        x=x/max(np.linalg.norm(x),1e-12);y=y-x*np.dot(x,y)
        if np.linalg.norm(y)<.015:reasons.append('ambiguous_thumb_plane')
        y=y/max(np.linalg.norm(y),1e-12)
        frames.append((None if reasons else np.column_stack((x,y,np.cross(x,y))),reasons))
    original=[f[0] for f in frames]
    for i in range(1,len(frames)):
        if original[i-1] is not None and original[i] is not None:
            if np.linalg.norm(Rotation.from_matrix(original[i-1].T@original[i]).as_rotvec())>np.deg2rad(55):
                frames[i]=(None,['abrupt_landmark_frame_jump'])
    return frames


def fit(number, asset, output, semantic_palm_axes=False, proximal_hand=False):
    code_bytes=Path(__file__).read_bytes()
    source,file,digest=source_for(number);times=source['target_times_seconds']
    stage=Usd.Stage.Open(str(asset));_,graph=joint_graph(stage);chains=wrist_graphs(graph)
    joints={p.GetName():UsdPhysics.RevoluteJoint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    neutral=forward_kinematics(np.eye(4),graph,{})
    values={};audit={};calibration={}
    for side,chain in chains.items():
        names=[n for n in NAMES if n.startswith(side)]
        low,high=np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()] for n in names]).T
        elbow=f'/World/Robot/{side}_elbow_link';end=f'/World/Robot/{side}_wrist_yaw_link'
        mount=(np.linalg.inv(neutral[end])@neutral[f'/World/Robot/{side}_hand/{side}_hand_palm_link'])[:3,:3]
        hand_axes=np.diag([1.,1. if side=='right' else -1.,1. if side=='right' else -1.])
        if semantic_palm_axes:
            palm,hand_graph,samples=hand_collision_samples(stage,side)
            hand_poses=forward_kinematics(np.eye(4),hand_graph,{},palm)
            points={path:hand_poses[path][:3,:3]@vertices.mean(0)+hand_poses[path][:3,3] for path,vertices in samples}
            index=next(v for path,v in points.items() if path.endswith('index_1_link'))
            middle=next(v for path,v in points.items() if path.endswith('middle_1_link'))
            longitudinal=(index+middle)/2;longitudinal/=np.linalg.norm(longitudinal)
            lateral=index-middle;lateral-=longitudinal*np.dot(longitudinal,lateral);lateral/=np.linalg.norm(lateral)
            semantic_frame=np.column_stack((longitudinal,lateral,np.cross(longitudinal,lateral)))
            assert abs(np.linalg.det(semantic_frame)-1)<1e-8
            hand_axes=semantic_frame.T
            calibration[side]={'robot_semantic_frame_columns':semantic_frame.tolist(),
                'method':'Neutral mean index/middle distal direction, index-minus-middle lateral, cross-product normal; topology calibration only, no objects or task outcomes'}
        elbow_i=list(source['g1_link_names']).index(side+'_elbow_link')
        baseline=source['joint_positions_rad'][:,[list(source['joint_names']).index(n) for n in names]]
        previous=baseline[0].copy();references=[];records=[]
        for i,(human,reasons) in enumerate(observed_frames(source,side,proximal_hand)):
            error=None;dt=float(times[i]-times[i-1]) if i else 0.
            lo=np.maximum(low,previous-6*dt) if i else low
            hi=np.minimum(high,previous+6*dt) if i else high
            if human is not None:
                elbow_r=Rotation.from_quat(source['g1_quaternions_wxyz'][i,elbow_i][[1,2,3,0]]).as_matrix()
                target=elbow_r.T@human@hand_axes@mount.T
                def residual(q):
                    actual=forward_kinematics(np.eye(4),chain,dict(zip(names,q)),elbow)[end][:3,:3]
                    return np.r_[Rotation.from_matrix(target.T@actual).as_rotvec(),.06*(q-previous)]
                previous=least_squares(residual,np.clip(previous,lo+1e-10,hi-1e-10),bounds=(lo,hi),max_nfev=60).x
                error=float(np.rad2deg(np.linalg.norm(residual(previous)[:3])))
            references.append(previous.copy());records.append({'frame':i,'landmark_usable':human is not None,'reason':reasons,'orientation_residual_deg':error})
        references=np.asarray(references)
        for j,n in enumerate(names):values[n]=references[:,j].tolist()
        audit[side]={'usable_frames':sum(r['landmark_usable'] for r in records),'frames':records,
                     'wrist_delta_rms_rad':float(np.sqrt(np.mean((references-baseline)**2)))}
    record={'schema':'inferred-g1-wrists-native-times-v1','number':number,'observed':False,
        'source_motion_sha256':digest,'original_timestamp_sha256':hashlib.sha256(times.tobytes()).hexdigest(),
        'times_seconds':times.tolist(),'wrist_positions_rad':values,'audit':audit,
        'orientation_mode':'SOURCE_WORLD_TRACKED_PROXIMAL_PALM_SEMANTIC_AXES' if proximal_hand and semantic_palm_axes else 'SOURCE_WORLD_TRACKED_HAND_FRAME',
        'calibration':'Tracked proximal palm frame with robot index/middle semantic-axis calibration' if proximal_hand and semantic_palm_axes else 'Direct tracked wrist/hand-tip/thumb world frame; explicit mirrored Dex3 thumb axis and neutral palm mount; no shoulder or forearm plane',
        'wrist_roll_preserved':False,'inference_rate_limit_rad_s':6.,'unchanged_source_joint_count':23,
        'source_archive_modified':False,'task_goals_used':False,'shoulder_elbow_optimization':False,
        'missing_observations':'Hold last inferred wrist with explicit reason; never fill a source observation',
        'source_palm_landmarks':['Wrist','Hand' if proximal_hand else 'HandTip','Thumb'],
        'semantic_robot_palm_calibration':calibration,
        'wrist_kinematic_signature':kinematic_signature(graph),
        'code_sha256':hashlib.sha256(code_bytes).hexdigest()}
    assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
    output.mkdir(parents=True,exist_ok=False)
    (output/'fitter_snapshot.py').write_bytes(code_bytes)
    (output/'wrist_adapter.json').write_text(json.dumps(record,indent=2))
    print(json.dumps({'number':number,'usable':{s:a['usable_frames'] for s,a in audit.items()}}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--numbers',type=int,nargs='+',required=True)
    p.add_argument('--asset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--semantic-palm-axes',action='store_true');p.add_argument('--proximal-hand',action='store_true')
    a=p.parse_args()
    for n in a.numbers:fit(n,a.asset,a.output/str(n),a.semantic_palm_axes,a.proximal_hand)
