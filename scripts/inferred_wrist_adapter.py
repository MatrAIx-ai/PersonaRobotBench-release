"""Explicit, opt-in wrist inference. Never edits the archived body motion.

Kinect does not measure a rigid palm orientation. These references are an
uncertain morphology completion, calibrated to the initial neutral robot wrist.
They are not observed wrist angles or task-success ground truth.
"""
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation

NAMES = [f'{side}_wrist_{axis}_joint' for side in ('left', 'right')
         for axis in ('roll', 'pitch', 'yaw')]


def reference_similarity(source, references=None, static=False):
    baseline=source['joint_positions_rad'];names=list(source['joint_names'])
    executed=np.repeat(baseline[:1],len(baseline),axis=0) if static else baseline.copy()
    if references:
        for i in range(len(executed)):
            for name,value in references[0 if static else i].items():executed[i,names.index(name)]=value
    nonwrist=[i for i,name in enumerate(names) if name not in NAMES]
    wrist=[names.index(name) for name in NAMES]
    delta=executed-baseline
    if not static:assert np.array_equal(executed[:,nonwrist],baseline[:,nonwrist])
    changed=[name for j,name in enumerate(names) if np.any(delta[:,j]!=0)]
    return dict(source_motion_replayed=not static,
                unchanged_nonwrist_joints=sum(not np.any(delta[:,i]!=0) for i in nonwrist),
                nonwrist_max_error_rad=float(abs(delta[:,nonwrist]).max()),
                all29_joint_rmse_rad=float(np.sqrt(np.mean(delta**2))),
                wrist_only_rmse_rad=float(np.sqrt(np.mean(delta[:,wrist]**2))),
                changed_joint_names=changed,
                metric='Native-time joint-reference angle RMSE; actual body link target tracking is reported separately; no perceptual similarity claim')


def load_adapter(path, source, source_sha256, number):
    r = json.loads(path.read_text())
    assert r['schema'] == 'inferred-g1-wrists-native-times-v1'
    assert r['number'] == number and r['observed'] is False
    assert r['source_motion_sha256'] == source_sha256
    assert r['original_timestamp_sha256'] == hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest()
    assert np.array_equal(np.asarray(r['times_seconds']), source['target_times_seconds'])
    values = r['wrist_positions_rad']
    assert set(values) == set(NAMES)
    assert all(np.asarray(v).shape == source['target_times_seconds'].shape and np.isfinite(v).all() for v in values.values())
    return [{n: float(values[n][i]) for n in NAMES} for i in range(len(source['target_times_seconds']))], r


def wrist_graphs(graph):
    return {side: [j for j in graph if j[2] in [f'{side}_wrist_{a}_joint' for a in ('roll','pitch','yaw')]]
            for side in ('left','right')}


def kinematic_signature(graph):
    chains = wrist_graphs(graph)
    rows = [(a,b,n,np.asarray(j0).tolist(),np.asarray(j1).tolist(),axis)
            for side in ('left','right') for a,b,n,j0,j1,axis in chains[side]]
    return hashlib.sha256(json.dumps(sorted(rows,key=lambda v:v[2]),sort_keys=True).encode()).hexdigest()


def sample_wrists(positions, quaternions, paths, graphs, values):
    """Rebuild only six wrist links, anchored to the sampled original elbows."""
    from interaction_geometry import forward_kinematics
    p, q = positions.copy(), quaternions.copy()
    lookup = {path: i for i, path in enumerate(paths)}
    for side, graph in graphs.items():
        root = f'/World/Robot/{side}_elbow_link'
        i = lookup[root]
        m = np.eye(4)
        m[:3, :3] = Rotation.from_quat(q[i][[1,2,3,0]]).as_matrix()
        m[:3, 3] = p[i]
        for path, m in forward_kinematics(m, graph, values, root).items():
            if path == root:
                continue
            i = lookup[path]
            p[i] = m[:3, 3]
            q[i] = Rotation.from_matrix(m[:3,:3]).as_quat()[[3,0,1,2]]
    return p, q


def human_frames(source, side):
    """Tracked-only hand/forearm frames, with explicit degeneracy rejection."""
    names = list(source['source_joint_names'])
    ids = [names.index(n+side.title()) for n in ('Shoulder','Elbow','Wrist','HandTip','Thumb')]
    xyz = source['source_positions_m'] @ source['camera_to_replay_rotation'].T
    result = []
    for points, states in zip(xyz[:,ids], source['source_tracking_states'][:,ids]):
        s,e,w,h,t = points
        fore, upper, longitudinal, thumb = w-e, e-s, h-w, t-w
        reasons = []
        if np.any(states != 2): reasons.append('not_all_landmarks_tracked')
        if not (.10 < np.linalg.norm(fore) < .50): reasons.append('forearm_length')
        if not (.035 < np.linalg.norm(longitudinal) < .25): reasons.append('hand_length')
        if not (.015 < np.linalg.norm(thumb) < .22): reasons.append('thumb_length')
        x = fore / max(np.linalg.norm(fore),1e-12)
        z = np.cross(upper, fore)
        if np.linalg.norm(z) < .015: reasons.append('ambiguous_forearm_plane')
        z /= max(np.linalg.norm(z),1e-12)
        f = np.column_stack((x,np.cross(z,x),z))
        x = longitudinal / max(np.linalg.norm(longitudinal),1e-12)
        y = thumb - x*np.dot(thumb,x)
        if np.linalg.norm(y) < .015: reasons.append('ambiguous_thumb_plane')
        y /= max(np.linalg.norm(y),1e-12)
        hand = np.column_stack((x,y,np.cross(x,y)))
        result.append((None if reasons else f.T@hand, reasons))
    # Reject abrupt measured-frame flips rather than interpreting them as motion.
    raw = [v[0] for v in result]
    for i in range(1,len(raw)):
        if raw[i] is not None and raw[i-1] is not None:
            jump = np.linalg.norm(Rotation.from_matrix(raw[i-1].T@raw[i]).as_rotvec())
            if jump > np.deg2rad(55): result[i] = (None,['abrupt_landmark_frame_jump'])
    return result


def tracked_hand_directions(source, side):
    """Two-axis evidence, avoiding an invented thumb/forearm palm roll frame."""
    names=list(source['source_joint_names']);w=names.index('Wrist'+side.title())
    h=names.index('Hand'+side.title());tip=names.index('HandTip'+side.title())
    xyz=source['source_positions_m']@source['camera_to_replay_rotation'].T
    states=source['source_tracking_states'];rows=[]
    for i in range(len(xyz)):
        direction=None;reasons=['no_reliable_hand_direction']
        for j,minimum,maximum,label in [(h,.025,.16,'wrist_to_hand'),(tip,.035,.25,'fallback_wrist_to_hand_tip')]:
            v=xyz[i,j]-xyz[i,w];length=np.linalg.norm(v)
            if states[i,w]==2 and states[i,j]==2 and minimum<length<maximum:
                direction=v/length;reasons=[label];break
        rows.append((direction,reasons))
    raw=[r[0] for r in rows]
    for i in range(1,len(raw)):
        if raw[i] is not None and raw[i-1] is not None and np.dot(raw[i],raw[i-1])<np.cos(np.deg2rad(55)):
            rows[i]=(None,['abrupt_hand_direction_jump'])
    return rows
