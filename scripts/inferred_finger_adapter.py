"""Validate explicit missing-finger inference, separate from source body data."""
import hashlib
import json
import numpy as np


def load_adapter(path, source, source_sha256, number):
    record = json.loads(path.read_text())
    assert record['schema'] in ['inferred-dex3-constant-v1','inferred-dex3-native-times-v1']
    assert record['number'] == number
    assert record['source_motion_sha256'] == source_sha256
    assert record['original_timestamp_sha256'] == hashlib.sha256(
        source['target_times_seconds'].tobytes()).hexdigest()
    assert record['observed'] is False
    values = record['finger_positions_rad']
    assert values and not set(values).intersection(source['joint_names'])
    allowed = {f'{side}_hand_{finger}_{i}_joint'
               for side in ['left', 'right']
               for finger, count in [('thumb', 3), ('index', 2), ('middle', 2)]
               for i in range(count)}
    assert set(values) <= allowed
    if record['schema']=='inferred-dex3-constant-v1':
        assert all(np.isfinite(v) for v in values.values())
        references=[dict(values) for _ in source['target_times_seconds']]
    else:
        assert np.array_equal(np.asarray(record['times_seconds']),source['target_times_seconds'])
        assert all(np.asarray(v).shape==source['target_times_seconds'].shape and np.isfinite(v).all() for v in values.values())
        references=[{name:float(v[i]) for name,v in values.items()} for i in range(len(source['target_times_seconds']))]
    return references, record


def load_constant_adapter(path, source, source_sha256, number):
    references,record=load_adapter(path,source,source_sha256,number)
    assert record['schema']=='inferred-dex3-constant-v1'
    return references[0],record


def sample_articulated_hands(positions, quaternions, paths, graphs, fingers):
    """Use original sampled wrist + independently interpolated finger angles."""
    from scipy.spatial.transform import Rotation
    from interaction_geometry import forward_kinematics
    p,q=positions.copy(),quaternions.copy()
    lookup={path:i for i,path in enumerate(paths)}
    for side,graph in graphs.items():
        wrist='/World/Robot/'+side+'_wrist_yaw_link';i=lookup[wrist]
        m=np.eye(4);m[:3,:3]=Rotation.from_quat(q[i][[1,2,3,0]]).as_matrix();m[:3,3]=p[i]
        poses=forward_kinematics(m,graph,fingers,wrist)
        for path,m in poses.items():
            if path==wrist or path not in lookup:continue
            i=lookup[path];p[i]=m[:3,3];q[i]=Rotation.from_matrix(m[:3,:3]).as_quat()[[3,0,1,2]]
    return p,q
