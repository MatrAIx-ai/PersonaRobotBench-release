"""Substep sampling for fixed, unobserved hand mounts; no native frame edits."""
import numpy as np
from scipy.spatial.transform import Rotation


def fixed_hand_mounts(paths, frames, tolerance=1e-6):
    groups = []
    maximum = 0.
    for side in ['left', 'right']:
        wrist = paths.index('/World/Robot/'+side+'_wrist_yaw_link')
        children = [j for j, path in enumerate(paths) if '/'+side+'_hand/' in path]
        relative = np.linalg.inv(frames[0, wrist])[None] @ frames[0, children]
        reconstructed = frames[:, wrist, None] @ relative[None]
        error = float(abs(reconstructed-frames[:, children]).max())
        maximum = max(maximum, error)
        assert error <= tolerance, 'Hand mount is not constant across native frames; refuse to change its motion'
        groups.append(dict(wrist=wrist, children=children,
                           relative_positions=relative[:, :3, 3],
                           relative_rotations=relative[:, :3, :3]))
    return groups, maximum


def sample_rigid_hands(positions, quaternions_wxyz, groups):
    p, q = positions.copy(), quaternions_wxyz.copy()
    for group in groups:
        wrist, children = group['wrist'], group['children']
        rotation = Rotation.from_quat(q[wrist][[1, 2, 3, 0]])
        p[children] = p[wrist]+rotation.apply(group['relative_positions'])
        q[children] = (rotation*Rotation.from_matrix(group['relative_rotations'])).as_quat()[:, [3, 0, 1, 2]]
    return p, q
