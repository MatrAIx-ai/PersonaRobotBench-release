"""Selected sphere/box peak validation, analytic minimum separating translation.

No sphere tessellation or reinterpretation of raw FCL contact depths is used.
This is a selected-frame diagnostic, never an all-frame acceptance result.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from audit_b07_astra_evidence import read, sha


def sphere_box(center, radius, half):
    center, half = np.asarray(center, float), np.asarray(half, float)
    if (center.shape != (3,) or half.shape != (3,) or not np.isfinite(center).all()
            or not np.isfinite(half).all() or not np.isfinite(radius)
            or radius <= 0 or (half <= 0).any()):
        raise ValueError('Finite sphere center, positive radius and box half sizes required')
    delta = center-np.clip(center, -half, half)
    distance = float(np.linalg.norm(delta))
    if distance > 0:
        depth, direction = radius-distance, delta/distance
    else:
        gaps = half-abs(center)
        k = int(np.argmin(gaps))
        depth = radius+gaps[k]
        direction = np.zeros(3)
        direction[k] = 1 if center[k] >= 0 else -1
    return max(0., float(depth)), direction


def boolean(center, radius, half, rotation, box_center, move):
    import fcl
    a = fcl.CollisionObject(fcl.Sphere(float(radius)), fcl.Transform(np.eye(3), center+move))
    b = fcl.CollisionObject(fcl.Box(*(2*half)), fcl.Transform(rotation, box_center))
    return bool(fcl.collide(a, b, fcl.CollisionRequest(), fcl.CollisionResult()))


def audit(root, world_report):
    from pxr import Usd, UsdGeom
    e, world = read(root/'episode.json'), read(world_report)
    if (sha(root/'measured_state.npz') != e['trace_sha256']
            or sha(root/'asset_scene.usdc') != e['asset_scene_sha256']
            or world['trace_sha256'] != e['trace_sha256']
            or world['scene_sha256'] != e['asset_scene_sha256']):
        raise ValueError('Unbound trace/scene/world report')
    stage = Usd.Stage.Open(str(root/'asset_scene.usdc'))
    cache = UsdGeom.XformCache()
    with np.load(root/'measured_state.npz', allow_pickle=False) as z:
        paths, times = z['body_paths'].tolist(), z['time_s']
        position, quaternion = z['body_position_m'], z['body_quaternion_wxyz']
    rows, other_pairs = [], []
    for peak in world['pairs_above_tolerance']:
        prims = [stage.GetPrimAtPath(path) for path in peak['colliders']]
        spheres = [k for k, p in enumerate(prims) if p.IsA(UsdGeom.Sphere)]
        if not spheres:
            other_pairs.append(peak)
            continue
        if len(spheres) != 1 or not prims[1-spheres[0]].IsA(UsdGeom.Cube):
            raise ValueError('Selected analytic pair is not sphere/box')
        k = spheres[0]
        matrices = []
        for j, prim in enumerate(prims):
            owner = stage.GetPrimAtPath(peak['bodies'][j])
            local = np.asarray(cache.ComputeRelativeTransform(prim, owner)[0]).T
            if str(owner.GetPath()) in paths:
                n, frame = paths.index(str(owner.GetPath())), peak['frame_index']
                parent = np.eye(4)
                parent[:3, :3] = Rotation.from_quat(quaternion[frame, n][[1, 2, 3, 0]]).as_matrix()
                parent[:3, 3] = position[frame, n]
            else:
                parent = np.asarray(cache.GetLocalToWorldTransform(owner)).T
            matrices.append(parent@local)
        sphere, box = matrices[k], matrices[1-k]
        sphere_scale, box_scale = [np.linalg.norm(m[:3, :3], axis=0) for m in (sphere, box)]
        rotation = box[:3, :3]/box_scale
        if not np.allclose(sphere_scale, sphere_scale[0]) or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-8):
            raise ValueError('Sheared box or nonuniform sphere')
        center, box_center = sphere[:3, 3], box[:3, 3]
        radius = float(UsdGeom.Sphere(prims[k]).GetRadiusAttr().Get())*sphere_scale[0]
        half = float(UsdGeom.Cube(prims[1-k]).GetSizeAttr().Get())*box_scale/2
        depth, direction = sphere_box((center-box_center)@rotation, radius, half)
        direction = rotation@direction
        epsilon = 1e-5
        if depth <= epsilon:
            raise ValueError('Reported deep peak lacks corresponding analytic overlap')
        bracket = dict(original=boolean(center, radius, half, rotation, box_center, np.zeros(3)),
                       below=boolean(center, radius, half, rotation, box_center, direction*(depth-epsilon)),
                       above=boolean(center, radius, half, rotation, box_center, direction*(depth+epsilon)))
        if bracket != dict(original=True, below=True, above=False):
            raise ValueError('Independent FCL boolean translation bracket failed')
        rows.append(dict(colliders=peak['colliders'], frame_index=peak['frame_index'],
            time_s=float(times[peak['frame_index']]), raw_fcl_contact_depth_m=peak['penetration_m'],
            analytic_minimum_translation_m=depth, boolean_translation_bracket=bracket,
            numerical_bracket_epsilon_m=epsilon))
    return dict(schema='b07_selected_sphere_box_peak.v1', id=e['id'], rows=rows,
        polyhedron_pairs_for_separate_sat=other_pairs, episode_sha256=sha(root/'episode.json'),
        trace_sha256=e['trace_sha256'], world_report_sha256=sha(world_report),
        auditor_sha256=sha(Path(__file__)), model_calls=0, physics_steps=0,
        scope='Selected previously reported sphere/box peak frames only;not all-frame minimum translation maxima',
        thresholds_modified=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--world-report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = audit(args.episode, args.world_report)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
