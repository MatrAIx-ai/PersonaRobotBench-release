"""Read-only full-path tracking diagnostics; does not change checker outcomes.

Tool deviation is relative to the controller's ideal Cartesian/Slerp reference,
which can differ slightly from FK of the piecewise joint interpolation. Joint
tracking error uses the exact saved keyframes and executed smoothstep clock.
"""
import argparse
import bisect
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from pxr import Usd

from components_g1_mounted_tool import PALM, tool_from_palm
from food_fullrate_trace import audit_episode
from interaction_geometry import forward_kinematics, joint_graph


def commanded_joints(keys, elapsed, duration, dt):
    """Exactly replay the native controller's sampled target clock, without physics."""
    ticks = max(1, math.ceil(duration/dt))
    count = np.rint(np.asarray(elapsed)/dt)
    if np.any(count < 1) or np.any(count > ticks):
        raise ValueError('Measured sample is outside its native command interval')
    weight = count/ticks
    eased = weight*weight*(3-2*weight)
    index = eased*(len(keys)-1)
    low = np.minimum(index.astype(int), len(keys)-2)
    mix = (index-low)[:, None]
    return keys[low]*(1-mix)+keys[low+1]*mix, eased


def analyze(episode):
    episode = Path(episode)
    report = json.loads((episode/'verification.json').read_text())
    scene = json.loads((episode/'scene.json').read_text())
    paths = report['native_g1_control']['paths']
    names = report['joint_names']
    if not paths or any(p.get('joint_names') != names or 'joint_target_keyframes_rad' not in p for p in paths):
        raise ValueError('Exact native target keyframes are unavailable; do not infer a replacement trajectory')
    proof = audit_episode(episode)
    starts = [p['start_time_s'] for p in paths]
    if any(b <= a for a, b in zip(starts, starts[1:])):
        raise ValueError('Native path starts must be increasing')
    grouped = [[] for _ in paths]
    previous = None
    max_speed = 0.
    with gzip.open(episode/report['fullrate_observation']['path'], 'rt') as stream:
        header = json.loads(next(stream))
        if header['joint_names'] != names:
            raise ValueError('Raw joint order differs from saved commands')
        dt = header['dt_s']
        for line in stream:
            row = json.loads(line)
            if row['kind'] != 'step':
                continue
            joints = np.asarray(row['joints'], float)
            if previous is not None:
                max_speed = max(max_speed, float(np.max(np.abs(joints-previous[1]))/(row['t']-previous[0])))
            previous = row['t'], joints
            index = bisect.bisect_left(starts, row['t']-1e-8)-1
            if index >= 0:
                path = paths[index]
                end = path['start_time_s']+math.ceil(path['native_duration_s']/dt)*dt
                if row['t'] > end+1e-6:
                    continue
                if row['phase'] != path['phase']:
                    raise ValueError('Raw phase differs from the frozen command interval')
                grouped[index].append([row['t'], *row['joints'], *row['tool_position_m'], *row['tool_quaternion_wxyz']])
    stage = Usd.Stage.Open(str(episode/'initial.usda'))
    graph = joint_graph(stage)
    mount = scene['g1_controller']
    records = []
    for path, rows in zip(paths, grouped):
        if not rows:
            raise ValueError('Native command interval has no measured states')
        array = np.asarray(rows, float)
        keys = np.asarray(path['joint_target_keyframes_rad'], float)
        targets, weights = commanded_joints(keys, array[:, 0]-path['start_time_s'], path['native_duration_s'], dt)
        position, rotation = tool_from_palm(forward_kinematics(*graph, dict(zip(names, keys[0])))[PALM],
            mount['mount_position_palm'], mount['mount_rotation_palm'])
        ideal_positions = position*(1-weights[:, None])+np.asarray(path['target_tool_position_m'])*weights[:, None]
        ideal_rotations = Slerp([0, 1], Rotation.from_matrix([rotation,
            Rotation.from_euler('y', path['equivalent_cuboid_angle_rad']).as_matrix()]))(weights)
        actual_positions = array[:, 1+len(names):4+len(names)]
        actual_quaternions = array[:, 4+len(names):8+len(names)]
        actual_rotations = Rotation.from_quat(np.roll(actual_quaternions, -1, axis=1))
        position_errors = np.linalg.norm(actual_positions-ideal_positions, axis=1)
        rotation_errors = (actual_rotations.inv()*ideal_rotations).magnitude()
        joint_errors = np.max(np.abs(array[:, 1:1+len(names)]-targets), axis=1)
        worst = int(np.argmax(position_errors))
        records.append(dict(phase=path['phase'], start_time_s=path['start_time_s'], measured_states=len(rows),
            maximum_ideal_tool_position_deviation_m=float(position_errors.max()),
            position_deviation_p95_m=float(np.quantile(position_errors, .95)),
            maximum_ideal_tool_rotation_deviation_rad=float(rotation_errors.max()),
            maximum_exact_joint_target_error_rad=float(joint_errors.max()),
            worst_position_time_s=float(array[worst, 0]),
            worst_measured_tool_position_m=actual_positions[worst].tolist(),
            worst_ideal_tool_position_m=ideal_positions[worst].tolist()))
    return dict(schema='native_food_fullpath_tracking/1', status='MEASURED_DIAGNOSTICS_ONLY',
        task_outcome_unchanged=report['task_checker']['outcome'], source_persona='NOT_EVALUATED',
        scope=__doc__, fullrate_audit=proof, maximum_measured_joint_speed_rad_s=max_speed,
        maximum_ideal_tool_position_deviation_m=max(r['maximum_ideal_tool_position_deviation_m'] for r in records),
        maximum_ideal_tool_rotation_deviation_rad=max(r['maximum_ideal_tool_rotation_deviation_rad'] for r in records),
        maximum_exact_joint_target_error_rad=max(r['maximum_exact_joint_target_error_rad'] for r in records),
        paths=records, evidence_sha256={name: hashlib.sha256((episode/name).read_bytes()).hexdigest()
            for name in ('verification.json', 'initial.usda', 'scene.json', report['fullrate_observation']['path'])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.episode)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k.startswith('maximum_') or k == 'status'}))


if __name__ == '__main__':
    main()
