"""Read-only sports response timing; neither causal proof nor a new checker.

Retains strict frozen speed thresholds, including small post-fall exceedances.
Command slopes, solver velocities and pose differences are separate quantities.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from audit_b07_astra_evidence import canonical, read, sha


def audit(root):
    e = read(root/'episode.json')
    contract = read(root/'frozen_contract.json')
    if e['id'] not in (605, 606, 607) or e['status'] != 'MEASURED_POLICY_EPISODE':
        raise ValueError('Measured sports policy episode required')
    for file, expected in [('measured_state.npz', e['trace_sha256']),
                           ('asset_scene.usdc', e['asset_scene_sha256']),
                           ('driver_snapshot.py', e['driver_sha256'])]:
        if sha(root/file) != expected:
            raise ValueError('Retained artifact differs: '+file)
    if canonical(contract) != e['contract_sha256']:
        raise ValueError('Frozen contract differs')
    with np.load(root/'measured_state.npz', allow_pickle=False) as z:
        x = {k: z[k] for k in z.files}
    t, q, v, command = [x[k] for k in ('time_s', 'joint_position_rad',
                                     'joint_velocity_rad_s', 'commanded_joint_position_rad')]
    names = x['joint_names'].tolist()
    if (names != e['joint_names'] or q.shape != v.shape or q.shape != command.shape
            or q.shape != (len(t), 43) or not (np.diff(t) > 0).all()
            or not all(np.isfinite(a).all() for a in (t, q, v, command))):
        raise ValueError('Invalid measured clocks or joints')
    caps = np.array(e['provenance']['joint_max_velocities_rad_s'])
    limits = np.array(e['joint_limits_rad'])
    excess = np.maximum(abs(v)-caps, 0)
    quat = x['root_quaternion_wxyz']
    if not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError('Nonunit root quaternion')
    tilt = np.arccos(np.clip(1-2*(quat[:, 1]**2+quat[:, 2]**2), -1, 1))
    start = e['start_index']
    def first(mask):
        indices = np.flatnonzero(mask & (np.arange(len(t)) >= start))
        return float(t[indices[0]]) if len(indices) else None
    events = dict(root_tilt=first(tilt >= contract['root_tilt_rad']),
                  nonfoot_floor=first(x['nonfoot_floor_force_N'] >= contract['contact_N']))
    for key in ('loaded_hand_penetration_m', 'loaded_robot_environment_penetration_m',
                'loaded_object_environment_penetration_m'):
        events[key] = first(x[key] > contract['loaded_penetration_m'])
    command_rate = np.diff(command, axis=0)/np.diff(t)[:, None]
    pose_rate = np.diff(q, axis=0)/np.diff(t)[:, None]
    joints = []
    for j in np.flatnonzero(excess.max(axis=0) > 1e-6):
        bad = np.flatnonzero(excess[:, j] > 1e-6)
        k = int(np.argmax(excess[:, j]))
        segment = next((a for a in e['actions'] if a['start_s'] <= t[k] <= a['end_s']), None)
        window = []
        for n in range(max(1, k-3), min(len(t), k+4)):
            window.append(dict(frame=n, time_s=float(t[n]), measured_position_rad=float(q[n, j]),
                command_position_rad=float(command[n, j]), solver_velocity_rad_s=float(v[n, j]),
                previous_pose_difference_rad_s=float(pose_rate[n-1, j]),
                command_difference_rad_s=float(command_rate[n-1, j]),
                root_tilt_rad=float(tilt[n]),
                nonfoot_floor_force_N=float(x['nonfoot_floor_force_N'][n]),
                hand_force_N=x['hand_force_N'][n].tolist(),
                solver_projected_reaction_Nm=float(x['joint_projected_force_Nm'][n, j])))
        joints.append(dict(joint=names[j], cap_rad_s=float(caps[j]),
            armature_kg_m2=e['provenance']['joint_armatures_kg_m2'][j],
            peak_frame=k, peak_time_s=float(t[k]), peak_excess_rad_s=float(excess[k, j]),
            exceedance_frames=len(bad), first_time_s=float(t[bad[0]]),
            before_first_root_tilt=bool(events['root_tilt'] is None or t[bad[0]] < events['root_tilt']),
            command_maximum_difference_rad_s=float(abs(command_rate[:, j]).max()),
            peak_action_segment=segment, neighborhood=window))
    # Use the retained scorer and its exact retained semantic dependency.
    for name in ('sports_object_scoring', 'v2d_sports_policy_checker'):
        file = root/('dependency_'+name+'.py')
        if sha(file) != e['dependency_sha256'][name]:
            raise ValueError('Retained scorer dependency differs')
        spec = importlib.util.spec_from_file_location(name, file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    recomputed = module.score_trace(x, start_index=start, limits=limits,
                                    provenance=e['provenance'], contract=contract)
    stored = read(root/'task_checker.private.json')
    # Persona augmentation is produced separately; compare every scorer key.
    if any(stored.get(k) != value for k, value in recomputed.items()):
        raise ValueError('Frozen sports scorer does not recompute exactly')
    return dict(schema='b07_sports_response_diagnostic.v1', id=e['id'],
        episode_sha256=sha(root/'episode.json'), trace_sha256=e['trace_sha256'],
        frame_count=len(t), task_start_time_s=float(t[start]),
        frozen_scorer_all_returned_keys_exact=True, strict_speed_excess_tolerance_rad_s=1e-6,
        task_events_s=events, joints_with_speed_exceedance=joints,
        initial_gate=read(root/'initial_placement_gate.json'),
        maximum_joint_range_excess_rad=float(np.maximum(np.maximum(limits[:, 0]-q, q-limits[:, 1]), 0).max()),
        auditor_sha256=sha(Path(__file__)), new_model_calls=0, new_physics_steps=0,
        thresholds_modified=False,
        limits=['Event order does not isolate controller, contact or solver causes.',
                'Solver-projected reaction is not isolated motor drive torque.',
                'Post-fall numeric exceedances remain failures under the frozen checker.'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = audit(args.episode)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({k: result[k] for k in ('id', 'frame_count', 'task_events_s',
                                           'frozen_scorer_all_returned_keys_exact')}))
