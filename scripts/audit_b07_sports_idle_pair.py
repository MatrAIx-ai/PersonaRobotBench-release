"""Verify a duration-matched sports policy/idle pair without claiming acceptance."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from audit_b07_astra_evidence import read, sha


def audit(model, idle):
    a, b = read(model/'episode.json'), read(idle/'episode.json')
    if (a['status'] != 'MEASURED_POLICY_EPISODE' or b['status'] != 'MEASURED_IDLE_CONTROL'
            or a['id'] != b['id'] or b['model_calls'] != 0
            or b.get('auxiliary_control') is not True):
        raise ValueError('Actual sports policy and explicit zero-inference idle required')
    for key in ('source_scene_sha256', 'source_handoff_sha256', 'policy_handoff_sha256',
                'contract_sha256', 'dependency_sha256', 'joint_names', 'joint_limits_rad'):
        if a[key] != b[key]:
            raise ValueError('Unmatched pair binding: '+key)
    for root, e in ((model, a), (idle, b)):
        if (sha(root/'measured_state.npz') != e['trace_sha256']
                or sha(root/'asset_scene.usdc') != e['asset_scene_sha256']
                or sha(root/'driver_snapshot.py') != e['driver_sha256']):
            raise ValueError('Unbound pair artifact')
    if sha(idle/'control_driver_snapshot.py') != b['control_driver_sha256']:
        raise ValueError('Idle instrumentation snapshot differs')
    if b['control_task_hold_seconds'] != a['horizon_s']*a['max_decisions']:
        raise ValueError('Idle duration differs from actual model budget')
    contract = read(model/'frozen_contract.json')
    arrays = ('time_s', 'joint_position_rad', 'joint_velocity_rad_s', 'commanded_joint_position_rad',
              'body_position_m', 'body_quaternion_wxyz', 'object_position_m', 'object_velocity',
              'root_position_m', 'root_quaternion_wxyz', 'loaded_object_environment_penetration_m',
              'hand_force_N')
    comparisons, rows = {}, []
    with np.load(model/'measured_state.npz', allow_pickle=False) as x, np.load(idle/'measured_state.npz', allow_pickle=False) as y:
        start = a['start_index']
        if start != b['start_index'] or not np.array_equal(x['time_s'], y['time_s']):
            raise ValueError('Pair clocks or initialization lengths differ')
        for key in arrays:
            comparisons[key] = bool(np.array_equal(x[key][:start], y[key][:start]))
        if not all(comparisons.values()):
            raise ValueError('Initial measured poses,contacts or commands differ')
        for label, z, e, root in [('model', x, a, model), ('idle', y, b, idle)]:
            t, q = z['time_s'], z['root_quaternion_wxyz']
            tilt = np.arccos(np.clip(Rotation.from_quat(q[:, [1, 2, 3, 0]]).apply([0, 0, 1])[:, 2], -1, 1))
            bad = np.flatnonzero(tilt >= contract['root_tilt_rad'])
            if float(tilt.max()) != e['metrics']['maximum_root_tilt_rad']:
                raise ValueError('Frozen root tilt metric does not reproduce exactly')
            rows.append(dict(case=label, frame_count=len(t), task_start_s=float(t[start]),
                last_recorded_time_s=float(t[-1]), maximum_root_tilt_rad=float(tilt.max()),
                first_root_tilt_failure_s=float(t[bad[0]]) if len(bad) else None,
                maximum_nonfoot_floor_force_N=float(z['nonfoot_floor_force_N'].max()),
                metrics=e['metrics'], physical_checks=e['physical_checks'],
                episode_sha256=sha(root/'episode.json'), trace_sha256=e['trace_sha256']))
    return dict(schema='b07_duration_matched_idle_comparison.v2', id=a['id'], rows=rows,
        initial_frame_count=a['start_index'], initial_array_equality=comparisons,
        scene_source_contract_handoff_dependencies_equal=True, model_calls_idle=0,
        auditor_sha256=sha(Path(__file__)), thresholds_modified=False,
        scope='Root and loaded-contact counterfactual;not whole-body geometry or isolated drive torque acceptance',
        causal_limit='Stable idle does not isolate controller/contact mechanisms or prove hardware validity')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'idle', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    result = audit(args.model, args.idle)
    raw = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open('x') as f:
        f.write(raw+'\n')
