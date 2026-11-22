"""Bind the two-rate fixed-action diagnostic to its retained model episode."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_b07_astra_evidence import canonical, read, sha


def summarize(folder):
    e = read(folder/'episode.json')
    if e['status'] != 'MEASURED_RETAINED_ACTION_ENGINEERING_REPLAY' or e['model_calls'] or e['completed_model_turns']:
        raise ValueError('Expected measured engineering replay with no fresh inference')
    if sha(folder/'measured_state.npz') != e['trace_sha256'] or sha(folder/'asset_scene.usdc') != e['asset_scene_sha256']:
        raise ValueError('Measured replay binding mismatch')
    if canonical(read(folder/'frozen_contract.json')) != e['contract_sha256']:
        raise ValueError('Contract binding mismatch')
    source = Path(e['source_model_episode'])
    if sha(source) != e['source_model_episode_sha256']:
        raise ValueError('Historical episode binding mismatch')
    old = read(source)
    if len(e['actions']) != 1 or e['actions'][0]['action'] != old['actions'][0]['action']:
        raise ValueError('Only the first retained action is allowed')
    with np.load(folder/'measured_state.npz', allow_pickle=False) as z:
        times, q, v = z['time_s'], z['joint_position_rad'], z['joint_velocity_rad_s']
        limits = np.asarray(e['joint_limits_rad']); caps = np.asarray(e['provenance']['joint_max_velocities_rad_s'])
        excess = np.maximum(np.abs(v)-caps, 0)
        bad = np.flatnonzero(excess.max(axis=1)>1e-6)
        result = dict(physics_hz=e['explicit_physics_hz'], frames=len(times), start_index=e['start_index'],
            episode_sha256=sha(folder/'episode.json'), trace_sha256=e['trace_sha256'],
            source_scene_sha256=e['source_scene_sha256'], contract_sha256=e['contract_sha256'],
            source_model_episode_sha256=e['source_model_episode_sha256'], source_action_sha256=e['source_action_sha256'],
            velocity_caps=e['provenance']['joint_max_velocities_rad_s'], effort_caps=e['provenance']['joint_max_efforts_Nm'],
            joint_limits=e['joint_limits_rad'], solver=e['provenance']['robot_solver_iterations'],
            first_speed_exceedance_s=float(times[bad[0]]) if len(bad) else None,
            maximum_speed_excess_rad_s=float(excess.max()),
            maximum_joint_limit_excess_rad=float(np.maximum(np.maximum(limits[:, 0]-q, q-limits[:, 1]), 0).max()),
            recorded_physical_checks=e['physical_checks'], new_model_calls=0,
            source_scene_unchanged=e['source_scene_unchanged'])
        if e['explicit_physics_hz'] == 240:
            with np.load(source.parent/'measured_state.npz', allow_pickle=False) as original:
                end = np.searchsorted(times, e['actions'][0]['end_s']+1e-7, side='right')
                fields = ['time_s', 'joint_position_rad', 'joint_velocity_rad_s', 'commanded_joint_position_rad',
                    'root_position_m', 'root_quaternion_wxyz', 'object_position_m', 'object_quaternion_wxyz']
                result['historical_reproduction_frames'] = int(end)
                result['historical_reproduction_exact_arrays'] = {k:bool(np.array_equal(z[k][:end], original[k][:end])) for k in fields}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    rows = [summarize(a.input/f'hz_{hz}') for hz in [240, 480]]
    keys = ['source_scene_sha256', 'contract_sha256', 'source_model_episode_sha256', 'source_action_sha256',
        'velocity_caps', 'effort_caps', 'joint_limits', 'solver']
    matches = {key:rows[0][key] == rows[1][key] for key in keys}
    if not all(matches.values()):
        raise ValueError('Uncontrolled configuration differences: '+str(matches))
    for row in rows:
        for key in ['velocity_caps', 'effort_caps', 'joint_limits']:
            row.pop(key)
    result = dict(schema='b07_fixed_action_two_rate_comparison.v1', fixed_inputs_equal=matches, runs=rows,
        historical_240hz_reproduced_exactly=all(rows[0]['historical_reproduction_exact_arrays'].values()),
        scope='First retained Astra action plus the same 1.1 second terminal hold. No fresh inference;not full task replay.',
        interpretation='Measured numerical-response comparison only; no isolated torque or complete physical-quality claim.',
        auditor_sha256=sha(Path(__file__)), new_model_calls=0, thresholds_modified=False)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
