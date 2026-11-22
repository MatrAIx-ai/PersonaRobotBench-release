"""Check the driver's contract against a live Isaac Lab dump; CPU only.

Inputs are a v2d_g1_isaaclab_reference.py directory and a v2d_g1_walk_control.py
run at the same command. Three layers, each against measured data:
1. Static: joint order, default pose, gains, limits, mass, timing, read back
   from the running driver versus the running Isaac Lab env.
2. Observation layout: each slice of the observation vectors Isaac Lab's own
   ObservationManager produced is rebuilt from independently logged state with
   the driver's conventions (including its quaternion-to-rotation function).
3. Rollout: steady-state per-joint mean/std, speed and height, driver vs Lab.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from v2d_g1_walk_control import ACTION_SCALE, DECIMATION, PHYSICS_DT, POLICY_JOINTS, rotation

STEADY_FROM_S = 4.


def close(a, b, atol=1e-5):
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), atol=atol))


def static_checks(contract, report):
    readback = report['readback']
    checks = dict(
        policy_order_equals_lab_order=POLICY_JOINTS == contract['joint_names'] == contract['action_joint_names'],
        driver_sim_order_equals_lab_order=report['joint_names'] == contract['joint_names'],
        default_pose=close(report['default_joint_positions'], contract['default_joint_pos']),
        action_offset_is_default_pose=close(contract['action_offset'], contract['default_joint_pos']),
        action_scale=contract['action_scale'] == ACTION_SCALE == report['action_scale'],
        stiffness=close(readback['stiffness'], contract['stiffness']),
        damping=close(readback['damping'], contract['damping']),
        armature=close(readback['armature'], contract['armature']),
        effort_limit=close(readback['max_effort'], contract['effort_limit']),
        velocity_limit=close(readback['max_velocity'], contract['velocity_limit'], atol=1e-3),
        total_mass=close(readback['total_mass_kg'], sum(contract['body_mass']), atol=1e-3),
        physics_dt=close(contract['physics_dt'], PHYSICS_DT), decimation=contract['decimation'] == DECIMATION,
        policy_dt=close(contract['step_dt'], report['policy_dt']),
        body_set=sorted(p.rsplit('/', 1)[-1] for p in report['body_paths']) == sorted(contract['body_names']),
        observation_terms=[f"{n}:{d[0]}" for n, d in zip(contract['observation_terms'], contract['observation_term_dims'])] == [
            'base_lin_vel:3', 'base_ang_vel:3', 'projected_gravity:3', 'velocity_commands:3',
            'joint_pos:37', 'joint_vel:37', 'actions:37'])
    return checks


def observation_checks(contract, rows, observations, actions):
    """observations[k] was computed from the state logged after step k-1."""
    default = np.array(contract['default_joint_pos'])
    error = {key: 0. for key in ('base_lin_vel', 'base_ang_vel', 'projected_gravity', 'velocity_commands',
                                 'joint_pos', 'joint_vel', 'actions')}
    for k in range(1, len(rows)):
        row, obs = rows[k-1], observations[k]
        x, y, z, w = row['root_quaternion']  # Isaac Lab 3 stores xyzw (default_root_state 0,0,0,1)
        transposed = rotation((w, x, y, z)).T
        rebuilt = dict(base_lin_vel=row['root_lin_vel_b'], base_ang_vel=row['root_ang_vel_b'],
                       projected_gravity=transposed@np.array([0., 0., -1.]), velocity_commands=row['command'],
                       joint_pos=np.array(row['joint_positions'])-default, joint_vel=row['joint_velocities'],
                       actions=actions[k-1])
        slices = dict(base_lin_vel=(0, 3), base_ang_vel=(3, 6), projected_gravity=(6, 9), velocity_commands=(9, 12),
                      joint_pos=(12, 49), joint_vel=(49, 86), actions=(86, 123))
        for name, (low, high) in slices.items():
            error[name] = max(error[name], float(np.abs(obs[low:high]-np.asarray(rebuilt[name])).max()))
    return error


def rollout_comparison(contract, rows, trace, report):
    order = [report['joint_names'].index(name) for name in contract['joint_names']]

    def steady(items, key, select=None):
        data = np.array([r[key] for r in items if r['t'] >= STEADY_FROM_S])
        return data if select is None else data[:, select]

    lab_q, driver_q = steady(rows, 'joint_positions'), steady(trace, 'joint_positions', order)
    lab_xyz, driver_xyz = steady(rows, 'root_position'), steady(trace, 'root_position')
    speed = lambda xyz, seconds: float(np.linalg.norm(xyz[-1, :2]-xyz[0, :2])/seconds)
    seconds = lambda items: items[-1]['t']-next(r['t'] for r in items if r['t'] >= STEADY_FROM_S)
    worst = int(np.abs(lab_q.mean(0)-driver_q.mean(0)).argmax())
    return dict(
        joint_mean_max_abs_diff_rad=float(np.abs(lab_q.mean(0)-driver_q.mean(0)).max()),
        joint_mean_worst_joint=contract['joint_names'][worst],
        joint_std_correlation=float(np.corrcoef(lab_q.std(0), driver_q.std(0))[0, 1]),
        joint_std_max_abs_diff_rad=float(np.abs(lab_q.std(0)-driver_q.std(0)).max()),
        lab_speed_m_s=speed(lab_xyz, seconds(rows)), driver_speed_m_s=speed(driver_xyz, seconds(trace)),
        lab_root_z_m=float(lab_xyz[:, 2].mean()), driver_root_z_m=float(driver_xyz[:, 2].mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    contract = json.loads((a.reference/'contract.json').read_text())
    rows = json.loads((a.reference/'rollout.json').read_text())
    rollout = np.load(a.reference/'rollout.npz')
    report = json.loads((a.run/'verification.json').read_text())
    trace = json.loads((a.run/'trace.json').read_text())
    static = static_checks(contract, report)
    observation = observation_checks(contract, rows, rollout['observations'], rollout['actions'])
    result = dict(static=static, static_pass=all(static.values()), observation_rebuild_max_abs_error=observation,
                  observation_pass=max(observation.values()) < 1e-4, rollout=rollout_comparison(contract, rows, trace, report))
    print(json.dumps(result, indent=2))
    if a.out:
        a.out.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
