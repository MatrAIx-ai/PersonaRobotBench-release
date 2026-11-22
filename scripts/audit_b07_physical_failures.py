"""Read measured failure timing for the same 50 episodes selected for replay.

This is diagnostic evidence, not a replacement checker or automatic attribution
of simulator/contact outcomes to model commands. Frozen thresholds are read
from each retained contract and never changed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_b07_replays import read, select_replay, sha


def timing(values, times, start, threshold):
    bad = np.flatnonzero(values > threshold)
    settled = (times < times[start]) & (times >= times[start]-.5)
    return dict(threshold=float(threshold), full_maximum=float(values.max()),
        task_maximum=float(values[start:].max()),
        initialization_maximum=float(values[:start].max()) if start else None,
        final_half_second_initialization_maximum=float(values[settled].max()) if settled.any() else None,
        first_exceedance_time_s=float(times[bad[0]]) if len(bad) else None,
        first_exceedance_before_task=bool(bad[0] < start) if len(bad) else None,
        task_exceedance_frames=int((values[start:] > threshold).sum()))


def audit(row, qualified):
    receipt, episode, video, render = select_replay(row, qualified)
    e = read(episode)
    root = episode.parent
    c = read(root/'frozen_contract.json')
    with np.load(root/'measured_state.npz', allow_pickle=False) as z:
        t = z['time_s']; q = z['joint_position_rad']; v = z['joint_velocity_rad_s']
        start = e['start_index']; names = list(map(str, z['joint_names']))
        if not all(np.isfinite(value).all() for value in [t, q, v]) or not (np.diff(t) > 0).all():
            raise ValueError('Nonfinite or nonmonotonic measurements')
        if names != e['joint_names'] or not 0 < start < len(t):
            raise ValueError('Joint order or task clock binding failed')
        if sha(root/'measured_state.npz') != e['trace_sha256']:
            raise ValueError('Trace binding failed')
        limits = np.asarray(e['joint_limits_rad'])
        excess = np.maximum(np.maximum(limits[:, 0]-q, q-limits[:, 1]), 0)
        caps = np.asarray(e['provenance']['joint_max_velocities_rad_s'])
        speed_excess = np.maximum(np.abs(v)-caps, 0)
        peak_frame, peak_speed_joint = np.unravel_index(np.argmax(speed_excess), speed_excess.shape)
        speed_diagnostic = dict(joint=names[peak_speed_joint], time_s=float(t[peak_frame]),
            measured_velocity_rad_s=float(v[peak_frame, peak_speed_joint]),
            configured_cap_rad_s=float(caps[peak_speed_joint]),
            measured_position_rad=float(q[peak_frame, peak_speed_joint]),
            commanded_position_rad=float(z['commanded_joint_position_rad'][peak_frame, peak_speed_joint]),
            previous_pose_finite_difference_rad_s=float((q[peak_frame, peak_speed_joint]-q[peak_frame-1, peak_speed_joint])/(t[peak_frame]-t[peak_frame-1])) if peak_frame else None,
            scope='Solver-reported velocity and pose difference are separate diagnostics; neither is isolated motor torque.')
        quat = z['root_quaternion_wxyz']
        if not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-6, rtol=0):
            raise ValueError('Non-unit measured root quaternion')
        tilt = np.arccos(np.clip(1-2*(quat[:, 1]**2+quat[:, 2]**2), -1, 1))
        checks = dict(joint_limit_excess_rad=timing(excess.max(axis=1), t, start, c['joint_tolerance_rad']),
            speed_cap_excess_rad_s=timing(speed_excess.max(axis=1), t, start, 1e-6),
            root_tilt_rad=timing(tilt, t, start, c['root_tilt_rad']))
        for key in ['loaded_hand_penetration_m', 'loaded_robot_environment_penetration_m', 'loaded_object_environment_penetration_m']:
            if key in z:
                checks[key] = timing(z[key], t, start, c['loaded_penetration_m'])
        peak_joint = np.argmax(excess[start:].max(axis=0))
        initial = read(root/'initial_placement_gate.json') if (root/'initial_placement_gate.json').is_file() else None
        return dict(id=row['id'], episode=str(episode), episode_sha256=sha(episode),
            trace_sha256=e['trace_sha256'], render_receipt=str(receipt), frame_count=len(t),
            task_start_time_s=float(t[start]), measured_checks=checks,
            peak_speed_diagnostic=speed_diagnostic,
            maximum_task_joint_excess_joint=names[peak_joint],
            recorded_initial_gate_passed=initial.get('passed') if initial else None,
            recorded_physical_checks=e.get('physical_checks'), reported_physical_quality=e.get('physical_quality'),
            archived_physical_evidence_gaps=e.get('physical_quality_missing'),
            settled_initialization_threshold_breaches=[key for key, value in checks.items()
                if value['final_half_second_initialization_maximum'] is not None
                and value['final_half_second_initialization_maximum'] > value['threshold']],
            drive_effort='UNVERIFIED_PROJECTED_REACTIONS_ARE_NOT_ISOLATED_DRIVE_TORQUE',
            failure_attribution='REQUIRES_ENGINEERING_AND_MODEL_REVIEW',
            limitations=['Measurements do not isolate contact/solver/controller causes.',
                'Initialization timing is not a rerun decision without inspecting the recorded gate and driver.',
                'Archived evidence gaps may have subsequent evidence; auxiliary traces do not certify this trace.'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory', type=Path, required=True)
    p.add_argument('--qualified-scenes', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    qualified = {r['id']: r['qualified_episode_paths'] for r in read(a.qualified_scenes)}
    results = []
    for row in read(a.inventory):
        try:
            results.append(audit(row, qualified[row['id']]))
        except Exception as error:
            results.append(dict(id=row['id'], error=f'{type(error).__name__}: {error}'))
    summary = dict(schema='b07_measured_failure_timing.v1', ids=len(results),
        errors=[r for r in results if 'error' in r],
        settled_initialization_breach_id_counts=dict(Counter(k for r in results for k in r.get('settled_initialization_threshold_breaches', []))),
        task_breach_id_counts=dict(Counter(k for r in results for k, v in r.get('measured_checks', {}).items() if v['task_exceedance_frames'])),
        auditor_sha256=sha(Path(__file__)), replay_selector_sha256=sha(Path(__file__).with_name('audit_b07_replays.py')),
        inventory_sha256=sha(a.inventory), qualified_scenes_sha256=sha(a.qualified_scenes),
        new_model_calls=0, new_physics_steps=0, thresholds_modified=False, scores_modified=False)
    for name, data in [('per_id.private.json', results), ('summary.json', summary)]:
        (a.output/name).write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
