"""Independent measured-state walking criteria for the free-base Unitree G1.

Ported from b09_walking_score.py (`b09_upright_contact_walking_v1`). Every term
keeps its H1 definition and value except those listed in ADAPTED_TERMS. Two
additions only make the checker stricter: `complete_g1_articulation`, and
`free_base_physics` also requires that no joint anchors the robot to the world.

Scoped task: a free-base G1 walks forward on level ground for at least 8 s.
It does not establish Gait3D video fidelity, identity, cadence or source persona.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

VERSION = 'v2d_g1_upright_contact_walking_v1'
# Root height is the one term the H1 body defines. H1's .75-1.35 m band is
# -16.7%/+50% about its measured walking root height; G1 keeps those fractions
# about its own. Both means are t>=2 s over a passing forward control:
# H1 B09 h1_interface_positive (trace sha256 d0c7e712...), G1 controls/forward_walk.
H1_ROOT_BAND_M = (.75, 1.35)
H1_WALKING_ROOT_M = .8999
G1_WALKING_ROOT_M = .6305
ROOT_SCALE = G1_WALKING_ROOT_M/H1_WALKING_ROOT_M
THRESHOLDS = dict(min_duration_s=8., min_forward_m=1., max_lateral_m=.6,
    root_height_min_m=round(H1_ROOT_BAND_M[0]*ROOT_SCALE, 3), root_height_max_m=round(H1_ROOT_BAND_M[1]*ROOT_SCALE, 3),
    upright_cos_min=.85,
    min_stable_fraction=.98, contact_min_N=20., min_supported_fraction=.90,
    min_stance_entries_each=3, min_swing_entries_each=3, min_alternations=5,
    min_foot_height_range_m=.015, max_loaded_foot_median_speed_m_s=.20,
    max_root_step_m=.08, max_joint_velocity_rad_s=30., max_sample_gap_s=.025)
ADAPTED_TERMS = {
    'root_height_min_m': 'H1 .75 m scaled by measured G1/H1 walking root height (.6305/.8999).',
    'root_height_max_m': 'H1 1.35 m scaled by measured G1/H1 walking root height (.6305/.8999).'}
EXPECTED_DOFS = 37
EXPECTED_BODIES = 44
FEET = ('left_ankle_roll_link', 'right_ankle_roll_link')


def sustained_runs(states, minimum=3):
    """(state, start, end) runs of at least 60 ms; single-sample contact chatter is excluded."""
    runs, last, start = [], None, 0
    for i, state in enumerate(list(states)+[None]):
        if state != last:
            if last is not None and i-start >= minimum:
                runs.append((last, start, i))
            last, start = state, i
    return runs


def score(trace, report):
    T = THRESHOLDS
    checks = {}
    metrics = {}
    try:
        assert len(trace) > 2
        rows = [r for r in trace if r['t'] >= 2.]
        t = np.array([r['t'] for r in rows])
        dt = np.diff(t)
        xyz = np.array([r['root_position'] for r in rows])
        q = np.array([r['root_quaternion_wxyz'] for r in rows])
        feet = np.array([r['foot_positions'] for r in rows])
        force = np.array([r['foot_contact_forces'] for r in rows])
        jv = np.array([r['joint_velocities'] for r in rows])
        checks['finite_measured_states'] = bool(all(np.isfinite(x).all() for x in [t, xyz, q, feet, force, jv]))
        checks['dense_monotonic_measurements'] = bool(np.all(dt > 0) and max(dt) <= T['max_sample_gap_s'])
        checks['unit_quaternions'] = bool(np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-4))
        checks['free_base_physics'] = (report.get('gravity_m_s2') == 9.81 and report.get('world_anchored_joints') == 0
                                       and report.get('root_pose_writes_after_initialization') == 0)
        checks['actual_controller_invocations'] = rows[-1]['policy_calls'] > rows[0]['policy_calls']
        paths = report.get('feet_paths', [])
        checks['complete_g1_articulation'] = (
            len(report.get('joint_names', [])) == EXPECTED_DOFS == jv.shape[1]
            and len(report.get('body_paths', [])) == EXPECTED_BODIES == len(rows[0]['body_positions'])
            and tuple(p.rsplit('/', 1)[-1] for p in paths) == FEET)
        upright = 1-2*(q[:, 1]**2+q[:, 2]**2)
        stable = (xyz[:, 2] >= T['root_height_min_m'])&(xyz[:, 2] <= T['root_height_max_m'])&(upright >= T['upright_cos_min'])
        contact = force[:, :, 2] > T['contact_min_N']
        states = [sustained_runs(contact[:, foot].tolist()) for foot in range(2)]
        entries = [sum(s for s, _, _ in runs) for runs in states]
        swings = [sum(not s for s, _, _ in runs) for runs in states]
        starts = sorted((start, f) for f, runs in enumerate(states) for s, start, _ in runs if s)
        alternations = sum(starts[i][1] != starts[i-1][1] for i in range(1, len(starts)))
        speed = np.linalg.norm(np.diff(feet, axis=0)[:, :, :2], axis=2)/dt[:, None]
        med = []
        for f in range(2):
            loaded = contact[:-1, f]&contact[1:, f]
            med.append(float(np.median(speed[loaded, f])) if loaded.any() else 1e9)
        metrics = dict(duration_s=float(t[-1]-t[0]), forward_m=float(xyz[-1, 0]-xyz[0, 0]),
            lateral_m=float(abs(xyz[-1, 1]-xyz[0, 1])), stable_fraction=float(stable.mean()),
            supported_fraction=float(contact.any(axis=1).mean()), stance_entries=entries, swing_entries=swings,
            alternations=alternations, foot_height_range_m=np.ptp(feet[:, :, 2], axis=0).tolist(),
            loaded_foot_median_speed_m_s=med, max_root_step_m=float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).max()),
            max_joint_velocity_rad_s=float(np.abs(jv).max()), root_height_range_m=[float(xyz[:, 2].min()), float(xyz[:, 2].max())],
            min_upright_cos=float(upright.min()))
        checks.update(
            sustained_duration=metrics['duration_s'] >= T['min_duration_s'],
            forward_locomotion=metrics['forward_m'] >= T['min_forward_m'],
            bounded_lateral_drift=metrics['lateral_m'] <= T['max_lateral_m'],
            upright_stable=metrics['stable_fraction'] >= T['min_stable_fraction'],
            supported_body=metrics['supported_fraction'] >= T['min_supported_fraction'],
            alternating_stance=min(entries) >= T['min_stance_entries_each'] and alternations >= T['min_alternations'],
            alternating_swing=min(swings) >= T['min_swing_entries_each'],
            feet_leave_ground=min(metrics['foot_height_range_m']) >= T['min_foot_height_range_m'],
            stance_not_sliding=max(med) <= T['max_loaded_foot_median_speed_m_s'],
            no_base_jumps=metrics['max_root_step_m'] <= T['max_root_step_m'],
            bounded_joint_velocity=metrics['max_joint_velocity_rad_s'] <= T['max_joint_velocity_rad_s'])
    except (KeyError, ValueError, IndexError, AssertionError, TypeError) as e:
        checks['valid_measured_trace'] = False
        metrics['error'] = repr(e)
    checks = {key: bool(value) for key, value in checks.items()}
    return dict(version=VERSION, outcome='PASS' if checks and all(checks.values()) else 'FAIL',
        checks=checks, metrics=metrics, thresholds=THRESHOLDS, adapted_terms=ADAPTED_TERMS,
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Authored level-ground forward walking on a free-base G1 only; source fidelity and source persona NOT_VALIDATED')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    a = p.parse_args()
    result = score(json.loads((a.run/'trace.json').read_text()), json.loads((a.run/'verification.json').read_text()))
    result['trace_sha256'] = hashlib.sha256((a.run/'trace.json').read_bytes()).hexdigest()
    (a.run/'walking_results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
