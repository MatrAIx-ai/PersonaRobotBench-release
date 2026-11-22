"""Offline drive continuity and posture metrics from measured episode evidence."""
import numpy as np


def assess(trace, commands, control='baseline', dt=1/120):
    names=[n for n in trace[0]['joints'] if ('shoulder' in n or 'elbow' in n or 'wrist' in n or n=='waist_yaw_joint')]
    targets=np.array([[row['joint_targets_rad'][n] for n in names] for row in commands])
    actual=np.array([[row['joints'][n] for n in names] for row in trace])
    velocity=np.diff(targets,axis=0)/dt
    acceleration=np.diff(velocity,axis=0)/dt
    def peak(a):
        return float(np.max(np.abs(a))) if a.size else 0.
    final_error=float(np.max(np.abs(actual[-1]-actual[0])))
    wrist_names=[n for n in names if n.startswith('right_wrist')]
    wrist_ids=[names.index(n) for n in wrist_names]
    checks={
        'finite_commands':bool(np.isfinite(targets).all()),
        'arm_and_waist_target_speed_at_most_0_7_rad_s':bool(peak(velocity)<=.70001),
        'neutral_idle_wrist_targets':bool(np.max(np.abs(targets[:,wrist_ids]))<.01),
        'return_to_initial_arms_for_completed_delivery':control not in ('baseline','wrong_drink') or final_error<.03,
    }
    return {'checks':checks,'passed':all(checks.values()),
            'max_target_step_rad':float(np.max(np.abs(np.diff(targets,axis=0)))),
            'max_target_speed_rad_s':float(peak(velocity)),
            'max_target_acceleration_rad_s2':float(peak(acceleration)),
            'final_vs_initial_arm_and_waist_error_rad':final_error,
            'measured_joint_ranges_rad':{n:[float(actual[:,i].min()),float(actual[:,i].max())] for i,n in enumerate(names)},
            'scope':'Position and speed continuity, neutral idle wrists and return to rest; not human ergonomics, torque feasibility, or whole-body balance certification.'}
