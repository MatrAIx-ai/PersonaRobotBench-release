"""Metrics for the Task 100 waist/leg coupling check, on synthetic samples.

The check itself runs in Isaac Sim (`tasks/monitor_adjustment/isaac_waist_coupling.py`).
These cases pin what each metric means, including that a window with motion in it does
*not* read as zero: a metric that cannot leave zero cannot certify anything.
"""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks" / "monitor_adjustment"
sys.path[:0] = [str(TASK)]

import coupling_metrics as cm  # noqa: E402

LEGS = {joint: 0.0 for side in ("left", "right") for joint in cm.LEG_JOINTS if joint.startswith(side)}
WAIST = {joint: 0.0 for joint in cm.WAIST_JOINTS}


def sample(t, phase="p", left=(0.0, 0.0, 0.041), right=(0.0, 0.0, 0.041),
           base=(0.0, -0.62), command=(0.0, -0.62), legs=None, targets=None, waist=None):
    return {"t": t, "phase": phase,
            "feet": {"left": list(left), "right": list(right)},
            "base": list(base), "command": list(command),
            "legs": dict(LEGS if legs is None else legs),
            "leg_targets": dict(LEGS if targets is None else targets),
            "waist": dict(WAIST if waist is None else waist)}


def test_a_still_window_reads_zero():
    window = [sample(k / 30) for k in range(5)]
    summary = cm.summarize(window)
    assert summary["feet"]["left"]["horizontal_m"] == pytest.approx(0.0)
    assert summary["feet"]["right"]["vertical_m"] == pytest.approx(0.0)
    assert summary["pelvis_offset_m"] == pytest.approx(0.0)
    assert summary["leg_tracking_error_rad"] == pytest.approx(0.0)
    assert summary["waist_peak_speed_rad_s"] == pytest.approx(0.0)


def test_a_sliding_foot_is_measured_per_side():
    window = [sample(0.0), sample(1 / 30, left=(0.05, 0.0, 0.041))]
    summary = cm.summarize(window)
    assert summary["feet"]["left"]["horizontal_m"] == pytest.approx(0.05)
    assert summary["feet"]["right"]["horizontal_m"] == pytest.approx(0.0)


def test_a_lifted_foot_is_measured_though_it_does_not_slide():
    window = [sample(0.0), sample(1 / 30, right=(0.0, 0.0, 0.051))]
    summary = cm.summarize(window)
    assert summary["feet"]["right"]["horizontal_m"] == pytest.approx(0.0)
    assert summary["feet"]["right"]["vertical_m"] == pytest.approx(0.01)


def test_leg_tracking_error_uses_positional_distance_from_the_command():
    legs = dict(LEGS, **{"left_knee_joint": 0.3})
    window = [sample(0.0, legs=legs)]
    assert cm.summarize(window)["leg_tracking_error_rad"] == pytest.approx(0.3)
    targets = dict(LEGS, **{"left_knee_joint": 0.1})
    window = [sample(0.0, legs=dict(LEGS, **{"left_knee_joint": 0.3}), targets=targets)]
    assert cm.summarize(window)["leg_tracking_error_rad"] == pytest.approx(0.2)


def test_an_uncommanded_leg_joint_is_skipped_instead_of_counted_as_error():
    targets = dict(LEGS, **{"right_ankle_roll_joint": math.nan})
    window = [sample(0.0, targets=targets)]
    assert cm.summarize(window)["leg_tracking_error_rad"] == pytest.approx(0.0)


def test_pelvis_offset_is_measured_against_the_command():
    window = [sample(0.0, base=(0.0, -0.60), command=(0.0, -0.62))]
    assert cm.summarize(window)["pelvis_offset_m"] == pytest.approx(0.02)


def test_waist_travel_and_peak_speed_follow_the_samples():
    angles = [0.0, 0.1, 0.2, 0.4]
    window = [sample(k / 30, waist=dict(WAIST, waist_yaw_joint=a)) for k, a in enumerate(angles)]
    summary = cm.summarize(window)
    assert summary["waist_travel_rad"]["waist_yaw_joint"] == pytest.approx(0.4)
    assert summary["waist_peak_speed_rad_s"] == pytest.approx(0.2 / (1 / 30))


def test_phases_split_into_their_own_windows():
    window = ([sample(k / 30, phase="a") for k in range(3)]
              + [sample(1 + k / 30, phase="b", left=(0.01 * (k + 1), 0.0, 0.041)) for k in range(3)])
    grouped = cm.by_phase(window)
    assert cm.summarize(grouped["a"])["feet"]["left"]["horizontal_m"] == pytest.approx(0.0)
    # drift is measured from the window's first sample (x = 0.01), not from the origin
    assert cm.summarize(grouped["b"])["feet"]["left"]["horizontal_m"] == pytest.approx(0.02)
