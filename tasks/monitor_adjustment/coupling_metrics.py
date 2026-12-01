"""Measured waist/leg coupling: what the feet and the leg joints do while the torso moves.

Input is the sample list written by `isaac_waist_coupling.py` during a real Isaac Sim run:
one entry per physics step, with the feet's world positions, the pelvis against its
command, the leg joints against their commanded targets, and the waist angles. Pure
arithmetic so the metrics can be pinned on the CPU.
"""
import math

LEG_JOINTS = tuple(f"{side}_{joint}_joint" for side in ("left", "right")
                   for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"))
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")


def by_phase(samples):
    """Samples grouped by their phase label, in first-seen order."""
    grouped = {}
    for sample in samples:
        grouped.setdefault(sample["phase"], []).append(sample)
    return grouped


def summarize(samples):
    """How far the feet slid, the pelvis moved, the legs lagged and the waist turned."""
    if not samples:
        return {"samples": 0, "duration_s": 0.0, "feet": {}, "pelvis_offset_m": 0.0,
                "leg_tracking_error_rad": 0.0, "waist_travel_rad": {}, "waist_peak_speed_rad_s": 0.0}
    first = samples[0]
    feet = {}
    for side in ("left", "right"):
        start = first["feet"][side]
        feet[side] = {
            "horizontal_m": max(math.hypot(s["feet"][side][0] - start[0], s["feet"][side][1] - start[1])
                                for s in samples),
            "vertical_m": max(abs(s["feet"][side][2] - start[2]) for s in samples),
        }
    pelvis = max(math.hypot(s["base"][0] - s["command"][0], s["base"][1] - s["command"][1]) for s in samples)
    error = 0.0
    for sample in samples:
        for joint in LEG_JOINTS:
            actual, target = sample["legs"].get(joint), sample["leg_targets"].get(joint)
            if actual is None or target is None or not (math.isfinite(actual) and math.isfinite(target)):
                continue
            error = max(error, abs(actual - target))
    travel, speed = {}, 0.0
    for joint in WAIST_JOINTS:
        values = [(s["t"], s["waist"][joint]) for s in samples
                  if joint in s.get("waist", {}) and math.isfinite(s["waist"][joint])]
        if not values:
            continue
        travel[joint] = max(v for _, v in values) - min(v for _, v in values)
        for (t0, v0), (t1, v1) in zip(values, values[1:]):
            if t1 > t0:
                speed = max(speed, abs(v1 - v0) / (t1 - t0))
    return {"samples": len(samples), "duration_s": samples[-1]["t"] - samples[0]["t"], "feet": feet,
            "pelvis_offset_m": pelvis, "leg_tracking_error_rad": error,
            "waist_travel_rad": travel, "waist_peak_speed_rad_s": speed}
