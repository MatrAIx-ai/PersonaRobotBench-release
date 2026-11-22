#!/usr/bin/env python3
"""Measure newly retargeted V2D robot motion; no quality score is fabricated."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from robotic_grounding.retarget.data_logger import ManoSharpaData
from robotic_grounding.retarget.retarget_utils import setup_sharpa_kinematics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    args = parser.parse_args()
    motion = ManoSharpaData.from_parquet(str(args.attempt / "processed"))
    report = {"sequence_id": motion.sequence_id, "fps": motion.fps, "hands": {}}
    for side in ("right", "left"):
        kin = setup_sharpa_kinematics(side)
        q = np.asarray(getattr(motion, f"robot_{side}_finger_joints"))
        actual_names = getattr(motion, f"{side}_robot_finger_joint_names")
        expected_names = list(kin.robot_finger_joint_names.values())
        assert actual_names == expected_names
        lower, upper = kin.robot.model.lowerPositionLimit[7:], kin.robot.model.upperPositionLimit[7:]
        exceeds = np.maximum(np.maximum(lower - q, q - upper), 0)
        errors = np.asarray(getattr(motion, f"robot_{side}_frame_task_errors"))
        tasks = getattr(motion, f"{side}_robot_frame_task_names")
        tips = errors[:, [i for i, name in enumerate(tasks) if "tip" in name]]
        iterations = np.asarray(getattr(motion, f"robot_{side}_num_optimization_iterations"))
        velocity = np.diff(q, axis=0) * motion.fps
        assert np.isfinite(errors).all() and np.isfinite(q).all()
        report["hands"][side] = {
            "frames": len(q), "finger_joints": len(actual_names),
            "joint_names_match_v2d_robot": True,
            "maximum_joint_limit_violation_radians": float(exceeds.max()),
            "joint_limit_violating_frames_over_1e_5_radians": int((exceeds > 1e-5).any(axis=1).sum()),
            "frame_task_position_error_meters": {"median": float(np.median(errors)),
                                                 "p95": float(np.percentile(errors, 95)), "max": float(errors.max())},
            "fingertip_task_position_error_meters": {"median": float(np.median(tips)),
                                                     "p95": float(np.percentile(tips, 95)), "max": float(tips.max())},
            "frames_at_max_ik_iterations_100": int((iterations >= 100).sum()),
            "maximum_finger_velocity_radians_per_second": float(np.abs(velocity).max()),
        }
    report["limitations"] = [
        "Position errors use upstream Pink SE(3) task-error translation norms, not a calibrated research metric.",
        "Upstream convergence checks change in task error, not zero absolute error.",
        "This audit does not certify contact stability, collision avoidance, physical executability, or Isaac replay.",
    ]
    (args.attempt / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
