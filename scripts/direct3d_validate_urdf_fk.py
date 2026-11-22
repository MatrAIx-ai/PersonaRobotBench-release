#!/usr/bin/env python3
"""Independently compare retarget MJCF link poses with URDF forward kinematics.

This checks root frames and named joint mapping before simulator import. It
does not validate converted USD, renderer synchronization, or Isaac replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

from robotic_grounding.retarget.data_logger import ManoSharpaData


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(attempt: Path, v2d_root: Path) -> dict:
    assets = v2d_root / "robotic_grounding/source/robotic_grounding/robotic_grounding/assets"
    motion = ManoSharpaData.from_parquet(str(attempt / "processed"))
    report = {
        "sequence_id": motion.sequence_id, "status": "PASS",
        "validation": "original URDF FK versus saved V2D retarget MJCF physical-link poses",
        "position_tolerance_m": 1e-5, "rotation_tolerance_rad": 1e-4,
        "source_files": [{"path": str(p.resolve()), "sha256": sha256(p)}
                         for p in sorted((attempt / "processed").rglob("*.parquet"))],
        "hands": {},
    }
    for side in ("left", "right"):
        urdf = assets / f"urdfs/sharpawave/{side}_sharpa_wave.urdf"
        mjcf = assets / f"xmls/sharpawave/{side}_sharpawave.xml"
        model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
        fk_data = model.createData()
        frame_names = getattr(motion, f"{side}_robot_frame_names")
        recorded = np.asarray(getattr(motion, f"robot_{side}_frames"))
        tree = ET.parse(urdf).getroot()
        all_links = [node.attrib["name"] for node in tree.findall("link")]
        links = [name for name in all_links if name in frame_names]
        skipped = [name for name in all_links if name not in frame_names]
        child_joint_type = {node.find("child").attrib["link"]: node.attrib["type"]
                            for node in tree.findall("joint")}
        # MJCF keeps elastomer geometry and fingertip sites inside distal links;
        # the URDF makes them separate fixed links. Do not claim those were
        # directly compared against identically named recorded link frames.
        assert all(child_joint_type.get(name) == "fixed" for name in skipped)
        assert len(links) == 23, "Expected palm plus 22 articulated link frames"
        pos = np.asarray(getattr(motion, f"robot_{side}_wrist_position"))
        quat = np.asarray(getattr(motion, f"robot_{side}_wrist_wxyz"))
        joints = np.asarray(getattr(motion, f"robot_{side}_finger_joints"))
        names = getattr(motion, f"{side}_robot_finger_joint_names")
        assert all(model.existJointName(name) for name in names)
        max_position = max_rotation = 0.0
        for i in range(len(pos)):
            q = pin.neutral(model)
            q[:3] = pos[i]
            q[3:7] = quat[i, [1, 2, 3, 0]]  # source wxyz to Pinocchio xyzw
            for j, name in enumerate(names):
                q[model.joints[model.getJointId(name)].idx_q] = joints[i, j]
            pin.forwardKinematics(model, fk_data, q)
            pin.updateFramePlacements(model, fk_data)
            for name in links:
                actual = fk_data.oMf[model.getFrameId(name)]
                expected = recorded[i, frame_names.index(name)]
                position_error = float(np.linalg.norm(actual.translation - expected[:3]))
                rotation_error = float((Rotation.from_matrix(actual.rotation).inv()
                                        * Rotation.from_quat(expected[3:], scalar_first=True)).magnitude())
                if not np.isfinite([position_error, rotation_error]).all():
                    raise ValueError("Nonfinite FK comparison")
                max_position = max(max_position, position_error)
                max_rotation = max(max_rotation, rotation_error)
        passed = max_position <= report["position_tolerance_m"] and max_rotation <= report["rotation_tolerance_rad"]
        report["hands"][side] = {
            "status": "PASS" if passed else "FAIL", "frames": len(pos),
            "compared_articulated_body_links": len(links), "physical_link_names": links,
            "uncompared_fixed_geometry_or_marker_links": skipped,
            "named_finger_joints": len(names),
            "maximum_position_discrepancy_m": max_position,
            "maximum_rotation_discrepancy_rad": max_rotation,
            "urdf": {"path": str(urdf.resolve()), "sha256": sha256(urdf)},
            "retarget_mjcf": {"path": str(mjcf.resolve()), "sha256": sha256(mjcf)},
        }
        if not passed:
            report["status"] = "FAIL"
    body_pos = np.asarray(motion.object_body_position)[:, 0]
    body_q = np.asarray(motion.object_body_wxyz)[:, 0]
    root_q = Rotation.from_rotvec(motion.object_root_axis_angle).as_quat(scalar_first=True)
    report["rigid_object_root_vs_body0"] = {
        "position_max_component_difference_m": float(np.abs(np.asarray(motion.object_root_position) - body_pos).max()),
        "quaternion_max_component_difference": float(np.minimum(np.abs(root_q - body_q).max(1),
                                                                 np.abs(root_q + body_q).max(1)).max()),
    }
    report["limitations"] = ["Original URDF verification only; converted USD has not been verified by this function.",
                             "Does not prove render visibility, renderer state updates, or physical feasibility."]
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--v2d-root", type=Path, default=Path(__file__).resolve().parents[2] / "video_to_data")
    args = parser.parse_args()
    report = validate(args.attempt, args.v2d_root)
    (args.attempt / "urdf_fk_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "hands": {
        side: {k: v for k, v in value.items() if k not in ("physical_link_names", "urdf", "retarget_mjcf")}
        for side, value in report["hands"].items()}}, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
