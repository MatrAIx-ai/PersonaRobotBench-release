"""Candidate CPU interface: native right-palm IK from complete measured joints.

Only the pelvis-to-palm joint path affects fixed-base palm FK. Off-path finger,
leg and left-arm measurements remain intact and have explicit limit diagnostics.
Strict IK requires in-bound measured path coordinates. Optional command-seeded
IK uses valid previously issued arm targets solely for optimizer initialization.
Every held path coordinate and every returned target obeys the original bounds.
This helper performs no actuation or change to the frozen Astra interface.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from arctic_g1_kinematics import AXES, NativeKinematics, load_candidate, matrix_pose, pose_matrix, rigid_matrix, rotation_error

VERSION = "arctic.g1_measured_right_arm_ik/1"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class InvolvedJointLimitError(ValueError):
    def __init__(self, measurement):
        self.measurement = measurement
        names = [row["name"] for row in measurement["path_limit_violations"]]
        super().__init__("Measured palm-path joint exceeds unchanged native bounds: " + ", ".join(names))


class MeasuredRightArmIK:
    def __init__(self, native):
        if native.palm_body not in native.paths:
            raise ValueError("The native graph has no declared palm path")
        path = native.paths[native.palm_body]
        rows, limits = [], {}
        for joint, _ in path:
            row = {key: copy.deepcopy(joint[key]) for key in ("name", "body0", "body1", "kind", "frame0")}
            # NativeKinematics stores frame1 inverse; recover the actual local
            # frame rather than replacing a fixed mount by an identity frame.
            row["frame1"] = np.linalg.inv(joint["frame1_inverse"])
            if joint["kind"] == "revolute":
                row["axis"] = joint["axis"]
                limits[joint["name"]] = native.limits[joint["name"]]
            rows.append(row)
        if set(native.arm_joints) - set(limits):
            raise ValueError("Every adjustable arm DOF must lie on the native palm path")
        self.native_limits = copy.deepcopy(native.limits)
        self.path_names = tuple(limits)
        self.excluded_names = tuple(name for name in native.limits if name not in limits)
        self.model = NativeKinematics(base_body=native.base_body, world_from_base=native.world_from_base,
            joints=rows, limits=limits, arm_joints=native.arm_joints, palm_body=native.palm_body)
        self.model.provenance = {**native.provenance, "interface": VERSION,
            "joint_graph_scope": "Exact native pelvis-to-right-palm path, including fixed joint frames",
            "path_joint_names": list(self.path_names), "excluded_joint_names": list(self.excluded_names),
            "native_bounds_changed": False,
            "measured_interface_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def readback(self, names, positions):
        if (not isinstance(names, (list, tuple)) or any(not isinstance(name, str) for name in names)
                or len(names) != len(set(names)) or set(names) != set(self.native_limits)):
            raise ValueError("Provide every native measured joint name exactly once, without unknown names")
        if not isinstance(positions, (list, tuple, np.ndarray)) or np.asarray(positions).shape != (len(names),):
            raise ValueError("Measured native joint positions must match the complete name inventory")
        if any(not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
               or not math.isfinite(value) for value in positions):
            raise ValueError("Every measured native joint must be a finite scalar radian value")
        q = dict(zip(names, map(float, positions)))
        violations = []
        for name, value in q.items():
            low, high = self.native_limits[name]
            if not low <= value <= high:
                violations.append({"name": name, "measured_rad": value, "native_limits_rad": [low, high],
                    "overshoot_rad": max(low - value, value - high), "in_palm_path": name in self.path_names})
        return {"joint_names": list(names), "joint_positions_rad": q,
            "path_measured_positions_rad": {name: q[name] for name in self.path_names},
            "path_limit_violations": [row for row in violations if row["in_palm_path"]],
            "excluded_limit_violations": [row for row in violations if not row["in_palm_path"]],
            "measurements_clamped": False, "commanded_positions_substituted": False,
            "excluded_joints_affect_fixed_base_palm_fk": False}

    @staticmethod
    def _path_q(measurement):
        if measurement["path_limit_violations"]:
            raise InvolvedJointLimitError(measurement)
        return measurement["path_measured_positions_rad"]

    def forward(self, names, positions, *, measured_world_from_base=None):
        measurement = self.readback(names, positions)
        pose = self.model.forward(self._path_q(measurement), measured_world_from_base=measured_world_from_base)
        return {"palm_pose": matrix_pose(pose), "measurement": measurement}

    def measured_forward(self, names, positions, *, measured_world_from_base=None):
        """Read-only FK of actual angles; limit violations remain diagnostics.

        Revolute transforms are defined outside the command interval too. This
        computes the observed pose without accepting an out-of-bound command.
        """
        measurement = self.readback(names, positions)
        q = measurement["path_measured_positions_rad"]
        pose = self.model.world_from_base.copy() if measured_world_from_base is None else rigid_matrix(measured_world_from_base)
        for joint, forward in self.model.paths[self.model.palm_body]:
            motion = np.eye(4)
            if joint["kind"] == "revolute":
                motion[:3, :3] = Rotation.from_rotvec(AXES[joint["axis"]] * q[joint["name"]]).as_matrix()
            transform = joint["frame0"] @ motion @ joint["frame1_inverse"]
            pose = pose @ (transform if forward else np.linalg.inv(transform))
        return {"palm_pose": matrix_pose(pose), "measurement": measurement,
                "scope": "Read-only measured FK; no native-bound command acceptance implied"}

    def solve(self, names, positions, target_position_m, target_orientation_wxyz=None,
              *, measured_world_from_base=None, **solver_options):
        measurement = self.readback(names, positions)
        result = self.model.solve(self._path_q(measurement), target_position_m, target_orientation_wxyz,
                                  measured_world_from_base=measured_world_from_base, **solver_options)
        return {"schema_version": VERSION, "kinematic_result": result, "measurement": measurement,
            "model_calls": 0, "simulator_steps": 0, "task_success": "NOT_EVALUATED",
            "optimizer_seed_source": "Measured in-bounds path coordinates (strict mode)",
            "interface_scope": "Candidate future motor interface; unchanged active frozen policy"}

    def solve_frame(self, frame, target_position_m, target_orientation_wxyz=None, *, seed_mode="strict", **solver_options):
        if seed_mode == "strict":
            result = self.solve(frame["joint_names"], frame["joint_positions"], target_position_m,
                                target_orientation_wxyz, **solver_options)
        elif seed_mode == "previous_command":
            measurement = self.readback(frame["joint_names"], frame["joint_positions"])
            nonadjustable = [row for row in measurement["path_limit_violations"]
                             if row["name"] not in self.model.arm_joints]
            if nonadjustable:
                raise InvolvedJointLimitError(measurement)
            commands = frame.get("joint_targets_rad")
            if isinstance(commands, (list, tuple, np.ndarray)):
                # Actual worker traces store targets in joint_names order.
                commands = self.readback(frame["joint_names"], commands)["joint_positions_rad"]
            if (not isinstance(commands, dict) or set(commands) - set(self.native_limits)
                    or set(self.model.arm_joints) - set(commands)):
                raise ValueError("Command-seeded mode requires same-frame previously issued native arm targets")
            seed = {name: commands[name] for name in self.model.arm_joints}
            for name, value in seed.items():
                if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_)) or not math.isfinite(value)
                        or not self.native_limits[name][0] <= value <= self.native_limits[name][1]):
                    raise ValueError("Previously issued arm seed must satisfy unchanged native bounds: " + name)
            # Only the numerical arm initialization uses commands. Every held
            # torso/path coordinate is measured, and the raw measurement stays
            # separate above and in the independent FK/readback comparison.
            optimizer_q = {**measurement["path_measured_positions_rad"], **seed}
            solved = self.model.solve(optimizer_q, target_position_m, target_orientation_wxyz, **solver_options)
            result = {"schema_version": VERSION, "kinematic_result": solved, "measurement": measurement,
                "optimizer_seed_source": "Same-frame previously issued joint_targets_rad, adjustable arm values only",
                "optimizer_arm_seed_rad": seed, "held_path_coordinates_source": "Actual measured non-adjustable path DOFs",
                "model_calls": 0, "simulator_steps": 0, "task_success": "NOT_EVALUATED",
                "interface_scope": "Optional candidate future controller; unchanged active frozen policy"}
        else:
            raise ValueError("Unknown seed mode; use strict or previous_command")
        result["seed_mode"] = seed_mode
        result["measured_palm_fk_check"] = self.compare_palm_readback(
            frame, measured_world_from_base=solver_options.get("measured_world_from_base"))
        return result

    def compare_palm_readback(self, frame, *, measured_world_from_base=None):
        result = self.measured_forward(frame["joint_names"], frame["joint_positions"],
                                       measured_world_from_base=measured_world_from_base)
        actual = frame["bodies"][self.model.palm_body]
        measured = pose_matrix(actual["position_m"], actual["quaternion_wxyz"])
        computed = pose_matrix(**result["palm_pose"])
        return {"palm_fk_pose": result["palm_pose"], "actual_palm_readback": copy.deepcopy(actual),
            "position_error_m": float(np.linalg.norm(computed[:3, 3] - measured[:3, 3])),
            "orientation_error_rad": float(np.linalg.norm(rotation_error(computed[:3, :3], measured[:3, :3]))),
            "base_pose_source": "Frozen composed fixed-pelvis transform" if measured_world_from_base is None else "Supplied measured fixed-base transform",
            "measurement": result["measurement"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--frame-index", required=True, type=int, help="Explicit zero-based measured trace row")
    parser.add_argument("--target-position", type=float, nargs=3, required=True)
    parser.add_argument("--target-orientation", type=float, nargs=4)
    parser.add_argument("--seed-mode", choices=("strict", "previous_command"), default="strict")
    parser.add_argument("--out", required=True, type=Path, help="Fresh diagnostic JSON file")
    args = parser.parse_args()
    if args.out.exists() or args.frame_index < 0:
        parser.error("Require a fresh output file and a nonnegative frame index")
    from arctic_trace_io import iter_trace
    native, _ = load_candidate(args.prepared)
    helper = MeasuredRightArmIK(native)
    frame = next((row for index, row in enumerate(iter_trace(args.trace)) if index == args.frame_index), None)
    if frame is None:
        parser.error("Trace frame index is out of range")
    result = helper.solve_frame(frame, args.target_position, args.target_orientation, seed_mode=args.seed_mode)
    result["trace_frame_index"] = args.frame_index
    result["trace_frame_time_s"] = frame["t"]
    result["trace_sha256"] = file_sha256(args.trace)
    result["trace_frame_sha256"] = hashlib.sha256(json.dumps(frame, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["kinematic_result"]["status"],
                      "excluded_limit_violations": len(result["measurement"]["excluded_limit_violations"])}))


if __name__ == "__main__":
    main()
