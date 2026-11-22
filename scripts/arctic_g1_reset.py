"""One declared initialization boundary for whole-G1 passive-object episodes.

The object root is restored once before any recorded physical step. Subsequent
task execution exposes robot motor targets only. Stale bootstrap contact data
must never become the first telemetry row.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

from persona_robot_bench.external_controller import atomic_json

VERSION = "arctic.g1_reset_boundary/1"


def capture_object_reset(stage, candidate):
    """Read the actual authored rigid-root world pose before SDK setup."""
    import numpy as np
    from pxr import UsdGeom, UsdPhysics
    body = candidate["object_bodies"][0]
    prim = stage.GetPrimAtPath(body)
    if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError("Authored object reset must name the actual rigid root")
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    matrix = np.asarray(transform, dtype=float).T
    rotation = matrix[:3, :3]
    if not np.isfinite(matrix).all() or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0) or abs(np.linalg.det(rotation) - 1.) > 1e-7:
        raise ValueError("Object rigid-root reset pose must be a finite proper rigid transform")
    quat = transform.ExtractRotationQuat()
    return {"schema_version": VERSION, "body": body,
        "position_m": list(transform.ExtractTranslation()),
        "quaternion_wxyz": [quat.GetReal(), *list(quat.GetImaginary())],
        "hinge_angle_rad": float(candidate["source"]["object_joint_rad"]),
        "pose_origin": "Authored USD actual object rigid-root world transform before simulation setup",
        "source_arrays_changed": False}


def same_reset(a, b):
    import numpy as np
    return (all(a.get(k) == b.get(k) for k in ("schema_version", "body", "pose_origin", "source_arrays_changed"))
        and abs(a["hinge_angle_rad"] - b["hinge_angle_rad"]) <= 1e-10
        and np.allclose(a["position_m"], b["position_m"], atol=1e-8, rtol=0)
        and abs(float(np.dot(a["quaternion_wxyz"], b["quaternion_wxyz"]))) >= 1. - 1e-8)


def array(value):
    import numpy as np
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=float)


class ResetBoundary:
    def __init__(self, authored):
        self.authored = copy.deepcopy(authored)
        self.used, self.complete = False, False

    def apply(self, controller, passive, output):
        """Robot q/qd/targets, then object root/twist, then native hinge q/qd."""
        import numpy as np
        if self.used:
            raise RuntimeError("The declared object/robot reset boundary may run only once")
        self.used = True
        out = Path(output) / "object_initialization.json"
        expected = self.authored
        position = np.asarray(expected["position_m"], dtype=np.float32).reshape(1, 3)
        orientation = np.asarray(expected["quaternion_wxyz"], dtype=np.float32).reshape(1, 4)
        angle = expected["hinge_angle_rad"]
        if not np.isfinite(position).all() or not np.isfinite(orientation).all() or not math.isfinite(angle):
            raise ValueError("Finite frozen authored object reset required")
        if list(passive.dof_names) != ["rotation"]:
            raise ValueError("Passive source object must have its single native rotation joint")
        lower, upper = [array(v) for v in passive.get_dof_limits()]
        if lower.shape != (1, 1) or upper.shape != (1, 1) or not lower[0, 0] <= angle <= upper[0, 0]:
            raise ValueError("Source hinge exceeds unchanged native limits")
        before_p, before_q = [array(v) for v in passive.get_world_poses()]
        audit = {"schema_version": VERSION, "status": "RESETTING_BEFORE_RECORDED_PHYSICS",
            "authored": expected, "root_position_before_reset_m": before_p.tolist(),
            "root_quaternion_before_reset_wxyz": before_q.tolist(), "operations": [],
            "object_root_pose_writes_before_boundary": 0, "object_root_pose_writes_after_boundary": 0,
            "object_force_writes": 0, "object_motor_target_writes_after_boundary": 0,
            "recorded_physics_callbacks_before_boundary": 0, "source_arrays_changed": False,
            "bootstrap_contact_buffers": "Not sampled; first contact telemetry requires post-reset physical callbacks"}
        atomic_json(out, audit)
        try:
            controller.reset_robot()
            audit["operations"].append("reset_robot_joint_positions_velocities_and_motor_targets_once")
            passive.set_world_poses(positions=position, orientations=orientation)
            audit["object_root_pose_writes_before_boundary"] = 1
            audit["operations"].append("restore_authored_actual_object_root_world_pose_once")
            passive.set_velocities(linear_velocities=np.zeros((1, 3), dtype=np.float32), angular_velocities=np.zeros((1, 3), dtype=np.float32))
            audit["operations"].append("zero_object_root_linear_and_angular_velocities_once")
            passive.set_dof_positions(np.asarray([[angle]], dtype=np.float32))
            audit["operations"].append("restore_exact_source_hinge_position_once")
            passive.set_dof_velocities(np.zeros((1, 1), dtype=np.float32))
            audit["operations"].append("zero_object_hinge_velocity_once")
            p, q = [array(v) for v in passive.get_world_poses()]
            hinge, hinge_velocity = array(passive.get_dof_positions()), array(passive.get_dof_velocities())
            linear, angular = [array(v) for v in passive.get_velocities()]
            if p.shape != (1, 3) or q.shape != (1, 4) or hinge.shape != (1, 1) or hinge_velocity.shape != (1, 1):
                raise RuntimeError("Invalid actual post-reset root/hinge readback")
            pose_error = float(np.linalg.norm(p[0] - position[0]))
            orientation_error = float(min(np.linalg.norm(q[0] - orientation[0]), np.linalg.norm(q[0] + orientation[0])))
            finite = all(np.isfinite(v).all() for v in (p, q, hinge, hinge_velocity, linear, angular))
            correct = (finite and pose_error <= 1e-5 and orientation_error <= 1e-5 and
                abs(float(hinge[0, 0]) - angle) <= 1e-5 and float(np.abs(hinge_velocity).max()) <= 1e-7
                and float(np.abs(linear).max()) <= 1e-7 and float(np.abs(angular).max()) <= 1e-7)
            audit.update(status="PASS_DECLARED_RESET" if correct else "FAIL_DECLARED_RESET",
                root_position_after_reset_m=p.tolist(), root_quaternion_after_reset_wxyz=q.tolist(),
                actual_reset_angle_rad=hinge.tolist(), actual_reset_hinge_velocity_rad_s=hinge_velocity.tolist(),
                root_linear_velocity_after_reset_m_s=linear.tolist(), root_angular_velocity_after_reset_rad_s=angular.tolist(),
                root_position_error_m=pose_error, root_quaternion_component_error=orientation_error,
                tolerance_scope="Initialization serialization/readback diagnostics; original task/quality thresholds unchanged")
            self.complete = correct
            atomic_json(out, audit)
            if not correct: raise RuntimeError("Declared source object root/hinge reset was not honored")
            return audit
        except BaseException as exc:
            audit.update(status="ERROR", error_type=type(exc).__name__, error=str(exc))
            atomic_json(out, audit)
            raise

    def require_fresh_contacts(self, physical_callbacks):
        if not self.complete or type(physical_callbacks) is not int or physical_callbacks < 1:
            raise RuntimeError("Contact telemetry requires genuine post-reset physics, not stale bootstrap buffers")
