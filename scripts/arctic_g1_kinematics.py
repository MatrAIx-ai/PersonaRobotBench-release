"""Native USD joint-frame FK and bounded right-arm IK for a G1 candidate.

All transforms use column vectors, metres, radians and wxyz quaternions. The
solver returns native joint targets for subsequent motor execution. Collision,
tracking, contact, and task acceptance require their measured physical checks.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

RIGHT_ARM = ("right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
             "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint")
AXES = {"X": np.array([1., 0., 0.]), "Y": np.array([0., 1., 0.]), "Z": np.array([0., 0., 1.])}


def finite_vector(value, size, label):
    if not isinstance(value, (list, tuple, np.ndarray)) or np.asarray(value).shape != (size,):
        raise ValueError(label + " has the wrong shape")
    result = np.asarray(value, dtype=float)
    if not np.isfinite(result).all() or any(not isinstance(x, Real) or isinstance(x, (bool, np.bool_)) for x in value):
        raise ValueError(label + " must contain finite real values")
    return result


def quaternion_wxyz(value):
    q = finite_vector(value, 4, "Quaternion wxyz")
    norm = np.linalg.norm(q)
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("Quaternion norm is zero")
    q = q / norm
    first = next((x for x in q if abs(x) > 1e-12), 1.)
    return -q if first < 0 else q


def pose_matrix(position_m, orientation_wxyz):
    q = quaternion_wxyz(orientation_wxyz)
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    result[:3, 3] = finite_vector(position_m, 3, "Position metres")
    return result


def rigid_matrix(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
            not np.allclose(matrix[3], [0., 0., 0., 1.], atol=1e-10, rtol=0.) or
            not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6, rtol=0.) or
            abs(np.linalg.det(matrix[:3, :3]) - 1.) > 1e-6):
        raise ValueError("Expected a finite rigid column-vector transform")
    return matrix.copy()


def matrix_pose(matrix):
    matrix = rigid_matrix(matrix)
    xyzw = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return {"position_m": matrix[:3, 3].tolist(),
            "orientation_wxyz": quaternion_wxyz(xyzw[[3, 0, 1, 2]]).tolist()}


def rotation_error(current, target):
    return Rotation.from_matrix(target @ current.T).as_rotvec()


class NativeKinematics:
    def __init__(self, *, base_body, world_from_base, joints, limits, arm_joints=RIGHT_ARM, palm_body=None):
        self.base_body = base_body
        self.world_from_base = rigid_matrix(world_from_base)
        self.arm_joints = tuple(arm_joints)
        self.palm_body = palm_body
        self.limits = {}
        joints = list(joints)
        for name, bound in limits.items():
            low, high = finite_vector(bound, 2, "Joint limits")
            if not low < high:
                raise ValueError("Native joint limits must have positive width")
            self.limits[name] = (float(low), float(high))
        if not self.arm_joints or len(set(self.arm_joints)) != len(self.arm_joints) or set(self.arm_joints) - set(self.limits):
            raise ValueError("Arm variables must be unique native joint names")
        adjacency, names = {}, set()
        for original in joints:
            row = dict(original)
            if row["name"] in names or row["body0"] == row["body1"]:
                raise ValueError("Duplicate or self-connected joint")
            names.add(row["name"])
            if row["kind"] not in ("fixed", "revolute"):
                raise ValueError("Only fixed/revolute native joints are supported")
            row["frame0"] = rigid_matrix(row["frame0"])
            row["frame1_inverse"] = np.linalg.inv(rigid_matrix(row["frame1"]))
            if row["kind"] == "revolute" and (row["name"] not in self.limits or row.get("axis") not in AXES):
                raise ValueError("Revolute joint lacks its native axis or limits")
            for body, other, forward in [(row["body0"], row["body1"], True), (row["body1"], row["body0"], False)]:
                adjacency.setdefault(body, []).append((other, row, forward))
        if {row["name"] for row in joints if row["kind"] == "revolute"} != set(self.limits):
            raise ValueError("Joint graph and native DOF inventory differ")
        self.order, visited = [], {base_body}
        self.paths = {base_body: []}
        queue = deque([(base_body, None)])
        while queue:
            body, parent = queue.popleft()
            for other, joint, forward in adjacency.get(body, []):
                if other == parent:
                    continue
                if other in visited:
                    raise ValueError("Native joint graph is cyclic or over-constrained")
                visited.add(other); queue.append((other, body))
                self.order.append((body, other, joint, forward))
                self.paths[other] = [*self.paths[body], (joint, forward)]
        if set(adjacency) != visited:
            raise ValueError("Native joint graph is disconnected from the fixed pelvis")
        self.bodies = visited
        if palm_body is not None and palm_body not in visited:
            raise ValueError("Palm is not connected to the articulated joint graph")
        self.provenance = {}

    def validate_q(self, q):
        if not isinstance(q, dict) or set(q) != set(self.limits):
            raise ValueError("Provide every measured native joint, without unknown names")
        result = {}
        for name, value in q.items():
            if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)) or not math.isfinite(value):
                raise ValueError("Measured joints must be finite scalar radians")
            if not self.limits[name][0] <= value <= self.limits[name][1]:
                raise ValueError("Measured joint exceeds the unchanged native interval: " + name)
            result[name] = float(value)
        return result

    def poses(self, q, *, measured_world_from_base=None):
        q = self.validate_q(q)
        result = {self.base_body: self.world_from_base.copy() if measured_world_from_base is None else rigid_matrix(measured_world_from_base)}
        for body, other, joint, forward in self.order:
            motion = np.eye(4)
            if joint["kind"] == "revolute":
                motion[:3, :3] = Rotation.from_rotvec(AXES[joint["axis"]] * q[joint["name"]]).as_matrix()
            transform = joint["frame0"] @ motion @ joint["frame1_inverse"]
            result[other] = result[body] @ (transform if forward else np.linalg.inv(transform))
        return result

    def reach_bound(self, q, position_m, body=None, *, measured_world_from_base=None):
        """Necessary triangle-inequality bound from the first adjustable axis.

        This is a conservative position bound, with the preceding torso/body
        coordinates held at their supplied measured values. Joint limits,
        orientation and collisions can make the true workspace smaller.
        """
        body = self.palm_body if body is None else body
        if body not in self.bodies:
            raise ValueError("Unknown target robot body")
        q = self.validate_q(q)
        target = finite_vector(position_m, 3, "Target position metres")
        path = self.paths[body]
        moving = next((i for i, (row, _) in enumerate(path) if row["name"] in self.arm_joints), None)
        if moving is None:
            raise ValueError("Target body is not downstream of the adjustable arm")
        row, forward = path[moving]
        parent = row["body0"] if forward else row["body1"]
        world_parent = self.forward(q, parent, measured_world_from_base=measured_world_from_base)
        frame = row["frame0"] if forward else np.linalg.inv(row["frame1_inverse"])
        origin = (world_parent @ frame)[:3, 3]
        maximum = float(np.linalg.norm(row["frame1_inverse"][:3, 3]) if forward else np.linalg.norm(row["frame0"][:3, 3]))
        for later, _ in path[moving + 1:]:
            maximum += float(np.linalg.norm(later["frame0"][:3, 3]) + np.linalg.norm(later["frame1_inverse"][:3, 3]))
        distance = float(np.linalg.norm(target - origin))
        return {"axis_origin_m": origin.tolist(), "target_distance_m": distance,
                "maximum_chain_length_m": maximum, "necessary_position_deficit_m": max(0., distance - maximum),
                "fixed_preceding_body_joints": True,
                "scope": "Necessary native chain-length bound; remaining orientation/limit/collision constraints require validation"}

    def forward(self, q, body=None, *, measured_world_from_base=None):
        body = self.palm_body if body is None else body
        if body not in self.bodies:
            raise ValueError("Unknown robot body")
        q = self.validate_q(q)
        result = self.world_from_base.copy() if measured_world_from_base is None else rigid_matrix(measured_world_from_base)
        for joint, forward in self.paths[body]:
            motion = np.eye(4)
            if joint["kind"] == "revolute":
                motion[:3, :3] = Rotation.from_rotvec(AXES[joint["axis"]] * q[joint["name"]]).as_matrix()
            transform = joint["frame0"] @ motion @ joint["frame1_inverse"]
            result = result @ (transform if forward else np.linalg.inv(transform))
        return result

    def solve(self, current_q, position_m, orientation_wxyz=None, *, body=None,
              measured_world_from_base=None, position_tolerance_m=.002, orientation_tolerance_rad=.03,
              max_nfev=250, restarts=4):
        q = self.validate_q(current_q)
        body = self.palm_body if body is None else body
        if body not in self.bodies:
            raise ValueError("Unknown target robot body")
        target_position = finite_vector(position_m, 3, "Target position metres")
        target_rotation = None if orientation_wxyz is None else pose_matrix([0., 0., 0.], orientation_wxyz)[:3, :3]
        for value in (position_tolerance_m, orientation_tolerance_rad):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("IK tolerances must be positive finite values")
        if type(max_nfev) is not int or not 1 <= max_nfev <= 2000 or type(restarts) is not int or not 1 <= restarts <= 8:
            raise ValueError("Bound solver work to 1..2000 evaluations and 1..8 deterministic starts")
        low = np.array([self.limits[n][0] for n in self.arm_joints])
        high = np.array([self.limits[n][1] for n in self.arm_joints])
        initial = np.array([q[n] for n in self.arm_joints])
        base = None if measured_world_from_base is None else rigid_matrix(measured_world_from_base)
        bound = self.reach_bound(q, target_position, body, measured_world_from_base=base)

        def evaluate(x):
            current = {**q, **dict(zip(self.arm_joints, map(float, x)))}
            pose = self.forward(current, body, measured_world_from_base=base)
            dp = pose[:3, 3] - target_position
            dr = np.zeros(0) if target_rotation is None else rotation_error(pose[:3, :3], target_rotation)
            return pose, dp, dr

        def residual(x):
            _, dp, dr = evaluate(x)
            return np.r_[dp, .1 * dr, 1e-7 * (x - initial)]

        # Deterministic interior configurations address local singularities.
        # They are generated from native intervals, never by clipping an input.
        starts = [initial, (low + high) / 2]
        for k in range(max(0, restarts - 2)):
            fraction = .25 + .5 * ((np.arange(len(initial)) + k) % 2)
            starts.append(low + fraction * (high - low))
        best, evaluations = None, 0
        outside_bound = bound["necessary_position_deficit_m"] > position_tolerance_m
        if outside_bound:
            pose, dp, dr = evaluate(initial)
            best = (float(np.linalg.norm(dp) + .1 * np.linalg.norm(dr)), False, initial, pose,
                    float(np.linalg.norm(dp)), None if target_rotation is None else float(np.linalg.norm(dr)))
        for start in ([] if outside_bound else starts[:restarts]):
            fit = least_squares(residual, start, bounds=(low, high), max_nfev=max_nfev,
                                xtol=1e-10, ftol=1e-10, gtol=1e-10)
            evaluations += fit.nfev
            pose, dp, dr = evaluate(fit.x)
            position_error = float(np.linalg.norm(dp))
            orientation_error = None if target_rotation is None else float(np.linalg.norm(dr))
            success = position_error <= position_tolerance_m and (orientation_error is None or orientation_error <= orientation_tolerance_rad)
            cost = position_error + (0. if orientation_error is None else .1 * orientation_error)
            candidate = (cost, success, fit.x, pose, position_error, orientation_error)
            if best is None or cost < best[0]:
                best = candidate
            if success:
                best = candidate; break
        _, success, values, pose, dp, dr = best
        return {"schema_version": "arctic.g1_native_ik/1", "success": bool(success),
                "status": "KINEMATIC_TARGET_FOUND" if success else
                          "UNREACHABLE_CHAIN_LENGTH_BOUND" if outside_bound else "UNREACHED_KINEMATIC_TARGET",
                "joint_targets_rad": dict(zip(self.arm_joints, map(float, values))) if success else None,
                "adjustable_joints": list(self.arm_joints), "other_measured_joints_unchanged": True,
                "achieved_pose": matrix_pose(pose), "position_error_m": dp, "orientation_error_rad": dr,
                "position_tolerance_m": position_tolerance_m, "orientation_tolerance_rad": orientation_tolerance_rad,
                "solver_evaluations": evaluations, "task_success": "NOT_EVALUATED",
                "reachability_bound": bound,
                "physical_tracking_and_collision": "REQUIRES_MEASURED_EXECUTION", "provenance": self.provenance}


def load_candidate(prepared, *, source_candidate=False):
    """Read fixed joint frames/limits from the frozen composed USD stage."""
    from pxr import Usd, UsdGeom, UsdPhysics
    if type(source_candidate) is not bool:
        raise ValueError("Explicit Boolean source-candidate selection required")
    if source_candidate:
        from prepare_arctic_g1_sources import preflight
    else:
        from prepare_arctic_g1_candidate import preflight
    prepared = Path(prepared).resolve(strict=True)
    spec = preflight(prepared)
    if spec.get("base_mode") != "fixed" or len(spec.get("joints", {})) != 73:
        raise ValueError("Require the complete fixed-base G1 + two native hands")
    stage = Usd.Stage.Open(str(prepared / spec["scene"]))
    if stage is None:
        raise ValueError("Candidate scene did not compose")
    cache = UsdGeom.XformCache()
    world_from_base = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(spec["pelvis_body"])), dtype=float).T
    rows, limits = [], {}
    def frame(position, rotation):
        xyz, quat = position.Get(), rotation.Get()
        return pose_matrix(list(xyz), [quat.GetReal(), *list(quat.GetImaginary())])
    for prim in Usd.PrimRange(stage.GetPrimAtPath(spec["robot_path"])):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not a:
            if not prim.IsA(UsdPhysics.FixedJoint) or list(map(str, b)) != [spec["pelvis_body"]]:
                raise ValueError("Unexpected world joint in the robot graph")
            continue
        if len(a) != 1 or len(b) != 1:
            raise ValueError("Native robot joints must connect exactly two bodies")
        kind = "revolute" if prim.IsA(UsdPhysics.RevoluteJoint) else "fixed" if prim.IsA(UsdPhysics.FixedJoint) else None
        if kind is None:
            raise ValueError("Unsupported native robot joint type")
        name = prim.GetName()
        row = {"name": name, "body0": str(a[0]), "body1": str(b[0]), "kind": kind,
               "frame0": frame(joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
               "frame1": frame(joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr())}
        if kind == "revolute":
            rev = UsdPhysics.RevoluteJoint(prim)
            bound = [math.radians(rev.GetLowerLimitAttr().Get()), math.radians(rev.GetUpperLimitAttr().Get())]
            if name not in spec["joints"] or not np.allclose(bound, spec["joints"][name]["limits_rad"], atol=1e-10, rtol=0.):
                raise ValueError("USD and frozen joint limits differ")
            row["axis"] = str(rev.GetAxisAttr().Get()); limits[name] = bound
        rows.append(row)
    model = NativeKinematics(base_body=spec["pelvis_body"], world_from_base=world_from_base,
                             joints=rows, limits=limits, palm_body=spec["hand_mounts"]["right"]["palm_body"])
    neutral = model.poses(spec["initial_joint_positions_rad"])
    differences = []
    for body, pose in neutral.items():
        usd = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(body)), dtype=float).T
        differences.append((float(np.linalg.norm(pose[:3, 3] - usd[:3, 3])),
                            float(np.linalg.norm(rotation_error(pose[:3, :3], usd[:3, :3])))))
    maximum_position, maximum_rotation = map(max, zip(*differences))
    if maximum_position > 1e-5 or maximum_rotation > 1e-4:
        raise ValueError("Native joint-frame FK disagrees with composed USD neutral transforms")
    model.provenance = {"number": spec["number"], "scene_sha256": spec["scene_sha256"],
        "spec_sha256": hashlib.sha256((prepared / "g1_candidate.json").read_bytes()).hexdigest(),
        "kinematics_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "joint_coordinate_source": "Composed USD Physics local joint frames, axes and unchanged limits",
        "neutral_body_count": len(differences), "neutral_position_error_max_m": maximum_position,
        "neutral_orientation_error_max_rad": maximum_rotation}
    return model, spec


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Use a fresh diagnostic output path")
    model, spec = load_candidate(args.prepared)
    q = spec["initial_joint_positions_rad"]
    pose = matrix_pose(model.forward(q))
    altered = dict(q)
    altered.update(right_shoulder_pitch_joint=.25, right_shoulder_roll_joint=-.2,
                   right_elbow_joint=.5, right_wrist_pitch_joint=.2)
    target = matrix_pose(model.forward(altered))
    roundtrip = model.solve(q, target["position_m"], target["orientation_wxyz"])
    reach = model.solve(q, spec["source"]["hand_position"])
    result = {"schema_version": "arctic.g1_kinematic_diagnosis/1", "number": spec["number"],
              "model_provenance": model.provenance, "neutral_palm_pose": pose,
              "nonzero_fk_ik_roundtrip": roundtrip, "source_initial_position_reachability": reach,
              "reference_future_trajectory_used": False, "new_model_calls": 0, "new_simulations": 0,
              "task_success": "NOT_EVALUATED"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write("\n")
    print(json.dumps({"number": spec["number"], "roundtrip": roundtrip["success"],
                      "source_position_reachable": reach["success"], "task_success": "NOT_EVALUATED"}))


if __name__ == "__main__":
    main()
