"""Actual native-hinge and complete G1 contact measurements for box use.

SDK imports occur only when constructing a reader after SimulationApp. Buffer
compaction removes allocation padding only: all occupied indices, pair counts,
starts, point forces and point geometry remain in the raw stream.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import arctic_box_use_contract as contract
import prepare_arctic_g1_candidate as base

VERSION = "arctic.g1_box_use_sensors/1"


def array(value):
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value)


def compact_buffer(data, *, component, rows, filters):
    """Authenticate exact pair topology before indexing active buffer entries."""
    normal = component == "normal"
    if component not in ("normal", "friction") or len(data) != (6 if normal else 4):
        raise ValueError("Expected native normal or friction point-force buffers")
    values = [array(v) for v in data]
    force, points = values[:2]; counts, starts = values[-2:]
    capacity = len(force)
    expected_force_shape = (capacity, 1 if normal else 3)
    if force.shape != expected_force_shape or points.shape != (capacity, 3):
        raise ValueError("Native point-force buffer shapes disagree")
    if counts.shape != (rows, filters) or starts.shape != counts.shape:
        raise ValueError("Native pair topology differs from exact object/G1 filter bindings")
    if normal and (values[2].shape != (capacity, 3) or values[3].shape != (capacity, 1)):
        raise ValueError("Native normal/separation buffer shapes disagree")
    occupied = set(); pairs = []
    for row in range(rows):
        for column in range(filters):
            count, start = counts[row, column], starts[row, column]
            if not np.isfinite(count) or int(count) != count or count < 0:
                raise ValueError("Invalid actual pair count")
            n = int(count)
            if not n: continue
            if not np.isfinite(start) or int(start) != start or start < 0 or start + n > capacity:
                raise ValueError("Actual contact slice exceeds measured allocation")
            ids = list(range(int(start), int(start) + n))
            if occupied.intersection(ids):
                raise ValueError("Overlapping contact slices would double count raw point forces")
            occupied.update(ids); pairs.append((row, column, ids))
    if capacity <= 0 or len(occupied) >= capacity:
        raise ValueError("Native contact allocation may be saturated; truncated data cannot be scored")
    ids = np.asarray(sorted(occupied), dtype=np.int64)
    if any(not np.isfinite(v[ids]).all() for v in values[:-2]):
        raise ValueError("Occupied native contact measurements contain nonfinite values")
    if normal and len(ids) and np.max(np.abs(np.linalg.norm(values[2][ids], axis=1) - 1.)) > .001:
        raise ValueError("Measured occupied contact normals are not unit vectors")
    result = {"component": component, "capacity": capacity, "occupied_indices": ids.tolist(),
        "force_N": force[ids].tolist(), "points_world_m": points[ids].tolist(),
        "pair_counts": counts.tolist(), "pair_start_indices": starts.tolist(),
        "storage": "Every occupied original buffer index retained; only unused padding omitted"}
    if normal:
        result.update(normals_world=values[2][ids].tolist(), separations_m=values[3][ids].tolist())
    return result, pairs


def point_contacts(raw, pairs, spec, *, sign=None):
    """Retain point-force provenance; calibrated sign is mandatory for scoring."""
    points = dict(zip(raw["occupied_indices"], raw["points_world_m"]))
    forces = dict(zip(raw["occupied_indices"], raw["force_N"]))
    normals = dict(zip(raw["occupied_indices"], raw.get("normals_world", [])))
    result = []
    for row, column, ids in pairs:
        if spec["object_bodies"][row] != spec["moving_body"] or column >= len(spec["robot_bodies"]):
            continue  # Other object/support patches remain fully recorded in raw buffers.
        for index in ids:
            force = np.asarray(forces[index], dtype=float)
            if raw["component"] == "normal": force = force[0] * np.asarray(normals[index])
            if sign is not None: force = sign * force
            result.append({"valid": True, "object_body": spec["moving_body"],
                "robot_body": spec["robot_bodies"][column], "component": raw["component"],
                "raw_buffer_index": index, "point_world_m": points[index], "force_world_N": force.tolist(),
                "force_reference": "force_on_object_world" if sign is not None else "UNVERIFIED_NATIVE_BUFFER_DIRECTION"})
    return result


def sensor_spec(stage, candidate, goal):
    from pxr import Usd, UsdPhysics
    if candidate["number"] != 435 or candidate.get("original_checker") is not None or candidate.get("task_checker") is not None:
        raise ValueError("Expected exact435 source-use candidate; do not substitute a grasp checker")
    if candidate["source"]["source_sha256"] != goal["source_binding"]["source"]["sha256"]:
        raise ValueError("Box-use goal and candidate numerical sources differ")
    robots = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(candidate["robot_path"])):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid = UsdPhysics.RigidBodyAPI(prim)
            if rigid.GetRigidBodyEnabledAttr().Get() is False or rigid.GetKinematicEnabledAttr().Get():
                raise ValueError("All native G1 bodies must remain enabled physical bodies")
            robots.append(str(prim.GetPath()))
    if len(robots) != 96 or len(set(robots)) != len(robots):
        raise ValueError("Full native G1 plus both Sharpa hands must expose all96 rigid bodies")
    robots.sort()
    objects = candidate["object_bodies"]
    if objects != [goal["fixed_body"], goal["moving_body"]]:
        raise ValueError("Exact native fixed/moving box body binding differs")
    for name in objects:
        p = stage.GetPrimAtPath(name)
        if not p or not p.HasAPI(UsdPhysics.RigidBodyAPI) or UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get():
            raise ValueError("Native box parts must remain passive dynamic bodies")
    joint = stage.GetPrimAtPath(candidate["object_joint_path"] if "object_joint_path" in candidate else "/World/Object/Geometry/rotation")
    if not joint or not joint.IsA(UsdPhysics.RevoluteJoint):
        found = [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Object")) if p.IsA(UsdPhysics.RevoluteJoint)]
        if len(found) != 1: raise ValueError("Expected the one unchanged native box hinge")
        joint = found[0]
    j = UsdPhysics.RevoluteJoint(joint)
    if list(map(str, j.GetBody0Rel().GetTargets())) != [objects[0]] or list(map(str, j.GetBody1Rel().GetTargets())) != [objects[1]]:
        raise ValueError("Native hinge body order differs")
    q0 = j.GetLocalRot0Attr().Get()
    frame0 = {"position_m": list(j.GetLocalPos0Attr().Get()),
              "quaternion_wxyz": [q0.GetReal(), *list(q0.GetImaginary())]}
    bounds = [math.radians(j.GetLowerLimitAttr().Get()), math.radians(j.GetUpperLimitAttr().Get())]
    axis = {"X": [1., 0., 0.], "Y": [0., 1., 0.], "Z": [0., 0., 1.]}[str(j.GetAxisAttr().Get())]
    if frame0 != goal["joint_frame0"] or not np.allclose(bounds, goal["native_limits_rad"], atol=1e-7, rtol=0) or axis != goal["joint_axis"]:
        raise ValueError("Native hinge frame/axis/limits differ from the frozen contract")
    drive = UsdPhysics.DriveAPI.Get(joint, "angular")
    if drive and (float(drive.GetStiffnessAttr().Get() or 0.) != 0. or float(drive.GetDampingAttr().Get() or 0.) != 0.):
        raise ValueError("The passive native box hinge may not contain an active drive")
    return {"schema_version": VERSION, "number": 435, "robot_bodies": robots,
        "object_bodies": objects, "moving_body": objects[1], "fixed_body": objects[0],
        "filters": [*robots, "/World/Table"], "joint_path": str(joint.GetPath()),
        "support_body": "/World/Table", "support_mirror_filters": list(objects),
        "joint_frame0": goal["joint_frame0"], "joint_axis": goal["joint_axis"],
        "max_contact_count": 8192, "physics_dt_s": candidate["physics_dt_s"],
        "scope": "Prospective435 one open/hold/reclose subtask; original use/persona not validated",
        "measurement": "All native normal and friction point forces, complete all-G1 body filters, every actual240Hz callback"}


def load_calibration(path):
    """Require independently measured sign evidence and exact sensor code binding.

    The calibration producer must identify a free-rigid-body momentum-balance
    experiment, not a box hinge pose sequence or an assumed SDK convention.
    Its actual raw files and healthy guard are preserved for parent review.
    """
    if path is None: return None
    value = json.loads(Path(path).read_text())
    if value.get("schema_version") == "arctic.box_total_momentum_sign_calibration/1":
        from arctic_box_contact_calibration import validate_receipt
        measured = validate_receipt(path)
        return {**measured, "normal": measured["components"]["normal"],
                "friction": measured["components"]["friction"]}
    if (value.get("schema_version") != "arctic.point_force_sign_calibration/1"
        or value.get("status") != "PASS_MEASURED_IMPULSE_BALANCE"
        or value.get("method") != "independent_free_rigid_body_momentum_balance"
        or value.get("sensor_source") != base.artifact(__file__)
        or value.get("physics_dt_s") != 1 / 240):
        raise ValueError("Independent measured force-sign calibration is missing or uses another producer")
    for component in ("normal", "friction"):
        row = value.get(component, {})
        if row.get("force_on_object_sign") not in (-1, 1) or row.get("measured_impulse_Ns", 0.) <= .001:
            raise ValueError("Each contact component needs observable measured impulse calibration")
        if not 0 <= row.get("relative_momentum_balance_residual", -1.) <= .05:
            raise ValueError("Measured contact impulse does not explain independently measured momentum")
    files = value.get("evidence_files")
    if not isinstance(files, list) or len(files) < 3:
        raise ValueError("Preserve calibration producer, raw trace and healthy runtime guard")
    for row in files:
        if base.artifact(row["path"]) != row: raise ValueError("Force-sign calibration evidence changed")
    guard = json.loads(Path(value["healthy_guard"]).read_text())
    if (guard.get("schema_version") != "v2d.control_resource_guard/1" or guard.get("status") != "exited"
            or guard.get("child_exit_code") != 0 or guard.get("stop_reason") is not None
            or guard.get("cleanup_errors") or guard.get("cleanup", {}).get("remaining")):
        raise ValueError("Force-sign calibration did not exit healthily")
    if str(Path(value["healthy_guard"]).resolve()) not in {r["path"] for r in files}:
        raise ValueError("Healthy calibration guard bytes are not frozen")
    return value


class BoxUseReader:
    def __init__(self, spec, passive, *, calibration=None):
        from isaacsim.core.experimental.prims import RigidPrim
        self.spec, self.passive, self.calibration = spec, passive, calibration
        self.bodies = RigidPrim(spec["object_bodies"], reset_xform_op_properties=False)
        self.contacts = RigidPrim(spec["object_bodies"], reset_xform_op_properties=False,
            contact_filter_paths=spec["filters"], max_contact_count=spec["max_contact_count"])
        self.contacts.set_enabled_contact_tracking([True], threshold=0.)
        self.support_mirror = RigidPrim(spec["support_body"], reset_xform_op_properties=False,
            contact_filter_paths=spec["support_mirror_filters"], max_contact_count=spec["max_contact_count"])
        self.support_mirror.set_enabled_contact_tracking([True], threshold=0.)

    def frame(self, *, t, callback_index, phase):
        import omni.physx, omni.usd
        from pxr import PhysicsSchemaTools, Sdf
        spec = self.spec
        if self.contacts.num_contact_filters != len(spec["filters"]):
            raise RuntimeError("Runtime PhysX filters omit or merge declared native G1 bodies")
        p, q = [array(v) for v in self.bodies.get_world_poses()]
        linear, angular = [array(v) for v in self.bodies.get_velocities()]
        masses = array(self.bodies.get_masses())
        local_com = array(self.bodies.get_coms()[0])
        angle, speed = [array(v) for v in (self.passive.get_dof_positions(), self.passive.get_dof_velocities())]
        if p.shape != (2, 3) or q.shape != (2, 4) or linear.shape != (2, 3) or angular.shape != (2, 3) or angle.shape != (1, 1) or speed.shape != (1, 1):
            raise RuntimeError("Actual native root/hinge readback shapes differ")
        if any(not np.isfinite(v).all() for v in (p, q, linear, angular, angle, speed)):
            raise RuntimeError("Actual native box readbacks contain nonfinite values")
        if masses.shape != (2, 1) or local_com.shape != (2, 3) or not np.isfinite(masses).all() or (masses <= 0).any() or not np.isfinite(local_com).all():
            raise RuntimeError("Actual native box mass/COM readbacks differ")
        from scipy.spatial.transform import Rotation
        world_com = Rotation.from_quat(q, scalar_first=True).apply(local_com) + p
        normal, n_pairs = compact_buffer(self.contacts.get_contact_force_data(dt=spec["physics_dt_s"]),
            component="normal", rows=2, filters=len(spec["filters"]))
        friction, f_pairs = compact_buffer(self.contacts.get_friction_data(dt=spec["physics_dt_s"]),
            component="friction", rows=2, filters=len(spec["filters"]))
        matrix = array(self.contacts.get_contact_force_matrix(dt=spec["physics_dt_s"]))
        if matrix.shape != (2, len(spec["filters"]), 3) or not np.isfinite(matrix).all():
            raise RuntimeError("Actual contact matrix shape/values differ from declared native pairs")
        mirror_n, _ = compact_buffer(self.support_mirror.get_contact_force_data(dt=spec["physics_dt_s"]),
            component="normal", rows=1, filters=2)
        mirror_f, _ = compact_buffer(self.support_mirror.get_friction_data(dt=spec["physics_dt_s"]),
            component="friction", rows=1, filters=2)
        mirror_matrix = array(self.support_mirror.get_contact_force_matrix(dt=spec["physics_dt_s"]))
        if mirror_matrix.shape != (1, 2, 3) or not np.isfinite(mirror_matrix).all():
            raise RuntimeError("Mirrored actual support contact matrix differs")
        patches = []
        for raw, pairs in ((normal, n_pairs), (friction, f_pairs)):
            sign = None if self.calibration is None else self.calibration[raw["component"]]["force_on_object_sign"]
            patches.extend(point_contacts(raw, pairs, spec, sign=sign))
        origin, axis = contract.hinge_world_frame(p[0], q[0], spec["joint_frame0"], spec["joint_axis"])
        physics = omni.physx.get_physx_simulation_interface(); stage_id = omni.usd.get_context().get_stage_id()
        sleeping = {path: bool(physics.is_sleeping(stage_id, PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path))))
                    for path in spec["object_bodies"]}
        return {"valid": not any(sleeping.values()), "object_sleep_states": sleeping,
            "t": float(t), "callback_index": callback_index, "phase": phase,
            "q_rad": float(angle[0, 0]), "qdot_rad_s": float(speed[0, 0]),
            "hinge_origin_world_m": origin, "hinge_axis_world": axis, "contacts": patches,
            "root_linear_velocity_m_s": linear[0].tolist(), "root_angular_velocity_rad_s": angular[0].tolist(),
            "object_bodies": {name: {"position_m": p[i].tolist(), "quaternion_wxyz": q[i].tolist(),
                "linear_velocity_m_s": linear[i].tolist(), "angular_velocity_rad_s": angular[i].tolist(),
                "velocity_reference": "Actual SDK world linear velocity at measured COM and world angular velocity",
                "mass_kg": float(masses[i, 0]), "center_of_mass_local_m": local_com[i].tolist(),
                "center_of_mass_world_m": world_com[i].tolist()}
                for i, name in enumerate(spec["object_bodies"])},
            "raw_normal": normal, "raw_friction": friction, "contact_force_matrix_N": matrix.tolist(),
            "raw_support_mirror_normal": mirror_n, "raw_support_mirror_friction": mirror_f,
            "support_mirror_contact_force_matrix_N": mirror_matrix.tolist(),
            "all_robot_patches_complete": True, "point_force_components_acquired": ["normal", "friction"],
            "contact_wrench_sign_validated": self.calibration is not None,
            "measurement_source": "Actual passive articulation and PhysX RigidPrim point-force readbacks"}
