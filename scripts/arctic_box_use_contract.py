"""Prospective source-grounded box open/reclose contract and measurements.

The first representative is ARCTIC s07/box_use_01 (V2D435), whose retained
third-party verb labels are open/close. This new authored one-cycle task has
its own frozen goal. Existing grasp criteria and original source-video/persona
outcomes are untouched. No SDK, model or simulation is launched by this module.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import prepare_arctic_g1_sources as sources

VERSION = "arctic.authored_box_open_reclose/1"


def require(value, message):
    if not value: raise ValueError(message)


def vec(value, label):
    result = np.asarray(value, dtype=float)
    require(result.shape == (3,) and np.isfinite(result).all(), label + " must be finite XYZ")
    return result


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def preflight(contract):
    """Verify the exact retained source, CAD, annotation-audit and producer bytes."""
    require(contract.get("schema_version") == VERSION, "Unknown prospective box-use contract")
    rows = contract.get("frozen_inputs")
    require(isinstance(rows, list) and rows, "Frozen preparation inputs are missing")
    for row in rows:
        actual = sources.runtime.artifact(row["path"])
        require(all(actual[key] == row[key] for key in ("sha256", "bytes")),
                "Frozen contract input changed: " + row["path"])
    return {"status": "PASS_FROZEN_INPUTS_ONLY", "contract_sha256": canonical_sha256(contract),
            "checked_inputs": len(rows), "physical_task_validation": "NOT_VALIDATED"}


def joint_contact_moment(origin_world, axis_world, contacts, *, moving_body, robot_bodies):
    """Signed generalized contact torque from actual force-on-object vectors."""
    origin, axis = vec(origin_world, "Hinge origin"), vec(axis_world, "Hinge axis")
    require(abs(float(np.linalg.norm(axis)) - 1.) <= 1e-6, "Measured hinge axis must be unit length")
    require(isinstance(contacts, list), "Actual contact list is required; missing data is not zero force")
    torque = 0.
    seen = set()
    for patch in contacts:
        require(isinstance(patch, dict) and patch.get("valid") is True, "Invalid contact measurement")
        require(patch.get("object_body") == moving_body and patch.get("robot_body") in robot_bodies,
                "Contact belongs to another object part or undeclared robot body")
        require(patch.get("force_reference") == "force_on_object_world", "Contact force direction must be calibrated on the moving object")
        component, index = patch.get("component"), patch.get("raw_buffer_index")
        require(component in ("normal", "friction") and type(index) is int and index >= 0,
                "Point forces require their actual normal/friction buffer provenance")
        key = (patch["robot_body"], component, index)
        require(key not in seen, "A raw contact point component was counted more than once")
        seen.add(key)
        point, force = vec(patch["point_world_m"], "Contact point"), vec(patch["force_world_N"], "Contact force")
        torque += float(np.dot(axis, np.cross(point - origin, force)))
    require(math.isfinite(torque), "Contact torque must remain finite")
    return torque


def hinge_world_frame(bottom_position, bottom_quaternion_wxyz, joint_frame0, axis):
    """Use measured fixed-part pose and immutable native joint-frame geometry."""
    p = vec(bottom_position, "Measured bottom position")
    q = np.asarray(bottom_quaternion_wxyz, dtype=float)
    require(q.shape == (4,) and np.isfinite(q).all() and abs(float(np.linalg.norm(q)) - 1.) <= 1e-5,
            "Measured bottom quaternion must be unit WXYZ")
    root = Rotation.from_quat(q, scalar_first=True)
    local = Rotation.from_quat(joint_frame0["quaternion_wxyz"], scalar_first=True)
    origin = p + root.apply(joint_frame0["position_m"])
    return origin.tolist(), root.apply(local.apply(vec(axis, "Native joint axis"))).tolist()


def build_contract(root, output, *, number=435):
    from pxr import Usd, UsdPhysics
    import arctic_grasp_physx as native
    require(number == 435, "Initial one-cycle contract is scoped to the reviewed open/close-only representative435")
    root = Path(root).absolute(); binding = sources.resolve(root, number)
    require(binding["identity"]["action"] == "use box" and binding["task_checker"] is None,
            "Expected exact box use source with no existing semantic checker")
    claim = sources.one(sources.read(root / sources.PROGRESS)["samples"], "number", number)
    annotation = claim["source_use_annotations"]
    require(set(annotation["action_labels"]) == {"open", "close"} and not annotation["non_hinge_function_labels"],
            "This representative has unresolved additional function semantics")
    stage = Usd.Stage.Open(binding["assets"]["object"]["path"])
    require(stage is not None, "Native box asset must compose")
    bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    joints = [UsdPhysics.RevoluteJoint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    require(len(bodies) == 2 and len(joints) == 1, "Expected exact native two-part single-hinge box")
    joint = joints[0]; low, high = math.radians(joint.GetLowerLimitAttr().Get()), math.radians(joint.GetUpperLimitAttr().Get())
    require(abs(low) <= 1e-9 and abs(high - math.pi) <= 1e-7, "Native box bounds differ from the reviewed0..pi asset")
    body0, body1 = list(joint.GetBody0Rel().GetTargets()), list(joint.GetBody1Rel().GetTargets())
    require(len(body0) == len(body1) == 1 and str(body0[0]).endswith("/bottom") and str(body1[0]).endswith("/top"), "Unexpected fixed/moving part identity")
    points = native.owned_collision_vertices(stage, stage.GetDefaultPrim(), [str(body0[0]), str(body1[0])])
    fixed, moving = np.asarray(points[str(body0[0])]), np.asarray(points[str(body1[0])])
    axis = {"X": [1., 0., 0.], "Y": [0., 1., 0.], "Z": [0., 0., 1.]}[str(joint.GetAxisAttr().Get())]
    def frame(position, rotation):
        q = rotation.Get(); return {"position_m": list(position.Get()), "quaternion_wxyz": [q.GetReal(), *list(q.GetImaginary())]}
    frame0 = frame(joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr())
    frame1 = frame(joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr())
    r0, r1 = [Rotation.from_quat(f["quaternion_wxyz"], scalar_first=True) for f in (frame0, frame1)]
    axis1 = r1.apply(axis); relative = moving - np.asarray(frame1["position_m"])
    radial = relative - np.outer(relative @ axis1, axis1)
    radius = float(np.linalg.norm(radial, axis=1).max())
    require(radius > .01 and np.isfinite(radius), "Native moving-part lever radius is invalid")
    closed_displacement_m = .002
    close_tolerance = 2. * math.asin(closed_displacement_m / (2. * radius))
    rotation90 = r0 * Rotation.from_rotvec(np.asarray(axis) * (math.pi / 2)) * r1.inv()
    opened = rotation90.apply(moving - np.asarray(frame1["position_m"])) + frame0["position_m"]
    separation = np.maximum(fixed.min(0) - opened.max(0), opened.min(0) - fixed.max(0))
    require(float(separation.max()) > 0, "Right-angle opening does not separate native part bounds; independent geometry review required")
    output = Path(output).absolute(); output.mkdir(parents=True, exist_ok=False)
    records = [binding[k] for k in ("source", "receipt", "object_urdf", "hand_urdf")]
    records += binding["asset_files"] + binding["identity_inputs"]
    records += [sources.runtime.artifact(module.__file__) for module in
                (sources, sources.registry, sources.runtime, native)]
    records += [sources.runtime.artifact(__file__)]
    frozen = {row["path"]: row for row in records}
    contract = {"schema_version": VERSION, "number": number, "source_identity": binding["identity"],
        "task_name": "Robot-actuated box opening and reclosing",
        "instruction": "Open the box by at least a right angle, hold it open, then close it and leave it stable.",
        "source_grounding": {"source_action": "use box", "annotation_provider": annotation["provider"],
            "retained_verb_labels": annotation["action_labels"], "annotation_member_sha256": annotation["member_sha256"],
            "authored_scope": "One open/reclose cycle, independently defined before model evaluation",
            "full_recording_cycle_count_or_timing_reproduction": "NOT_VALIDATED"},
        "original_source_use_checker": "ABSENT", "existing_task_criteria_modified": False,
        "fixed_body": "/World/Object/Geometry/bottom", "moving_body": "/World/Object/Geometry/bottom/top",
        "joint_name": "rotation", "joint_axis": axis, "joint_frame0": frame0,
        "native_limits_rad": [low, high],
        "required_reset": {"status": "PASS_DECLARED_RESET", "source_sha256": binding["source"]["sha256"],
            "initial_hinge_angle_rad": binding["state"]["object_joint_rad"],
            "initial_hinge_tolerance_rad": 1e-6,
            "initial_hinge_speed_tolerance_rad_s": 1e-8,
            "object_root_pose_verified_before_first_recorded_callback": True},
        "goals": {"open_angle_rad": math.pi / 2, "open_hold_s": .5,
            "closed_reference_rad": low, "closed_tolerance_rad": close_tolerance,
            "terminal_hold_s": .5, "terminal_root_linear_speed_m_s": .02,
            "terminal_root_angular_speed_rad_s": .1, "terminal_hinge_speed_rad_s": .1,
            "minimum_robot_work_per_direction_J": .001},
        "threshold_basis": {"open": "90-degree native rotation separates the two part input-geometry AABBs",
            "open_part_AABB_separation_m": float(separation.max()), "moving_part_maximum_hinge_radius_m": radius,
            "closed": "Maximum moving collision-vertex displacement from native closed reference is at most2mm",
            "closed_displacement_m": closed_displacement_m,
            "work": "Prospective1mJ minimum positive measured contact work in each direction; equivalent to1N over1mm. Validate sensor sign/noise using physical positive and negative controls before inference.",
            "stability": "Prospective half-second stable goal windows; fixed speed tolerances are authored task parameters"},
        "measurements": {"clock": "actual_physics_callbacks", "physics_dt_s": 1 / 240,
            "max_gap_s": 1 / 240 + 1e-7, "hinge_angle": "actual passive articulation DOF readback",
            "work": "Trapezoidal generalized contact torque integrated against measured hinge displacement at every physics callback",
            "contact_force_reference": "force_on_object_world", "contact_wrench_sign_validation_required": True,
            "normal_and_friction_point_forces_required": True, "all_declared_robot_patch_coverage_required": True},
        "required_control_audit": {"physics_engine": "physx", "object_control": "passive_dynamic_contact",
            "object_pose_writes_after_reset": 0, "object_velocity_writes_after_reset": 0,
            "object_force_writes_after_reset": 0, "object_drive_targets_after_reset": 0,
            "kinematic_replay": False},
        "source_binding": binding, "generator": sources.runtime.artifact(__file__),
        "frozen_inputs": [frozen[path] for path in sorted(frozen)],
        "status": "PROSPECTIVE_CONTRACT_REQUIRES_PHYSICAL_CONTROLS_AND_INFERENCE_ADAPTER",
        "source_persona_outcome": "NOT_VALIDATED"}
    sources.runtime.save(output / "contract.json", contract)
    return contract


def check(contract, telemetry):
    """Score one actual-measurement stream; authenticity is audited upstream."""
    result = {"schema_version": VERSION, "task_outcome": "NOT_EVALUABLE", "physical_validity": "NOT_EVALUABLE",
              "accepted_task_success": False, "source_persona_outcome": "NOT_VALIDATED", "issues": [],
              "original_source_reconstruction": "NOT_VALIDATED", "input_authenticity": "REQUIRES_FROZEN_PRODUCER_RAW_TRACE_AND_RUNTIME_AUDIT"}
    try:
        require(contract.get("schema_version") == VERSION and telemetry.get("schema_version") == VERSION, "Unknown box use contract/measurement schema")
        require(telemetry.get("number") == contract["number"] and telemetry.get("moving_body") == contract["moving_body"], "Measured source/moving-body binding differs")
        for key, value in contract["required_control_audit"].items():
            require(telemetry.get("control_audit", {}).get(key) == value, "Object control audit lacks passive physical execution: " + key)
        require(telemetry.get("contact_wrench_sign_validated") is True and telemetry.get("all_robot_patches_complete") is True,
                "Contact wrench signs and complete robot patch coverage require physical calibration")
        require(telemetry.get("point_force_components_acquired") == ["normal", "friction"],
                "Both actual normal and friction point-force buffers must be acquired")
        reset = telemetry.get("reset", {}); expected = contract["required_reset"]
        for key in ("status", "source_sha256", "object_root_pose_verified_before_first_recorded_callback"):
            require(reset.get(key) == expected[key], "Exact source reset verification missing: " + key)
        require(type(reset.get("initial_hinge_angle_rad")) in (int, float) and
                abs(reset["initial_hinge_angle_rad"] - expected["initial_hinge_angle_rad"]) <= expected["initial_hinge_tolerance_rad"],
                "Initial hinge readback differs from the exact source first frame")
        require(type(reset.get("initial_hinge_speed_rad_s")) in (int, float) and
                abs(reset["initial_hinge_speed_rad_s"]) <= expected["initial_hinge_speed_tolerance_rad_s"],
                "Initial passive hinge velocity was not reset")
        robots = telemetry.get("robot_bodies")
        require(isinstance(robots, list) and robots and len(set(robots)) == len(robots), "Declare actual robot contact-body set")
        frames = telemetry.get("frames")
        require(frames is not None and not isinstance(frames, (str, bytes, dict)), "Missing actual measured frames")
        frames = iter(frames)
        goals, measure = contract["goals"], contract["measurements"]
        previous = None; open_start = None; open_done = None; work_open = work_close = 0.
        parsed = deque(); violation = 0.; frame_count = 0; maximum_angle = -math.inf
        for frame in frames:
            require(frame.get("valid") is True, "Invalid measured physical frame")
            t, q, qdot, callback = frame.get("t"), frame.get("q_rad"), frame.get("qdot_rad_s"), frame.get("callback_index")
            require(all(type(v) in (int, float) and math.isfinite(v) for v in (t, q, qdot)) and t >= 0
                    and type(callback) is int and callback > 0, "Finite post-reset callback measurements required")
            torque = joint_contact_moment(frame["hinge_origin_world_m"], frame["hinge_axis_world"], frame["contacts"],
                                          moving_body=contract["moving_body"], robot_bodies=robots)
            speed = float(np.linalg.norm(vec(frame["root_linear_velocity_m_s"], "Measured root linear velocity")))
            angular = float(np.linalg.norm(vec(frame["root_angular_velocity_rad_s"], "Measured root angular velocity")))
            if previous is not None:
                require(callback == previous["callback"] + 1 and 0 < t - previous["t"] <= measure["max_gap_s"], "Every actual physics callback must be retained in order")
                require(abs((t - previous["t"]) - measure["physics_dt_s"]) <= 1e-7, "Measured physics callback DT differs")
                dq = q - previous["q"]
                work = .5 * (torque + previous["torque"]) * dq
                if open_done is None and dq > 0: work_open += work
                if open_done is not None and dq < 0: work_close += work
            if open_done is None:
                if q >= goals["open_angle_rad"]:
                    if open_start is None: open_start = t
                    if t - open_start >= goals["open_hold_s"] - 1e-7: open_done = t
                else: open_start = None
            low, high = contract["native_limits_rad"]
            violation = max(violation, low - q, q - high)
            previous = {"t": t, "q": q, "qdot": qdot, "torque": torque, "callback": callback}
            parsed.append({**previous, "root_speed": speed, "root_angular_speed": angular})
            frame_count += 1; maximum_angle = max(maximum_angle, q)
            while len(parsed) > 1 and parsed[1]["t"] < t - goals["terminal_hold_s"] - 1e-7:
                parsed.popleft()
        require(frame_count >= 2, "Missing actual measured frames")
        final_t = parsed[-1]["t"]
        final = [row for row in parsed if row["t"] >= final_t - goals["terminal_hold_s"] - 1e-7]
        enough = final[-1]["t"] - final[0]["t"] >= goals["terminal_hold_s"] - 1e-7
        closed = enough and all(abs(row["q"] - goals["closed_reference_rad"]) <= goals["closed_tolerance_rad"] for row in final)
        stable = enough and all(row["root_speed"] <= goals["terminal_root_linear_speed_m_s"]
                                and row["root_angular_speed"] <= goals["terminal_root_angular_speed_rad_s"]
                                and abs(row["qdot"]) <= goals["terminal_hinge_speed_rad_s"] for row in final)
        checks = {"opened_and_held": open_done is not None, "terminal_closed": closed, "terminal_stable": stable,
                  "robot_positive_opening_work": work_open >= goals["minimum_robot_work_per_direction_J"],
                  "robot_positive_closing_work": work_close >= goals["minimum_robot_work_per_direction_J"]}
        outcome = "PASS" if all(checks.values()) else "FAIL"
        physics = "PASS_NATIVE_HINGE_BOUNDS" if violation <= 1e-6 else "FAIL_NATIVE_HINGE_BOUNDS"
        result.update(task_outcome=outcome, physical_validity=physics, accepted_task_success=outcome == "PASS" and violation <= 1e-6,
            checks=checks, metrics={"maximum_angle_rad": maximum_angle, "final_angle_rad": parsed[-1]["q"],
                "actual_measured_frames": frame_count,
                "robot_opening_work_J": work_open, "robot_closing_work_J": work_close,
                "open_hold_completed_at_s": open_done, "native_limit_violation_max_rad": violation})
    except (ValueError, KeyError, TypeError) as exc:
        result["issues"].append(str(exc))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--root", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("preflight"); p.add_argument("--contract", type=Path, required=True)
    p = sub.add_parser("check"); p.add_argument("--contract", type=Path, required=True); p.add_argument("--telemetry", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        c = build_contract(args.root, args.out); print(json.dumps({"status": c["status"], "number": c["number"], "goals": c["goals"]}))
    elif args.command == "preflight":
        print(json.dumps(preflight(sources.read(args.contract))))
    else:
        c = sources.read(args.contract); frozen = preflight(c)
        result = check(c, sources.read(args.telemetry)); result["preflight"] = frozen; sources.runtime.save(args.out, result)
        print(json.dumps({"task_outcome": result["task_outcome"], "accepted_task_success": result["accepted_task_success"]}))


if __name__ == "__main__": main()
