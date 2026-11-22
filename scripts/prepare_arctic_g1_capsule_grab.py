"""Author clip 425's bounded G1 capsule-grasp engineering controls on CPU.

Measured same-object capsule calibration supplies evaluator-only palm geometry
and finger preshape/compression. No ketchup grip, human future trajectory,
object-state command or model inference is used. A new three-control physical
gate must validate the transferred candidate before actual policy evaluation.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

from arctic_g1_kinematics import load_candidate, matrix_pose, pose_matrix
import author_arctic_g1_placement as placement
import author_arctic_g1_reset_pose as reset
import prepare_arctic_g1_candidate as base


def calibration(path):
    data = json.loads(Path(path).read_text())
    if (data.get("schema_version") != "b06.capsule_native_engineering_calibration/1"
            or data.get("reference_number") != 411 or data.get("model_calls") != 0
            or data.get("reference_task") != "PASS" or data.get("reference_quality") != "PASS"
            or data.get("selected_contact_link") != "right_index_elastomer"
            or data.get("opposing_contact_link") != "right_thumb_elastomer"):
        raise ValueError("Require the same-native-capsule zero-model pad/pad calibration")
    for item in data["reference_evidence"].values():
        if base.artifact(item["path"]) != item:
            raise ValueError("Historical engineering calibration evidence changed")
    report = json.loads(Path(data["reference_evidence"]["verification.json"]["path"]).read_text())
    if (report.get("model_calls") != 0 or report.get("strict_task_outcome") != "PASS"
            or report.get("physical_quality", {}).get("status") != "PASS"
            or report.get("trace_sha256") != data["reference_evidence"]["trace.jsonl.gz"]["sha256"]):
        raise ValueError("Historical measured control does not authenticate a passing capsule calibration")
    controls = json.loads(Path(data["reference_evidence"]["scripted_interface_controls.json"]["path"]).read_text())
    fingers = [row["action"] for row in controls["events"] if row["action"]["skill"] == "command_hand_joints"]
    if len(fingers) != 2:
        raise ValueError("Expected the capsule-specific preshape and compression commands")
    for key, action in zip(("preshape_joint_targets_rad", "compression_joint_targets_rad"), fingers):
        if data[key] != {row["joint"]: row["position_rad"] for row in action["joints"]}:
            raise ValueError("Capsule calibration finger commands differ from the measured control")
    moves = [row for row in controls["events"] if row["action"]["skill"] == "move_fixture"][-3:]
    if len(data["palm_waypoints"]) != 3 or len(moves) != 3 or any(
            abs(row["source_measured_elapsed_s"] - event["end_s"]) > 1e-5
            for row, event in zip(data["palm_waypoints"], moves)):
        raise ValueError("Capsule calibration must match the three recorded final approach endpoints")
    baseline, targets = None, [None] * len(data["palm_waypoints"])
    with gzip.open(data["reference_evidence"]["trace.jsonl.gz"]["path"], "rt") as stream:
        for line in stream:
            frame = json.loads(line)
            if baseline is None and frame["t"] >= 1. - 1e-6:
                body = frame["bodies"]["/World/Object/Geometry/bottom"]
                baseline = pose_matrix(body["position_m"], body["quaternion_wxyz"])
            for index, row in enumerate(data["palm_waypoints"]):
                if targets[index] is None and frame["t"] >= row["source_measured_elapsed_s"] - 1e-6:
                    body = frame["bodies"]["/World/Fixture/Hand/Geometry/right_hand_C_MC"]
                    targets[index] = pose_matrix(body["position_m"], body["quaternion_wxyz"])
            if baseline is not None and all(target is not None for target in targets):
                break
    if baseline is None or any(target is None for target in targets):
        raise ValueError("Measured capsule calibration rows are incomplete")
    base_pose = data["precontact_object_pose"]
    if not np.allclose(pose_matrix(base_pose["position_m"], base_pose["orientation_wxyz"]), baseline, rtol=0., atol=1e-7):
        raise ValueError("Capsule precontact object frame differs from raw measurements")
    for row, target in zip(data["palm_waypoints"], targets):
        pose = row["palm_in_precontact_object_frame"]
        if not np.allclose(pose_matrix(pose["position_m"], pose["orientation_wxyz"]),
                           np.linalg.inv(baseline) @ target, rtol=0., atol=1e-7):
            raise ValueError("Capsule calibration palm coordinates differ from raw measured poses")
    return data


def native_geometry_equivalence(parent, spec, data):
    """Compare native input geometry, without treating it as cooked contacts."""
    from pxr import Usd, UsdPhysics
    from scipy.spatial import cKDTree
    import arctic_grasp_physx as native
    old = json.loads(Path(data["reference_evidence"]["scene.json"]["path"]).read_text())
    if old["object_family"] != "capsulemachine":
        raise ValueError("A capsule grip requires matching native object geometry")
    stage = Usd.Stage.Open(str(Path(parent) / spec["scene"]))
    old_stage = Usd.Stage.Open(data["reference_evidence"]["initial.usda"]["path"])
    old_joints = {p.GetName(): p for p in old_stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    joint_attrs = ("physics:localPos0", "physics:localPos1", "physics:localRot0", "physics:localRot1",
                   "physics:axis", "physics:lowerLimit", "physics:upperLimit")
    for name in spec["source"]["hand_joints"]:
        before, after = old_joints[name], stage.GetPrimAtPath(spec["joints"][name]["path"])
        if any(repr(before.GetAttribute(attr).Get()) != repr(after.GetAttribute(attr).Get()) for attr in joint_attrs):
            raise ValueError("Capsule calibration and native G1 hand joint frames/axes/limits differ")
    current = native.owned_collision_vertices(stage, stage.GetPrimAtPath("/World/Object"), spec["object_bodies"])
    hand = native.owned_collision_vertices(stage, stage.GetPrimAtPath("/World/Robot/RightHand"), spec["hand_links"]["right"].values())
    groups = [(old["object_collider_points_body"], current), (old["hand_collider_points_body"], hand)]
    rows = []
    for before, after in groups:
        a = {Path(k).name: np.asarray(v) for k, v in before.items() if v}
        b = {Path(k).name: np.asarray(v) for k, v in after.items() if v}
        if set(a) != set(b):
            raise ValueError("Native capsule/hand collision geometry inventory differs")
        for name in a:
            if a[name].shape != b[name].shape:
                raise ValueError("Native capsule/hand collision point counts differ")
            error = max(float(cKDTree(a[name]).query(b[name])[0].max()),
                        float(cKDTree(b[name]).query(a[name])[0].max()))
            if error > 1e-7:
                raise ValueError("Native capsule/hand geometry differs from the measured calibration")
            rows.append({"body": name, "native_input_vertices": len(a[name]), "symmetric_nearest_vertex_error_m": error})
    for name, limits in old["hand_joint_limits_rad"].items():
        if not np.allclose(limits, spec["joints"][name]["limits_rad"], rtol=0., atol=1e-7):
            raise ValueError("Capsule calibration and native G1 hand motor limits differ")
    return {"scope": "Native body-local input collision points and hand limits; no cooked-contact or force prediction",
            "body_count": len(rows), "maximum_symmetric_nearest_vertex_error_m": max(row["symmetric_nearest_vertex_error_m"] for row in rows),
            "rows": rows, "matching_hand_limits": True, "native_hand_joint_frames_axes_limits_checked": 22,
            "calibration_pair": ["right_index_elastomer", "right_thumb_elastomer"]}


def world_targets(source, data, *, measured_object_pose=None):
    object_pose = np.eye(4) if measured_object_pose is None else np.asarray(measured_object_pose)
    if measured_object_pose is None:
        object_pose[:3, :3] = Rotation.from_rotvec(source["object_axis_angle"]).as_matrix()
        object_pose[:3, 3] = source["object_position"]
    return [object_pose @ pose_matrix(row["palm_in_precontact_object_frame"]["position_m"],
                                      row["palm_in_precontact_object_frame"]["orientation_wxyz"])
            for row in data["palm_waypoints"]]


def settled_object_pose(parent, episode, guard_path):
    episode = Path(episode).resolve(strict=True)
    current_worker = (episode / "verification.json").is_file()
    report_path = episode / ("verification.json" if current_worker else "motor_smoke.json")
    report = json.loads(report_path.read_text())
    guard = json.loads(Path(guard_path).read_text())
    candidate_record = base.artifact(Path(parent) / "g1_candidate.json")
    if current_worker:
        descriptor = report.get("job", {})
        job_file = Path(descriptor["path"])
        if base.artifact(job_file) != descriptor:
            raise ValueError("Settling worker job binding changed")
        job = json.loads(job_file.read_text())
        valid = (report.get("schema_version") == "arctic.g1_grasp_execution/1"
                 and report.get("status") == "PHYSICAL_CONTROL_COMPLETED"
                 and report.get("physical_execution_completed") is True
                 and job.get("candidate_spec") == candidate_record and job.get("mode") == "no_action")
    else:
        valid = (report.get("schema_version") == "arctic.g1_motor_smoke/1"
                 and report.get("status") == "PASS_MOTOR_READBACK"
                 and report.get("candidate_spec") == candidate_record)
    if (not valid or report.get("number") != 425 or report.get("mode") != "no_action"
            or report.get("model_calls") != 0
            or guard.get("status") != "exited" or guard.get("child_exit_code") != 0 or guard.get("stop_reason") is not None):
        raise ValueError("Require a healthy same-clip no-action settling measurement")
    command = guard.get("command", [])
    argument, expected = ("--job", job_file.parent) if current_worker else ("--prepared", Path(parent))
    if (argument not in command or "--out" not in command
            or Path(command[command.index(argument) + 1]).resolve() != expected.resolve()
            or Path(command[command.index("--out") + 1]).resolve() != episode):
        raise ValueError("Settling guard belongs to another candidate or episode")
    trace = episode / ("trace.jsonl.gz" if current_worker else "measured_trace.jsonl")
    if ((current_worker and (report.get("trace_file") != trace.name or report.get("trace_sha256") != base.digest(trace)))
            or (not current_worker and report.get("trace") != base.artifact(trace))):
        raise ValueError("Settling trace does not match its raw readback report")
    opener = gzip.open if current_worker else open
    with opener(trace, "rt") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    time_key = "t" if current_worker else "time_s"
    frames = [row for row in rows if row[time_key] >= 1. - 1e-6]
    if len(frames) < 2 or abs(frames[0][time_key] - 1.) > 1e-6:
        raise ValueError("Require the measured one-second settling baseline and later stability samples")
    poses = []
    for row in frames:
        if current_worker:
            body = row["bodies"]["/World/Object/Geometry/bottom"]
            poses.append(pose_matrix(body["position_m"], body["quaternion_wxyz"]))
        else:
            index = row["body_paths"].index("/World/Object/Geometry/bottom")
            poses.append(pose_matrix(row["body_positions_m"][index], row["body_quaternions_wxyz"][index]))
    error = max(float(np.max(np.abs(pose - poses[0]))) for pose in poses)
    if error > 1e-4:
        raise ValueError("Passive capsule did not stabilize in the measured no-action interval")
    return poses[0], {"scope": "Same-source no-action passive settle; a new reset/control gate remains required",
                      "worker_protocol": "CURRENT_EXPLICIT_RESET_GRASP_WORKER" if current_worker else "BOOTSTRAP_MOTOR_PROBE_ESTIMATE_ONLY",
                      "report": base.artifact(report_path), "guard": base.artifact(guard_path), "trace": base.artifact(trace),
                      "baseline_time_s": frames[0][time_key], "measured_object_pose": matrix_pose(poses[0]),
                      "stability_world_matrix_max_difference": error, "object_pose_commands_after_reset": 0}


def prepare(parent, output, calibration_file, *, settle_episode, settle_guard,
            shoulder_offset_m=(-.42, 0., .26), yaw_degrees=0., preserve_candidate=False):
    model, spec = load_candidate(parent)
    if spec["number"] != 425 or spec["source"]["native_binding"]["object_family"] != "capsulemachine":
        raise ValueError("This representative is the exact clip 425 capsule grab")
    original = json.loads(Path(spec["original_checker"]["path"]).read_text())
    if original.get("task_rules", {}).get("require_lift") is not False:
        raise ValueError("Original table-supported stable-grasp criteria must be unchanged")
    offset = np.asarray(shoulder_offset_m, dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all() or np.linalg.norm(offset) > .8:
        raise ValueError("Declare a finite bounded authored shoulder offset")
    data = calibration(calibration_file)
    geometry = native_geometry_equivalence(parent, spec, data)
    measured_object, settled = settled_object_pose(parent, settle_episode, settle_guard)
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError("Use a fresh capsule engineering attempt")
    q = spec["initial_joint_positions_rad"]
    hand_names = set(spec["source"]["hand_joints"])
    for name in ("preshape_joint_targets_rad", "compression_joint_targets_rad"):
        if set(data[name]) != hand_names:
            raise ValueError("Calibration hand motor inventory differs from native clip 425")
        model.validate_q({**q, **data[name]})
    output.mkdir(parents=True)
    shutil.copyfile(__file__, output / "engineering_author_snapshot.py")
    shutil.copyfile(calibration_file, output / "capsule_calibration.json")
    goals = world_targets(spec["source"], data, measured_object_pose=measured_object)
    axis = np.asarray(model.reach_bound(q, goals[-1][:3, 3])["axis_origin_m"])
    wrist = model.forward(q, spec["hand_mounts"]["right"]["wrist_body"])[:3, 3]
    desired_axis = measured_object[:3, 3] + offset
    rotate = Rotation.from_euler("z", yaw_degrees, degrees=True).as_matrix()
    desired_wrist = desired_axis + rotate @ (wrist - axis)
    placed = Path(parent).resolve() if preserve_candidate else output / "placed"
    if not preserve_candidate:
        placement.author(parent, placed, neutral_wrist_position_m=desired_wrist.tolist(), yaw_delta_degrees=yaw_degrees)
    model, placed_spec = load_candidate(placed)
    current = dict(placed_spec["initial_joint_positions_rad"])
    solutions = []
    for target in goals:
        pose = matrix_pose(target)
        fit = model.solve(current, pose["position_m"], pose["orientation_wxyz"], max_nfev=700, restarts=8)
        solutions.append({"world_target": pose, "ik": fit})
        if fit["success"]:
            current.update(fit["joint_targets_rad"])
    summary = {"schema_version": "arctic.g1_capsule_engineering_transfer/1", "number": 425,
        "status": "IK_UNREACHED_REQUIRES_ENGINEERING_REVIEW", "author": base.artifact(output / "engineering_author_snapshot.py"),
        "calibration": base.artifact(output / "capsule_calibration.json"), "parent_candidate": base.artifact(Path(parent) / "g1_candidate.json"),
        "source_sha256": spec["source"]["source_sha256"], "source_config_sha256": spec["source_config_sha256"],
        "original_require_lift": False, "source_arrays_changed": False, "native_limits_changed": False,
        "checker_thresholds_changed": False, "new_simulations": 0, "new_model_calls": 0,
        "source_persona_outcome": "NOT_EVALUATED", "task_outcome": "NOT_EVALUATED",
        "selected_contact_link": "right_index_elastomer", "opposing_contact_link": "right_thumb_elastomer",
        "grasp_object_part": "base", "world_shoulder_offset_from_object_m": offset.tolist(),
        "authored_yaw_delta_degrees": yaw_degrees, "waypoints": solutions,
        "native_geometry_equivalence": geometry,
        "passive_settling_calibration": settled,
        "target_basis": "Measured same-clip precontact passive object pose; source reset/arrays unchanged",
        "candidate_unchanged": preserve_candidate,
        "engineering_plans_are_policy_inputs": False}
    if all(row["ik"]["success"] for row in solutions):
        final = placed if preserve_candidate else output / "candidate"
        final_spec = placed_spec if preserve_candidate else reset.author(placed, final, joint_targets_rad=solutions[0]["ik"]["joint_targets_rad"])
        neutral = {n: 0. for n in hand_names}
        preshape = data["preshape_joint_targets_rad"]
        arm = [{"joint_targets_rad": row["ik"]["joint_targets_rad"], "duration_s": duration}
               for row, duration in zip(solutions, (2., 3., 3.))]
        for mode, fingers in [("positive", data["compression_joint_targets_rad"]), ("wrong_action", neutral)]:
            steps = [{"joint_targets_rad": neutral, "duration_s": 2.},
                     {"joint_targets_rad": preshape if mode == "positive" else neutral, "duration_s": 2.},
                     *arm, {"joint_targets_rad": fingers, "duration_s": 3.}]
            base.save(output / f"{mode}_motor_plan.json", {"schema_version": "arctic.g1_joint_motor_plan/1", "steps": steps})
        summary.update(status="CPU_AUTHORED_REQUIRES_THREE_PHYSICAL_CONTROLS", candidate=str(final),
                       candidate_spec=base.artifact(final / "g1_candidate.json"),
                       reset_geometry=final_spec["initial_geometry_screen"],
                       evaluator_only_plans={mode: base.artifact(output / f"{mode}_motor_plan.json")
                                             for mode in ("positive", "wrong_action")})
    base.save(output / "engineering_transfer.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settle-episode", type=Path, required=True)
    parser.add_argument("--settle-guard", type=Path, required=True)
    parser.add_argument("--shoulder-offset-m", type=float, nargs=3, default=(-.42, 0., .26))
    parser.add_argument("--yaw-degrees", type=float, default=0.)
    parser.add_argument("--preserve-candidate", action="store_true", help="Generate only source-specific plans on the matched no-op candidate")
    args = parser.parse_args()
    result = prepare(args.parent, args.out, args.calibration, settle_episode=args.settle_episode, settle_guard=args.settle_guard,
                     shoulder_offset_m=args.shoulder_offset_m, yaw_degrees=args.yaw_degrees, preserve_candidate=args.preserve_candidate)
    print(json.dumps({"number": 425, "status": result["status"], "ik_success": [s["ik"]["success"] for s in result["waypoints"]]}))


if __name__ == "__main__":
    main()
