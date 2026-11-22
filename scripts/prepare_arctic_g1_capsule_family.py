"""Prospective native capsule-grab transfers for clips 411, 414 and 439.

CPU authoring uses authenticated same-clip settling measurements and the
measured same-object capsule calibration. Bootstrap motor traces are explicitly
provisional. Current-reset no-op jobs must precede final control-plan acceptance.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

import arctic_g1_grasp_run as physical
from arctic_g1_kinematics import load_candidate, matrix_pose, pose_matrix
import author_arctic_g1_placement as placement
import author_arctic_g1_reset_pose as reset
import prepare_arctic_g1_candidate as base
from audit_arctic_g1_initial_collisions import audit
from prepare_arctic_g1_capsule_grab import calibration, native_geometry_equivalence, world_targets


ELIGIBLE = (411, 414, 439)


def settling(parent, number, episode, guard_file):
    episode = Path(episode).resolve(strict=True)
    current = (episode / "verification.json").is_file()
    report_file = episode / ("verification.json" if current else "motor_smoke.json")
    report = json.loads(report_file.read_text())
    guard = json.loads(Path(guard_file).read_text())
    valid = (report.get("number") == number and report.get("mode") == "no_action" and report.get("model_calls") == 0
             and guard.get("status") == "exited" and guard.get("child_exit_code") == 0 and guard.get("stop_reason") is None)
    if current:
        job = Path(report["job"]["path"])
        valid = valid and report["job"] == base.artifact(job)
        data = json.loads(job.read_text())
        valid = valid and data["candidate_spec"] == base.artifact(Path(parent) / "g1_candidate.json")
        valid = valid and data.get("schema_version") == "arctic.g1_grasp_job/1" and data.get("mode") == "no_action" and data.get("number") == number
        valid = valid and report.get("schema_version") == "arctic.g1_grasp_execution/1"
        valid = valid and report.get("status") == "PHYSICAL_CONTROL_COMPLETED" and report.get("physical_execution_completed") is True
        argument, expected = "--job", job.parent
        trace = episode / "trace.jsonl.gz"
        valid = valid and report.get("trace_file") == trace.name and report.get("trace_sha256") == base.digest(trace)
    else:
        valid = valid and report.get("schema_version") == "arctic.g1_motor_smoke/1" and report.get("status") == "PASS_MOTOR_READBACK" and report.get("candidate_spec") == base.artifact(Path(parent) / "g1_candidate.json")
        argument, expected = "--prepared", Path(parent)
        trace = episode / "measured_trace.jsonl"
        valid = valid and report.get("trace") == base.artifact(trace)
    command = guard.get("command", [])
    valid = valid and argument in command and "--out" in command
    if valid:
        valid = (Path(command[command.index(argument) + 1]).resolve() == expected.resolve()
                 and Path(command[command.index("--out") + 1]).resolve() == episode)
    if not valid:
        raise ValueError("Need a healthy exact same-source no-action trace/guard/candidate binding")
    opener = gzip.open if current else open
    poses, times = [], []
    with opener(trace, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            t = row["t" if current else "time_s"]
            if t < 1. - 1e-6:
                continue
            if current:
                body = row["bodies"]["/World/Object/Geometry/bottom"]
                pose = pose_matrix(body["position_m"], body["quaternion_wxyz"])
            else:
                index = row["body_paths"].index("/World/Object/Geometry/bottom")
                pose = pose_matrix(row["body_positions_m"][index], row["body_quaternions_wxyz"][index])
            poses.append(pose); times.append(t)
    if len(poses) < 2 or abs(times[0] - 1.) > 1e-6:
        raise ValueError("Missing one-second passive-settle baseline/stability samples")
    error = max(float(np.max(np.abs(pose - poses[0]))) for pose in poses)
    if error > 1e-4:
        raise ValueError("Passive capsule does not stabilize sufficiently for this static calibration")
    return poses[0], {"protocol": "CURRENT_EXPLICIT_RESET_NO_ACTION" if current else "BOOTSTRAP_MOTOR_ESTIMATE_ONLY",
        "report": base.artifact(report_file), "guard": base.artifact(guard_file), "trace": base.artifact(trace),
        "baseline_time_s": times[0], "world_matrix_stability_max_difference": error,
        "measured_object_pose": matrix_pose(poses[0])}


def placement_options(object_xyz, goals):
    delta = goals[-1][:2, 3] - object_xyz[:2]
    axis = int(np.argmax(np.abs(delta)))
    sign = 1. if delta[axis] >= 0 else -1.
    sides = [(axis, sign), (1-axis, 1.), (1-axis, -1.), (axis, -sign)]
    for height in (.26, .24, .28):
        for coordinate, direction in sides:
            offset = np.array([0., 0., height]); offset[coordinate] = .42 * direction
            yaw = (180. if direction > 0 else 0.) if coordinate == 0 else (-90. if direction > 0 else 90.)
            yield offset, yaw


def prepare(root, output, *, number, parent, settle_episode, settle_guard, calibration_file, preserve_candidate=False):
    if number not in ELIGIBLE:
        raise ValueError("The prospective capsule family is restricted to 411, 414 and 439")
    root, parent, output = Path(root).resolve(strict=True), Path(parent).resolve(strict=True), Path(output).absolute()
    if output.exists():
        raise FileExistsError("Keep previous attempts; use a fresh family directory")
    model, spec = load_candidate(parent)
    if spec["number"] != number or spec["source"]["native_binding"]["object_family"] != "capsulemachine":
        raise ValueError("Native source identity is not the requested capsule grab")
    if json.loads(Path(spec["original_checker"]["path"]).read_text())["task_rules"]["require_lift"] is not False:
        raise ValueError("Keep the original table-supported stable-grasp criteria")
    data = calibration(calibration_file)
    geometry = native_geometry_equivalence(parent, spec, data)
    object_pose, measured = settling(parent, number, settle_episode, settle_guard)
    if preserve_candidate and measured["protocol"] != "CURRENT_EXPLICIT_RESET_NO_ACTION":
        raise ValueError("Final preserved-candidate plans require the current reset worker's matched no-op")
    output.mkdir(parents=True)
    shutil.copyfile(__file__, output / "family_author_snapshot.py")
    shutil.copyfile(calibration_file, output / "capsule_calibration.json")
    goals = world_targets(spec["source"], data, measured_object_pose=object_pose)
    q = dict(spec["initial_joint_positions_rad"])
    for name in ("preshape_joint_targets_rad", "compression_joint_targets_rad"):
        model.validate_q({**q, **data[name]})
    diagnostics = []
    options = [(None, 0.)] if preserve_candidate else placement_options(object_pose[:3, 3], goals)
    chosen = None
    for index, (offset, yaw) in enumerate(options):
        placed = parent
        if not preserve_candidate:
            axis = np.asarray(model.reach_bound(q, goals[-1][:3, 3])["axis_origin_m"])
            wrist = model.forward(q, spec["hand_mounts"]["right"]["wrist_body"])[:3, 3]
            R = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
            desired = object_pose[:3, 3] + offset + R @ (wrist-axis)
            placed = output / f"placement_{index:02d}"
            placement.author(parent, placed, neutral_wrist_position_m=desired.tolist(), yaw_delta_degrees=yaw)
        current_model, current_spec = load_candidate(placed)
        current = dict(current_spec["initial_joint_positions_rad"])
        fits = []
        for target in goals:
            pose = matrix_pose(target)
            fit = current_model.solve(current, pose["position_m"], pose["orientation_wxyz"], max_nfev=500, restarts=6)
            fits.append({"world_target": pose, "ik": fit})
            if fit["success"]: current.update(fit["joint_targets_rad"])
        record = {"placement_index": index, "shoulder_offset_from_measured_object_m": None if offset is None else offset.tolist(),
                  "yaw_delta_degrees": yaw, "waypoints": fits}
        diagnostics.append(record)
        if not all(fit["ik"]["success"] for fit in fits):
            continue
        candidate = parent if preserve_candidate else output / f"candidate_{index:02d}"
        final = current_spec if preserve_candidate else reset.author(placed, candidate, joint_targets_rad=fits[0]["ik"]["joint_targets_rad"])
        record["reset_geometry"] = final["initial_geometry_screen"]
        complete_gate = audit(candidate)
        record["complete_collision_audit"] = complete_gate
        if complete_gate["status"] != "NO_POSITIVE_VOLUME_ROBOT_SCENE_INPUT_OVERLAP" or complete_gate["ignored_enabled_geometry_count"]:
            continue
        chosen = candidate, final, record
        break
    summary = {"schema_version": "arctic.g1_capsule_family_cpu/1", "number": number,
        "source_sha256": spec["source"]["source_sha256"], "source_config_sha256": spec["source_config_sha256"],
        "status": "NO_REVIEWED_COLLISION_CLEAR_IK_CANDIDATE", "author": base.artifact(output / "family_author_snapshot.py"),
        "calibration": base.artifact(output / "capsule_calibration.json"), "native_geometry_equivalence": geometry,
        "passive_settling": measured, "placement_search": diagnostics, "source_arrays_changed": False,
        "native_limits_changed": False, "checker_thresholds_changed": False, "new_simulations": 0,
        "new_model_calls": 0, "task_outcome": "NOT_EVALUATED", "source_persona_outcome": "NOT_EVALUATED",
        "candidate_unchanged": preserve_candidate, "engineering_plans_are_policy_inputs": False}
    summary["legacy_purpose_filtered_geometry_screen_is_incomplete"] = True
    if chosen:
        candidate, final, record = chosen
        neutral = {name: 0. for name in data["preshape_joint_targets_rad"]}
        arm = [{"joint_targets_rad": fit["ik"]["joint_targets_rad"], "duration_s": duration}
               for fit, duration in zip(record["waypoints"], (2.,3.,3.))]
        for mode in ("positive", "wrong_action"):
            base.save(output / f"{mode}_motor_plan.json", {"schema_version": "arctic.g1_joint_motor_plan/1", "steps": [
                {"joint_targets_rad": neutral, "duration_s": 2.},
                {"joint_targets_rad": data["preshape_joint_targets_rad"] if mode == "positive" else neutral, "duration_s": 2.},
                *arm, {"joint_targets_rad": data["compression_joint_targets_rad"] if mode == "positive" else neutral, "duration_s": 3.}]})
        summary.update(candidate=str(candidate), candidate_spec=base.artifact(candidate / "g1_candidate.json"), chosen_placement=record,
                       status="MATCHED_RESET_ENGINEERING_PLANS_NOT_EXECUTED" if preserve_candidate else "CPU_CANDIDATE_REQUIRES_CURRENT_RESET_NOOP",
                       plans={mode:base.artifact(output / f"{mode}_motor_plan.json")for mode in("positive","wrong_action")})
        if not preserve_candidate:
            job = output / "current_reset_no_action_job"
            physical.prepare(candidate, job, mode="no_action", selected="right_index_elastomer", opposing="right_thumb_elastomer", part="base")
            summary["current_reset_no_action_job"] = str(job)
    base.save(output / "capsule_family_preparation.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--number",type=int,choices=ELIGIBLE,required=True)
    for field in ("parent","settle-episode","settle-guard","calibration","out"):
        parser.add_argument("--"+field,type=Path,required=True)
    parser.add_argument("--preserve-candidate",action="store_true")
    a=parser.parse_args();d=prepare(a.root,a.out,number=a.number,parent=a.parent,settle_episode=a.settle_episode,
        settle_guard=a.settle_guard,calibration_file=a.calibration,preserve_candidate=a.preserve_candidate)
    print(json.dumps({"number":a.number,"status":d["status"],"candidate":d.get("candidate"),"no_action_job":d.get("current_reset_no_action_job")}))


if __name__=="__main__":main()
