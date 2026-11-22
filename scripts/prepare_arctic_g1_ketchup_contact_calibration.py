"""Fresh evaluator-only contact fixtures for repaired ketchup scenes421/448.

Small, source-specific closure adjustments use the measured contact geometry.
The right-arm waypoints, candidate/reset, native limits and checkers remain
frozen. An unused-left-hand action supplies448's independent wrong control.
No simulator/model is launched; all resulting outcomes require physical tests.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

import arctic_g1_grasp_run as physical
from arctic_g1_kinematics import AXES, load_candidate, pose_matrix
from arctic_trace_io import TraceTail, iter_trace
from audit_arctic_g1_initial_collisions import audit
import prepare_arctic_g1_candidate as base

VERSION = "arctic.g1_repaired_ketchup_contact_calibration/1"
ADJUSTMENTS = {421: {"right_index_MCP_AA": -.022},
               448: {"right_index_MCP_AA": -.035, "right_thumb_CMC_AA": .012}}


def adjusted_closure(plan, limits, changes):
    if plan.get("schema_version") != "arctic.g1_joint_motor_plan/1" or set(plan) != {"schema_version", "steps"}:
        raise ValueError("Require the exact private native-joint plan schema")
    result = copy.deepcopy(plan)
    last = result["steps"][-1]["joint_targets_rad"]
    for name, increment in changes.items():
        if name not in last or name not in limits or type(increment) not in (float, int) or not math.isfinite(increment) or not 0 < abs(increment) <= .05:
            raise ValueError("Require a small explicit existing final-closure joint adjustment")
        target = last[name] + increment
        if not limits[name][0] <= target <= limits[name][1]:
            raise ValueError("Calibrated closure exceeds the unchanged native bound")
        last[name] = target
    return result


def unused_hand_wrong_plan(candidate):
    name = "left_index_MCP_FE"
    initial = candidate["initial_joint_positions_rad"][name]
    low, high = candidate["joints"][name]["limits_rad"]
    target = initial + .1 if initial + .1 <= high else initial - .1
    if not low <= target <= high: raise ValueError("No bounded unused-hand action at this reset")
    return {"schema_version": "arctic.g1_joint_motor_plan/1", "steps": [
        {"joint_targets_rad": {name: target}, "duration_s": 2.}]}


def control_record(episode, guard_path):
    episode = Path(episode).resolve(strict=True); guard_path = Path(guard_path).resolve(strict=True)
    report = physical.read(episode / "verification.json"); guard = physical.read(guard_path)
    if (report.get("schema_version") != "arctic.g1_grasp_execution/1" or report.get("status") != "PHYSICAL_CONTROL_COMPLETED"
            or report.get("physical_execution_completed") is not True or report.get("model_calls") != 0):
        raise ValueError("Require a completed zero-model physical control")
    job_file = Path(report["job"]["path"])
    if base.artifact(job_file) != report["job"]: raise ValueError("Frozen physical job changed")
    job, candidate = physical.load_job(job_file.parent)
    if job["mode"] != "positive" or job["number"] not in ADJUSTMENTS:
        raise ValueError("Only the source-specific421/448 positive fixtures are supported")
    command = guard.get("command", [])
    try:
        match = (Path(command[command.index("--job") + 1]).resolve() == job_file.parent.resolve()
                 and Path(command[command.index("--out") + 1]).resolve() == episode
                 and any(str(value).endswith("/arctic_g1_grasp_run.py") for value in command))
    except (ValueError, IndexError): match = False
    if (not match or guard.get("status") != "exited" or guard.get("child_exit_code") != 0
            or guard.get("stop_reason") is not None or guard.get("cleanup", {}).get("remaining") != []
            or guard.get("cleanup_errors") != []):
        raise ValueError("Guard must certify this exact healthy executed control")
    trace = episode / "trace.jsonl.gz"
    if report.get("trace_file") != trace.name or base.digest(trace) != report.get("trace_sha256"):
        raise ValueError("Measured positive trace hash changed")
    tail = TraceTail(capacity=512)
    for row in iter_trace(trace): tail.append(row)
    final = physical.native.completion_window(tail.tail)
    return job, candidate, report, final


def path_forward(model, q, body):
    """Read-only native FK; raw measured coordinates are never clamped."""
    if set(q) != set(model.limits) or not all(math.isfinite(x) for x in q.values()):
        raise ValueError("Complete finite measured joint inventory required")
    transform = model.world_from_base.copy()
    for row, forward in model.paths[body]:
        motion = np.eye(4)
        if row["kind"] == "revolute": motion[:3, :3] = Rotation.from_rotvec(AXES[row["axis"]] * q[row["name"]]).as_matrix()
        step = row["frame0"] @ motion @ row["frame1_inverse"]
        transform = transform @ (step if forward else np.linalg.inv(step))
    return transform


def contact_adjustment_geometry(model, frames, sensors, joint, increment):
    patch_key, body_key = ("thumb_contact_patch", "thumb_contact_body") if "thumb" in joint else ("selected_contact_patch", "contact_body")
    body = sensors[body_key]; projections, derivatives, separations = [], [], []
    for frame in frames:
        q = dict(zip(frame["joint_names"], frame["joint_positions"]))
        patch = frame[patch_key]
        if (patch["body_pair"] != [sensors["grasp_object_body"], body] or not patch["points"] or not patch["valid"]
                or patch.get("force_vector_reference") != "force_on_object_in_world_axes"):
            raise ValueError("Required measured contact/proximity geometry is missing")
        force = np.asarray(patch["force_vector_N"], float)
        if np.linalg.norm(force) > 1e-9:
            direction = force / np.linalg.norm(force)
        else:
            direction = -np.mean(patch["normals"], axis=0)
            if np.linalg.norm(direction) < 1e-9: raise ValueError("Undefined measured proximity normal")
            direction /= np.linalg.norm(direction)
        actual = frame["bodies"][body]; pose = pose_matrix(actual["position_m"], actual["quaternion_wxyz"])
        current = path_forward(model, q, body)
        for point in patch["points"]:
            local = np.linalg.inv(pose) @ np.r_[point, 1.]
            plus = path_forward(model, {**q, joint: q[joint] + 1e-6}, body) @ local
            minus = path_forward(model, {**q, joint: q[joint] - 1e-6}, body) @ local
            derivative = (plus - minus)[:3] / 2e-6
            shifted = path_forward(model, {**q, joint: q[joint] + increment}, body) @ local
            projections.append(float((shifted - current @ local)[:3] @ direction))
            derivatives.append(float(derivative @ direction))
        separations.extend(patch["separations_m"])
    if not projections or min(projections) <= 0: raise ValueError("Proposed adjustment does not compress every measured patch point")
    return {"joint": joint, "increment_rad": increment, "body": body, "patch": patch_key,
        "contact_points_evaluated": len(projections), "normal_J_range_m_per_rad": [min(derivatives), max(derivatives)],
        "projected_compression_range_m": [min(projections), max(projections)],
        "measured_separation_range_m": [min(separations), max(separations)],
        "direction": "Measured force-on-object direction, or negative measured contact normal for zero-force proximity",
        "scope": "Geometric direction evidence only; force/outcome not predicted"}


def prepare(episode, guard, output):
    episode, guard = Path(episode).resolve(strict=True), Path(guard).resolve(strict=True)
    job, candidate, report, frames = control_record(episode, guard)
    model, _ = load_candidate(job["candidate_directory"])
    geometry_gate = audit(job["candidate_directory"])
    if geometry_gate["status"] != "NO_POSITIVE_VOLUME_ROBOT_SCENE_INPUT_OVERLAP" or geometry_gate["ignored_enabled_geometry_count"]:
        raise ValueError("Require a complete clear repaired initial scene")
    old_plan = physical.read(job["motor_plan_file"]["path"])
    changes = ADJUSTMENTS[job["number"]]
    plan = adjusted_closure(old_plan, model.limits, changes)
    geometry = [contact_adjustment_geometry(model, frames, job["sensors"], name, increment) for name, increment in changes.items()]
    validated = physical.validate_plan(plan, candidate)
    output = Path(output).absolute(); output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, output / "contact_calibration_author_snapshot.py")
    base.save(output / "complete_initial_collision_audit.json", geometry_gate)
    base.save(output / "positive_motor_plan.json", plan)
    kwargs = {"selected": job["sensors"]["selected_contact_link"], "opposing": job["sensors"]["opposing_contact_link"], "part": job["sensors"]["grasp_object_part"]}
    positive = physical.prepare(job["candidate_directory"], output / "positive_job", mode="positive", motor_plan=output / "positive_motor_plan.json", **kwargs)
    if positive["sensors"] != job["sensors"] or positive["reset_state"] != job["reset_state"]:
        raise ValueError("Calibrated job changed the frozen physical condition")
    wrong = None
    if job["number"] == 448:
        wrong = unused_hand_wrong_plan(candidate); physical.validate_plan(wrong, candidate)
        base.save(output / "wrong_action_motor_plan.json", wrong)
        wrong_job = physical.prepare(job["candidate_directory"], output / "wrong_action_job", mode="wrong_action", motor_plan=output / "wrong_action_motor_plan.json", **kwargs)
        if wrong_job["sensors"] != job["sensors"] or wrong_job["reset_state"] != job["reset_state"]: raise ValueError("Wrong control changed the physical condition")
    retained_controls = {}
    for mode in ("no_action", "wrong_action"):
        prior = episode.parent / (mode + "_episode") / "verification.json"
        if not prior.exists(): continue
        previous = physical.read(prior)
        if base.artifact(previous["job"]["path"]) != previous["job"]: raise ValueError("Prior comparison job changed")
        previous_job, _ = physical.load_job(Path(previous["job"]["path"]).parent)
        if any(previous_job[key] != job[key] for key in ("candidate_spec", "sensors", "reset_state")):
            raise ValueError("Prior control belongs to a different physical condition")
        retained_controls[mode] = {"verification": base.artifact(prior), "original_task": previous["strict_task_outcome"],
            "quality": previous["physical_quality"]["status"], "scope": "Retained prior outcome; no outcome is inferred for the new action"}
    result = {"schema_version": VERSION, "number": job["number"], "status": "CPU_PRIVATE_FIXTURES_PREPARED_NOT_EXECUTED",
        "source_episode": str(episode), "source_verification": base.artifact(episode / "verification.json"),
        "source_guard": base.artifact(guard), "source_trace": base.artifact(episode / "trace.jsonl.gz"),
        "source_job": report["job"], "source_plan": job["motor_plan_file"], "candidate": job["candidate_spec"],
        "retained_failed_outcomes": {"task": report["strict_task_outcome"], "quality": report["physical_quality"]["status"], "metrics": report["physical_quality"]["metrics"]},
        "retained_previous_controls": retained_controls,
        "adjustments": changes, "measured_geometry": geometry, "validated_positive_action_time_s": validated["declared_action_time_s"],
        "positive_plan": base.artifact(output / "positive_motor_plan.json"), "positive_job": base.artifact(output / "positive_job/job.json"),
        "wrong_action": None if wrong is None else {"plan": base.artifact(output / "wrong_action_motor_plan.json"),
            "job": base.artifact(output / "wrong_action_job/job.json"), "intent": "Actuate unused left index only; keep right arm and hand at the valid frozen reset targets"},
        "unchanged": ["candidate geometry/source", "reset", "sensor pairs", "arm waypoints", "all closure targets except listed joints", "thresholds", "worker/control code", "positive timing"],
        "evaluator_only_not_policy_input": True, "task_outcome": "NOT_EVALUATED", "physical_quality": "NOT_EVALUATED",
        "source_persona_outcome": "NOT_EVALUATED", "new_simulations": 0, "new_model_calls": 0,
        "next_step": "Fresh guarded physical tests; retain all old failures and validate both original task and unchanged fixed-pair quality"}
    base.save(output / "contact_calibration.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("episode", "guard", "out"): parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(); result = prepare(args.episode, args.guard, args.out)
    print(json.dumps({"number": result["number"], "status": result["status"], "adjustments": result["adjustments"]}))


if __name__ == "__main__": main()
