"""Prepare a new bounded nominal435 contact probe from measured evidence.

The existing collision-audited robot reset and passive object are unchanged.
Only native robot motor targets change. This is private engineering evidence,
not a complete open/hold/reclose positive control or an Astra policy rollout.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil

import numpy as np

import arctic_g1_box_use_run as worker
import arctic_g1_kinematics as ik
import prepare_arctic_g1_box_positive as author
import prepare_arctic_g1_sources as sources
from arctic_trace_io import iter_trace


def small_angles(target=.03, maximum_step=.005):
    if not 0 < target <= .03 or not 0 < maximum_step <= .005 or not math.isfinite(target + maximum_step):
        raise ValueError("Bound this contact diagnostic to0.03rad with nominal increments<=0.005rad")
    count = math.ceil(target / maximum_step)
    return np.linspace(0., target, count + 1).tolist()


def verify_old_geometry_baseline(receipt):
    row = receipt["measured_baseline"]
    for key in ("raw_trace", "episode_report", "guard"):
        if worker.base.artifact(row[key]["path"]) != row[key]: raise ValueError("Original geometry baseline evidence changed")
    actual = next((frame for frame in iter_trace(row["raw_trace"]["path"]) if frame["callback_index"] == row["callback_index"]), None)
    if actual is None or actual["object_bodies"] != row["object_bodies"]:
        raise ValueError("Recorded geometry frame differs from its actual measured raw callback")
    return row


def build(prepared, reference_job, measured_episode, measured_guard, geometry_file, output,
          *, preload_m=.020, hold_s=2., target_angle_rad=.03, maximum_angle_step_rad=.005):
    if not .01 < preload_m <= .02 or not math.isfinite(preload_m) or hold_s != 2.:
        raise ValueError("This prospective probe uses>10..20mm native motor preload and a2s static hold")
    angles = small_angles(target_angle_rad, maximum_angle_step_rad)
    prepared = Path(prepared).resolve(strict=True); output = Path(output).absolute()
    if output.exists(): raise FileExistsError("Use a fresh prospective contact-plan directory")
    candidate = sources.preflight(prepared)
    original_job, original_candidate, _ = worker.load_job(reference_job, verify_live_sources=False)
    if original_job["number"] != 435 or original_candidate != candidate or original_job["mode"] != "sensor_calibration":
        raise ValueError("Require the exact previous native435 contact diagnostic on this same candidate")
    previous_authoring = worker.read(prepared.parent / "authoring.json")
    old = verify_old_geometry_baseline(previous_authoring)
    geometry = worker.read(geometry_file)
    if previous_authoring["geometry_evidence"] != worker.base.artifact(geometry_file) or geometry["measured_trace_sha256"] != old["raw_trace"]["sha256"]:
        raise ValueError("Native pad/edge feature geometry belongs to another original baseline")
    measured = author.baseline(measured_episode, measured_guard)
    with sources.source_preflight_dispatch(): model, _ = ik.load_candidate(prepared)
    q = dict(candidate["initial_joint_positions_rad"])
    q.update(original_job["motor_plan"]["steps"][0]["joint_targets_rad"])
    old_palm = model.forward(q)
    moving = candidate["object_bodies"][1]
    def pose(row): return ik.pose_matrix(row["position_m"], row["quaternion_wxyz"])
    delta = pose(measured["object_bodies"][moving]) @ np.linalg.inv(pose(old["object_bodies"][moving]))
    desired = delta @ old_palm
    normal = delta[:3, :3] @ np.asarray(geometry["lid_outward_normal_world"])
    old_preload = previous_authoring["prospective_target_press_m"]
    desired[:3, 3] -= (preload_m - old_preload) * normal
    arc = author.hinge_arc(desired, measured["hinge_origin_world_m"], measured["hinge_axis_world"], angles)
    targets = []
    for angle, palm in zip(angles, arc):
        fit = author.solve_pose(model, q, palm)
        if not fit["success"]: raise ValueError("Native bounded IK cannot reach prospective contact target: " + str(angle))
        q.update(fit["joint_targets_rad"])
        targets.append({"nominal_hinge_angle_rad": angle, "desired_palm_pose": ik.matrix_pose(palm), "fit": fit})
    steps = [{"joint_targets_rad": targets[0]["fit"]["joint_targets_rad"], "duration_s": 4.},
        {"joint_targets_rad": targets[0]["fit"]["joint_targets_rad"], "duration_s": hold_s}]
    for target in targets[1:]:
        command = target["fit"]["joint_targets_rad"]
        steps.extend([{"joint_targets_rad": command, "duration_s": 1.},
                      {"joint_targets_rad": command, "duration_s": .5}])
    plan = {"schema_version": "arctic.g1_joint_motor_plan/1", "steps": steps}
    validated = worker.validate_plan(plan, candidate)
    output.mkdir(parents=True)
    worker.base.save(output / "motor_plan.json", plan)
    shutil.copyfile(__file__, output / "producer_snapshot.py")
    receipt = {"schema_version": "arctic.box_nominal_small_step_probe/1", "number": 435,
        "scope": "Prospective zero-model contact diagnostic; full box-use positive and persona remain unvalidated",
        "candidate": worker.base.artifact(prepared / "g1_candidate.json"),
        "candidate_and_source_arrays_modified": False, "reference_contact_job": worker.base.artifact(Path(reference_job) / "job.json"),
        "original_geometry_evidence": worker.base.artifact(geometry_file),
        "matched_measured_baseline": measured, "old_reference_preload_m": old_preload,
        "prospective_preload_m": preload_m, "static_contact_hold_s": hold_s,
        "nominal_angles_rad": angles, "maximum_nominal_increment_rad": maximum_angle_step_rad,
        "controller": "Smooth native joint motor targets with measured callback/observation holds; nominal path, not feedback adaptation",
        "targets": targets, "validated_motor_action_time_s": validated["declared_action_time_s"],
        "motor_plan": worker.base.artifact(output / "motor_plan.json"), "producer": worker.base.artifact(__file__),
        "producer_snapshot": worker.base.artifact(output / "producer_snapshot.py"),
        "new_simulations": 0, "new_model_calls": 0, "task_success": "NOT_VALIDATED"}
    worker.base.save(output / "provenance.json", receipt)
    return receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "reference-job", "measured-episode", "measured-guard", "geometry", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args(argv); value = build(a.prepared, a.reference_job, a.measured_episode, a.measured_guard, a.geometry, a.out)
    print(json.dumps({"number": 435, "status": "CPU_CONTACT_PROBE_PLAN_READY", "action_time_s": value["validated_motor_action_time_s"], "nominal_angles_rad": value["nominal_angles_rad"], "task_success": "NOT_VALIDATED"}))


if __name__ == "__main__": main()
