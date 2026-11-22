"""Transfer declared engineering geometry in object coordinates to ketchup grabs.

This CPU-only authoring step uses the published evaluator-only clip 412 joint
fixtures. It creates source-specific bounded IK controls and a safe reset. The
fixtures never become a model observation or an evaluated policy prediction.
Physical controls, actual inference and source-persona acceptance remain pending.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

from arctic_g1_kinematics import load_candidate, matrix_pose
from arctic_motor_skills import reviewed_close_positions
import author_arctic_g1_placement as placement
import author_arctic_g1_reset_pose as reset
import prepare_arctic_g1_candidate as base


ELIGIBLE = (416, 421, 448, 465)


def object_pose(source):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec(source["object_axis_angle"]).as_matrix()
    result[:3, 3] = source["object_position"]
    return result


def transferred_poses(reference_object, new_object, reference_palm_poses):
    """Keep each declared calibration pose relative to the physical object."""
    reference_object, new_object = np.asarray(reference_object), np.asarray(new_object)
    return [new_object @ np.linalg.inv(reference_object) @ np.asarray(pose) for pose in reference_palm_poses]


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def shoulder_adjustment(height, horizontal):
    """A declared robot-workspace change; never a source/object transform."""
    horizontal = np.asarray(horizontal, dtype=float)
    if (horizontal.shape != (2,) or not np.isfinite(horizontal).all()
            or np.linalg.norm(horizontal) > .05):
        raise ValueError("Declare a finite authored horizontal shoulder adjustment within 5 cm")
    if not np.isfinite(height) or abs(height) > .05:
        raise ValueError("Declare a bounded authored shoulder-height adjustment within 5 cm")
    return np.array([horizontal[0], horizontal[1], height])


def prepare(root, output, *, number, reference_candidate, shoulder_height_adjustment_m=0.,
            shoulder_horizontal_adjustment_m=(0., 0.)):
    if number not in ELIGIBLE:
        raise ValueError("This prospective engineering transfer is scoped to 416, 421, 448 and 465")
    adjustment = shoulder_adjustment(shoulder_height_adjustment_m, shoulder_horizontal_adjustment_m)
    root, output = Path(root).resolve(strict=True), Path(output).absolute()
    if output.exists():
        raise FileExistsError("Use a fresh authoring attempt")
    reference_model, reference = load_candidate(reference_candidate)
    if reference["number"] != 412:
        raise ValueError("The declared engineering calibration is clip 412")
    package = root / "motion_player/task_models/candidates/clip_412"
    recipe = json.loads((package / "recipe.json").read_text())
    fixture = package / recipe["engineering_control_fixtures"]["positive"]["path"]
    if base.digest(fixture) != recipe["engineering_control_fixtures"]["positive"]["sha256"]:
        raise ValueError("Reference engineering fixture hash changed")
    reference_steps = json.loads(fixture.read_text())["steps"]
    arm_steps = [s for s in reference_steps if set(s["joint_targets_rad"]) == set(reference_model.arm_joints)]
    if len(arm_steps) != 3:
        raise ValueError("Expected exactly three native-arm calibration steps")
    q_ref = reference["initial_joint_positions_rad"]
    reference_poses = [reference_model.forward({**q_ref, **s["joint_targets_rad"]}) for s in arm_steps]
    output.mkdir(parents=True)
    shutil.copyfile(__file__, output / "engineering_author_snapshot.py")
    base_dir = output / "base"
    base.prepare(root, base_dir, number=number)
    model, source_spec = load_candidate(base_dir)
    q = source_spec["initial_joint_positions_rad"]
    source = source_spec["source"]
    if source["native_binding"]["object_family"] != "ketchup" or source_spec["original_checker_thresholds_changed"]:
        raise ValueError("Require the unchanged ketchup-grasp binding")
    ref_obj, new_obj = object_pose(reference["source"]), object_pose(source)
    goals = transferred_poses(ref_obj, new_obj, reference_poses)
    # Keep the torso upright while following the source object's horizontal
    # orientation. Full object rotation still transforms the hand target poses.
    relative = new_obj[:3, :3] @ ref_obj[:3, :3].T
    yaw_difference = float(np.arctan2(relative[1, 0], relative[0, 0]))
    yaw_rotation = Rotation.from_euler("z", yaw_difference).as_matrix()
    reference_shoulder = np.asarray(reference_model.reach_bound(q_ref, ref_obj[:3, 3])["axis_origin_m"])
    shoulder_offset = yaw_rotation @ (reference_shoulder - ref_obj[:3, 3])
    shoulder_offset += adjustment
    desired_shoulder = new_obj[:3, 3] + shoulder_offset
    shoulder = np.asarray(model.reach_bound(q, new_obj[:3, 3])["axis_origin_m"])
    wrist = model.forward(q, source_spec["hand_mounts"]["right"]["wrist_body"])[:3, 3]
    yaw = (180. + np.degrees(yaw_difference) + 180.) % 360. - 180.
    rotate = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    desired_wrist = desired_shoulder + rotate @ (wrist - shoulder)
    placed = output / "placed"
    placement.author(base_dir, placed, neutral_wrist_position_m=desired_wrist.tolist(), yaw_delta_degrees=float(yaw))
    model, placed_spec = load_candidate(placed)
    current = dict(placed_spec["initial_joint_positions_rad"])
    # Reference joint coordinates are only an optimizer seed. Every new target
    # is checked against this clip's actual native frames and unchanged limits.
    current.update(arm_steps[0]["joint_targets_rad"])
    solutions = []
    for index, target in enumerate(goals):
        pose = matrix_pose(target)
        fit = model.solve(current, pose["position_m"], pose["orientation_wxyz"],
                          max_nfev=500, restarts=6)
        solutions.append({"waypoint": index, "object_relative_target": matrix_pose(np.linalg.inv(new_obj) @ target),
                          "world_target": pose, "ik": fit})
        if fit["success"]:
            current.update(fit["joint_targets_rad"])
    summary = {"schema_version": "arctic.g1_ketchup_engineering_transfer/1", "number": number,
        "scope": "CPU_OBJECT_RELATIVE_ENGINEERING_CONTROL_AUTHORING", "source_sha256": source["source_sha256"],
        "reference_candidate": base.artifact(Path(reference_candidate) / "g1_candidate.json"),
        "reference_control_fixture": base.artifact(fixture),
        "author": base.artifact(output / "engineering_author_snapshot.py"),
        "source_arrays_changed": False, "native_limits_changed": False, "checker_thresholds_changed": False,
        "source_persona_outcome": "NOT_EVALUATED", "task_outcome": "NOT_EVALUATED",
        "new_simulations": 0, "new_model_calls": 0,
        "authored_yaw_delta_degrees": float(yaw), "object_relative_shoulder_horizontal_transfer": True,
        "authored_shoulder_height_adjustment_m": float(shoulder_height_adjustment_m),
        "authored_shoulder_horizontal_adjustment_world_m": adjustment[:2].tolist(),
        "world_shoulder_offset_from_object_m": shoulder_offset.tolist(), "waypoints": solutions,
        "status": "IK_UNREACHED_REQUIRES_ENGINEERING_REVIEW"}
    if all(row["ik"]["success"] for row in solutions):
        final = output / "candidate"
        final_spec = reset.author(placed, final, joint_targets_rad=solutions[0]["ik"]["joint_targets_rad"])
        hand_names = set(final_spec["source"]["hand_joints"])
        limits = {n: final_spec["joints"][n]["limits_rad"] for n in hand_names}
        close, corrections = reviewed_close_positions(final_spec["source"]["hand_joints"], limits, .9)
        neutral = {name: 0. for name in close}
        arm = [{"joint_targets_rad": row["ik"]["joint_targets_rad"], "duration_s": step["duration_s"]}
               for row, step in zip(solutions, arm_steps)]
        for mode, end in [("positive", close), ("wrong_action", neutral)]:
            plan = {"schema_version": "arctic.g1_joint_motor_plan/1", "steps": [
                {"joint_targets_rad": neutral, "duration_s": 2.}, *arm,
                {"joint_targets_rad": end, "duration_s": 3.}]}
            save(output / f"{mode}_motor_plan.json", plan)
        summary.update(status="CPU_AUTHORED_REQUIRES_THREE_PHYSICAL_CONTROLS", candidate=str(final),
                       candidate_spec=base.artifact(final / "g1_candidate.json"),
                       evaluator_only_plans={mode: base.artifact(output / f"{mode}_motor_plan.json")
                                             for mode in ("positive", "wrong_action")},
                       source_specific_close_zero_corrections=corrections,
                       reset_geometry=final_spec["initial_geometry_screen"],
                       engineering_plans_are_policy_inputs=False)
    save(output / "engineering_transfer.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--reference-candidate", type=Path, required=True)
    parser.add_argument("--number", type=int, choices=ELIGIBLE, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shoulder-height-adjustment-m", type=float, default=0.)
    parser.add_argument("--shoulder-horizontal-adjustment-m", type=float, nargs=2, default=(0., 0.),
                        help="Explicit world-XY robot placement adjustment, Euclidean magnitude at most 5 cm")
    args = parser.parse_args()
    result = prepare(args.root, args.out, number=args.number, reference_candidate=args.reference_candidate,
                     shoulder_height_adjustment_m=args.shoulder_height_adjustment_m,
                     shoulder_horizontal_adjustment_m=args.shoulder_horizontal_adjustment_m)
    print(json.dumps({"number": result["number"], "status": result["status"],
                      "ik_success": [s["ik"]["success"] for s in result["waypoints"]]}))


if __name__ == "__main__":
    main()
