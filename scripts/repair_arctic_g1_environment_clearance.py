"""Author fresh pelvis/torso variants against a complete native collision gate.

The original source object/table, native limits and world palm targets stay
fixed. Only initial whole-robot placement, bounded waist pitch and right-arm
coordinates are authored. Every accepted variant needs three fresh controls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from arctic_g1_kinematics import load_candidate
from audit_arctic_g1_initial_collisions import audit
import author_arctic_g1_placement as placement
import author_arctic_g1_reset_pose as reset
import prepare_arctic_g1_candidate as base


def replace_arm_targets(plan, arm_joints, fits):
    result = json.loads(json.dumps(plan))
    indices = [i for i, row in enumerate(result["steps"]) if set(row["joint_targets_rad"]) == set(arm_joints)]
    if result.get("schema_version") != "arctic.g1_joint_motor_plan/1" or len(indices) != len(fits):
        raise ValueError("Expected the exact native-arm waypoint count in the evaluator-only plan")
    for index, fit in zip(indices, fits):
        result["steps"][index]["joint_targets_rad"] = fit["joint_targets_rad"]
    return result


def read_waypoints(path):
    data = json.loads(Path(path).read_text())
    rows = data.get("waypoints", data.get("chosen_placement", {}).get("waypoints"))
    if not isinstance(rows, list) or len(rows) != 3:
        raise ValueError("Require the three frozen world palm targets")
    return [row["world_target"] for row in rows]


def prepare(parent, waypoint_file, positive_file, wrong_file, output, *, left_shoulder_pitch_rad=None):
    output = Path(output).absolute()
    if output.exists(): raise FileExistsError("Preserve all previous attempts; use a fresh repair directory")
    model, spec = load_candidate(parent)
    q0 = dict(spec["initial_joint_positions_rad"])
    if "waist_pitch_joint" not in model.limits:
        raise ValueError("Require the actual native G1 waist pitch joint")
    extra_posture = {} if left_shoulder_pitch_rad is None else {"left_shoulder_pitch_joint": left_shoulder_pitch_rad}
    model.validate_q({**q0, **extra_posture})
    goals = read_waypoints(waypoint_file)
    plans = {"positive": json.loads(Path(positive_file).read_text()), "wrong_action": json.loads(Path(wrong_file).read_text())}
    parent_files = {name: base.artifact(Path(parent)/name) for name in ("g1_candidate.json", "initial.usda")}
    output.mkdir(parents=True)
    shutil.copyfile(__file__, output / "repair_author_snapshot.py")
    forward = model.world_from_base[:3,0].copy(); forward[2] = 0.; forward /= np.linalg.norm(forward)
    trials, chosen = [], None
    for back in (.10, .12, .14, .08):
        placed = output / f"back_{round(back*1000):03d}mm"
        wrist = model.forward(q0, spec["hand_mounts"]["right"]["wrist_body"])[:3,3]
        placement.author(parent, placed, neutral_wrist_position_m=(wrist-back*forward).tolist(), yaw_delta_degrees=0.)
        native, placed_spec = load_candidate(placed)
        for pitch in (.4, .5, .3, .2, 0.):
            if not model.limits["waist_pitch_joint"][0] <= pitch <= model.limits["waist_pitch_joint"][1]: continue
            current = {**placed_spec["initial_joint_positions_rad"], **extra_posture}; current["waist_pitch_joint"] = pitch
            fits=[]
            for goal in goals:
                fit=native.solve(current, goal["position_m"], goal["orientation_wxyz"], max_nfev=600, restarts=6)
                fits.append(fit)
                if fit["success"]:current.update(fit["joint_targets_rad"])
            row={"pelvis_backward_translation_m":back,"world_backward_direction":(-forward).tolist(),
                 "waist_pitch_rad":pitch,"other_authored_body_posture_rad":extra_posture,"ik":fits}
            trials.append(row)
            if not all(fit["success"] for fit in fits):continue
            candidate=output/f"candidate_back{round(back*1000):03d}_pitch{round(pitch*1000):03d}"
            target={**extra_posture,"waist_pitch_joint":pitch,**fits[0]["joint_targets_rad"]}
            final=reset.author(placed,candidate,joint_targets_rad=target)
            gate=audit(candidate);base.save(candidate.parent/(candidate.name+"_complete_collision_audit.json"),gate)
            row["complete_collision_audit"]=gate
            if gate["status"]!="NO_POSITIVE_VOLUME_ROBOT_SCENE_INPUT_OVERLAP" or gate["ignored_enabled_geometry_count"]:
                continue
            chosen=candidate,final,fits,row
            break
        if chosen:break
    result={"schema_version":"arctic.g1_environment_clearance_repair/1","number":spec["number"],
        "status":"NO_COMPLETE_COLLISION_CLEAR_IK_VARIANT_FOUND","parent":parent_files,
        "author":base.artifact(output/"repair_author_snapshot.py"),"frozen_world_target_file":base.artifact(waypoint_file),
        "frozen_world_targets":goals,"search_trials":trials,"source_arrays_changed":False,
        "source_object_or_table_changed":False,"native_limits_changed":False,"checker_thresholds_changed":False,
        "legacy_purpose_filtered_geometry_screen_is_incomplete":True,"new_simulations":0,"new_model_calls":0,
        "task_outcome":"NOT_EVALUATED","source_persona_outcome":"NOT_EVALUATED",
        "all_three_physical_controls_must_be_repeated":True,"evaluator_only_plans_are_policy_inputs":False}
    if chosen:
        candidate,final,fits,row=chosen
        for mode,plan in plans.items():base.save(output/(mode+"_motor_plan.json"),replace_arm_targets(plan,model.arm_joints,fits))
        result.update(status="CPU_REPAIRED_COMPLETE_INITIAL_INPUT_GATE_PASSED_REQUIRES_FRESH_CONTROLS",
            candidate=str(candidate),candidate_spec=base.artifact(candidate/"g1_candidate.json"),chosen_trial=row,
            plans={mode:base.artifact(output/(mode+"_motor_plan.json"))for mode in plans})
    for name,item in parent_files.items():
        if base.artifact(Path(parent)/name)!=item:raise ValueError("Frozen parent changed during CPU repair")
    base.save(output/"environment_clearance_repair.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("parent","waypoints","positive-plan","wrong-plan","out"):
        parser.add_argument("--"+field,type=Path,required=True)
    parser.add_argument("--left-shoulder-pitch-rad",type=float)
    a=parser.parse_args();r=prepare(a.parent,a.waypoints,a.positive_plan,a.wrong_plan,a.out,left_shoulder_pitch_rad=a.left_shoulder_pitch_rad)
    print(json.dumps({"number":r["number"],"status":r["status"],"candidate":r.get("candidate")}))


if __name__=="__main__":main()
