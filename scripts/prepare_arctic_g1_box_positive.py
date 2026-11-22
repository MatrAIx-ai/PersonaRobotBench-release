"""CPU authoring of a measured-baseline box-lid grasp/hinge-arc motor control.

Only robot placement, native robot reset coordinates and robot motor targets
are authored. Object/table/source arrays, native joint frames/limits and the
prospective use contract remain unchanged. Physical contact is unvalidated.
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

import arctic_g1_kinematics as ik
import arctic_g1_box_use_run as worker
import arctic_box_contact_calibration as calibration
import prepare_arctic_g1_sources as sources
import author_arctic_g1_placement as placement
from arctic_trace_io import iter_trace

VERSION = "arctic.g1_box_positive_author/1"


def require(value, message):
    if not value: raise ValueError(message)


def complete_geometry_screen(stage, candidate):
    """Native collision-purpose geometry includes guide meshes and instances."""
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"], False, True)
    def enabled(p):
        return p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
    others = []
    for root in ("/World/Object", "/World/Table"):
        for p in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
            if enabled(p):
                box = cache.ComputeWorldBound(p).ComputeAlignedBox()
                require(not box.IsEmpty(), "Native obstacle collider has no finite collision-purpose bounds")
                low, high = np.asarray(box.GetMin()), np.asarray(box.GetMax())
                require(np.isfinite(low).all() and np.isfinite(high).all(), "Native obstacle bounds are nonfinite")
                others.append((str(p.GetPath()), low, high))
    count = 0; overlaps = []; separated = []; vertices = {}; world = UsdGeom.XformCache()
    def native_mesh_hull(prim):
        require(prim.IsA(UsdGeom.Mesh) and prim.GetAttribute("physics:approximation").Get() == "convexHull",
                "Narrow phase is only exact for declared native convex-hull meshes")
        name = str(prim.GetPath())
        if name not in vertices:
            from pxr import Gf
            from scipy.spatial import ConvexHull
            transform = world.GetLocalToWorldTransform(prim)
            points = np.asarray([transform.Transform(Gf.Vec3d(*v)) for v in UsdGeom.Mesh(prim).GetPointsAttr().Get()])
            require(np.isfinite(points).all(), "Native collider vertices must be finite")
            vertices[name] = ConvexHull(points).equations
        return vertices[name]
    for p in Usd.PrimRange(stage.GetPrimAtPath(candidate["robot_path"]), Usd.TraverseInstanceProxies()):
        if not enabled(p): continue
        box = cache.ComputeWorldBound(p).ComputeAlignedBox()
        require(not box.IsEmpty(), "Native robot collider has no finite collision-purpose bounds")
        count += 1; low, high = np.asarray(box.GetMin()), np.asarray(box.GetMax())
        require(np.isfinite(low).all() and np.isfinite(high).all(), "Native robot bounds are nonfinite")
        for name, other_low, other_high in others:
            extent = np.minimum(high, other_high) - np.maximum(low, other_low)
            if np.all(extent > 1e-9):
                row = {"robot_collider": str(p.GetPath()), "other_collider": name, "extent_m": extent.tolist()}
                other = stage.GetPrimAtPath(name)
                if (p.IsA(UsdGeom.Mesh) and other.IsA(UsdGeom.Mesh) and
                    p.GetAttribute("physics:approximation").Get() == "convexHull" and
                    other.GetAttribute("physics:approximation").Get() == "convexHull"):
                    from scipy.optimize import linprog
                    equations = np.vstack([native_mesh_hull(p), native_mesh_hull(other)])
                    fit = linprog([0., 0., 0., -1.], A_ub=np.c_[equations[:, :3], np.ones(len(equations))],
                        b_ub=-equations[:, 3], bounds=[(None, None)] * 4, method="highs")
                    require(fit.success, "Native convex-hull intersection LP failed")
                    row["native_hull_intersection_inscribed_radius_m"] = float(fit.x[3])
                    if fit.x[3] <= 1e-7: separated.append(row); continue
                overlaps.append(row)
    return {"robot_colliders_checked_including_instance_proxies": count, "object_and_table_colliders": len(others),
        "included_purposes": ["default", "render", "proxy", "guide"], "potential_overlaps": overlaps,
        "aabb_pairs_separated_by_native_hulls": separated,
        "scope": "Complete native input AABBs plus exact declared-convexHull mesh intersection LP; unresolved analytic primitive overlaps remain blocked. Cooked geometry and physical contact remain unvalidated"}


def baseline(episode, guard, *, callback_index=240):
    episode = Path(episode).resolve(strict=True); report = worker.read(episode / "verification.json")
    g = calibration.healthy_guard(guard)
    require(report.get("status") == "PHYSICAL_CONTROL_COMPLETED" and report.get("number") == 435
        and report.get("model_calls") == 0 and report["object_initialization"]["status"] == "PASS_DECLARED_RESET",
        "Measured435 baseline must come from a healthy zero-model physical episode")
    require(str(episode) in g["command"], "Guard belongs to another measured baseline")
    path = episode / report["trace_file"]; require(worker.base.digest(path) == report["trace_sha256"], "Measured baseline raw trace changed")
    found = None
    for row in iter_trace(path):
        if row["callback_index"] == callback_index: found = row; break
    require(found is not None and found["valid"] and abs(found["q_rad"]) < .01,
        "Require an actual settled closed-lid baseline callback")
    return {"episode_report": worker.base.artifact(episode / "verification.json"),
        "guard": worker.base.artifact(guard), "raw_trace": worker.base.artifact(path),
        "callback_index": callback_index, "t": found["t"], "q_rad": found["q_rad"],
        "hinge_origin_world_m": found["hinge_origin_world_m"], "hinge_axis_world": found["hinge_axis_world"],
        "object_bodies": found["object_bodies"], "scope": "Measured source-specific passive physical baseline; no human future poses used"}


def hinge_arc(closed_palm, origin, axis, angles):
    pose = ik.rigid_matrix(closed_palm); origin = ik.finite_vector(origin, 3, "Measured hinge origin")
    axis = ik.finite_vector(axis, 3, "Measured hinge axis")
    require(abs(float(np.linalg.norm(axis)) - 1.) < 1e-6, "Measured hinge axis must be unit length")
    result = []
    for angle in angles:
        require(type(angle) in (int, float) and math.isfinite(angle) and 0 <= angle <= math.pi, "Use native bounded hinge arc angles")
        r = Rotation.from_rotvec(axis * angle).as_matrix(); transform = np.eye(4)
        transform[:3, :3] = r @ pose[:3, :3]
        transform[:3, 3] = origin + r @ (pose[:3, 3] - origin)
        result.append(transform)
    return result


def declared_grip(value, candidate, measured):
    require(value.get("schema_version") == "arctic.box_lid_grip_geometry/1" and value.get("number") == 435,
        "Require a reviewed source-specific native lid/pad geometry definition")
    require(value.get("source_sha256") == candidate["source"]["source_sha256"], "Grip geometry source differs")
    require(value.get("measured_raw_trace_sha256") == measured["raw_trace"]["sha256"] and
        value.get("measured_callback_index") == measured["callback_index"], "Grip geometry uses another physical baseline")
    q = dict(candidate["initial_joint_positions_rad"])
    target = value.get("pinch_joint_targets_rad")
    require(isinstance(target, dict) and target, "Declare a native hand pinch preset backed by collision geometry")
    for name, angle in target.items():
        require(name.startswith("right_") and candidate["joints"].get(name, {}).get("group") == "hand",
            "Lid grip may only declare actual native right-hand joints")
        low, high = candidate["joints"][name]["limits_rad"]
        require(type(angle) in (int, float) and math.isfinite(angle) and low <= angle <= high, "Grip exceeds unchanged native hand bounds")
        q[name] = angle
    require(value.get("collision_feature_evidence") and value.get("physical_contact_validated") is False,
        "Retain actual collider feature evidence and explicit physical validation gap")
    pose = ik.pose_matrix(value["closed_palm_pose_world"]["position_m"], value["closed_palm_pose_world"]["orientation_wxyz"])
    return pose, q


def solve_pose(model, q, matrix):
    pose = ik.matrix_pose(matrix)
    return model.solve(q, pose["position_m"], pose["orientation_wxyz"], max_nfev=250, restarts=2)


def search(model, candidate, closed_pose, pinch_q, measured, table_bounds, *, maximum_placements=36,
           opening_angle_rad=1.62, reset_hand_q=None, approach_offset_world_m=(0., 0., .25)):
    """Search declared side-of-table placements; retain each IK failure exactly."""
    require(type(maximum_placements) is int and 1 <= maximum_placements <= 80, "Bound CPU placement search")
    initial = candidate["initial_joint_positions_rad"]
    old_wrist = model.forward(initial, candidate["hand_mounts"]["right"]["wrist_body"])
    old_shoulder = np.asarray(model.reach_bound(initial, closed_pose[:3, 3])["axis_origin_m"])
    angles = np.linspace(0., opening_angle_rad, 8).tolist()
    arc = hinge_arc(closed_pose, measured["hinge_origin_world_m"], measured["hinge_axis_world"], angles)
    approach = closed_pose.copy(); approach[:3, 3] += ik.finite_vector(approach_offset_world_m, 3, "Robot approach offset")
    center = np.mean([m[:3, 3] for m in arc], axis=0)
    trials = []
    for side, yaw in ((1., 180.), (-1., 0.)):
        for extra in (.10, .14, .06):
            for dz in (.22, .28, .16):
                for dy in (0., .06, -.06):
                    if len(trials) >= maximum_placements: return None, trials
                    shoulder = np.array([table_bounds[1 if side > 0 else 0][0] + side * extra,
                        center[1] + dy, center[2] + dz])
                    r = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
                    change = np.eye(4); change[:3, :3] = r; change[:3, 3] = shoulder - r @ old_shoulder
                    current = copy.copy(model); current.world_from_base = change @ model.world_from_base
                    row = {"yaw_degrees": yaw, "right_shoulder_axis_world_m": shoulder.tolist(), "targets": []}
                    trials.append(row)
                    # First/last and reset approach reject unsuitable placements
                    # cheaply before solving the full continuous hinge arc.
                    q = dict(pinch_q); success = True
                    for label, pose in (("closed", arc[0]), ("open", arc[-1]), ("approach", approach)):
                        fit = solve_pose(current, q, pose); row["targets"].append({"label": label, "fit": fit})
                        if not fit["success"]: success = False; break
                        q.update(fit["joint_targets_rad"])
                    if not success: continue
                    reset_q = dict(initial)
                    for name in pinch_q:
                        if name not in model.arm_joints and candidate["joints"][name]["group"] == "body": reset_q[name] = pinch_q[name]
                    if reset_hand_q is not None: reset_q.update(reset_hand_q)
                    reset_q.update(row["targets"][-1]["fit"]["joint_targets_rad"])
                    q = dict(pinch_q); solved = []
                    for angle, pose in zip(angles, arc):
                        fit = solve_pose(current, q, pose)
                        solved.append({"angle_rad": angle, "desired_palm_pose": ik.matrix_pose(pose), "fit": fit})
                        if not fit["success"]: success = False; break
                        q.update(fit["joint_targets_rad"])
                    row["arc_targets"] = solved
                    if success:
                        return {"yaw_degrees": yaw, "neutral_wrist_position_m": (change @ old_wrist)[:3, 3].tolist(),
                            "reset_q": reset_q, "closed_hand_q": pinch_q, "arc_targets": solved,
                            "world_robot_transform": change.tolist(), "approach_pose": ik.matrix_pose(approach)}, trials
    return None, trials


def bake_robot_reset(parent, output, reset_q):
    """Source-schema variant of native FK reset authoring; object untouched."""
    from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf
    parent = Path(parent).resolve(strict=True); output = Path(output).absolute()
    with sources.source_preflight_dispatch(): model, spec = ik.load_candidate(parent)
    q = model.validate_q(reset_q); poses = model.poses(q)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(parent / "initial.usda", output / "initial.usda")
    snapshot = output / "generator_snapshot.py"; shutil.copyfile(spec["generator_snapshot"]["path"], snapshot)
    spec = copy.deepcopy(spec); spec["generator_snapshot"] = worker.base.artifact(snapshot)
    stage = Usd.Stage.Open(str(output / "initial.usda")); cache = UsdGeom.XformCache()
    for name in sorted(poses, key=lambda n: (n.count("/"), n)):
        p = stage.GetPrimAtPath(name); x = UsdGeom.Xformable(p)
        local = poses[name] if x.GetResetXformStack() else np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(p.GetParent()), dtype=float).T) @ poses[name]
        x.MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist())); cache.Clear()
    for name, row in spec["joints"].items():
        p = stage.GetPrimAtPath(row["path"]); drive = UsdPhysics.DriveAPI.Get(p, "angular")
        require(bool(drive), "Keep actual native force-drive motor interface")
        drive.GetTargetPositionAttr().Set(math.degrees(q[name])); drive.GetTargetVelocityAttr().Set(0.)
        p.AddAppliedSchema("PhysicsJointStateAPI:angular")
        p.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(math.degrees(q[name]))
        p.CreateAttribute("state:angular:physics:velocity", Sdf.ValueTypeNames.Float).Set(0.)
    stage.GetRootLayer().Save()
    author_snapshot = output / "box_positive_author_snapshot.py"; shutil.copyfile(__file__, author_snapshot)
    kinematics_snapshot = output / "box_positive_kinematics_snapshot.py"; shutil.copyfile(ik.__file__, kinematics_snapshot)
    spec["preparation_sources"].extend([worker.base.artifact(author_snapshot), worker.base.artifact(kinematics_snapshot)])
    spec["scene_sha256"] = worker.base.digest(output / "initial.usda")
    spec["initial_joint_positions_rad"] = q
    spec["robot_reset"] = "Native FK-baked safe robot approach with open fingers; exact source object/table untouched"
    spec["box_positive_authoring"] = {"author": worker.base.artifact(__file__),
        "parent": worker.base.artifact(parent / "g1_candidate.json"), "source_arrays_changed": False,
        "object_and_table_modified": False, "native_joint_frames_limits_masses_modified": False,
        "task_success": "NOT_VALIDATED"}
    spec["initial_geometry_screen"] = complete_geometry_screen(stage, spec)
    worker.base.save(output / "g1_candidate.json", spec); sources.preflight(output)
    with sources.source_preflight_dispatch(): ik.load_candidate(output)
    return spec


def prepare(base_candidate, episode, guard, grip_file, output, *, maximum_placements=36):
    from pxr import Usd, UsdGeom
    output = Path(output).absolute(); require(not output.exists(), "Use a fresh private engineering authoring folder")
    measured = baseline(episode, guard); spec = sources.preflight(base_candidate)
    grip = worker.read(grip_file); closed, pinch = declared_grip(grip, spec, measured)
    with sources.source_preflight_dispatch(): model, _ = ik.load_candidate(base_candidate)
    stage = Usd.Stage.Open(str(Path(base_candidate) / spec["scene"]))
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"]).ComputeWorldBound(stage.GetPrimAtPath("/World/Table")).ComputeAlignedBox()
    bounds = [list(box.GetMin()), list(box.GetMax())]
    selected, trials = search(model, spec, closed, pinch, measured, bounds, maximum_placements=maximum_placements)
    output.mkdir(parents=True)
    report = {"schema_version": VERSION, "number": 435, "measured_baseline": measured,
        "grip_definition": worker.base.artifact(grip_file), "table_bounds_world_m": bounds,
        "placement_trials": trials, "selected": selected, "task_success": "NOT_VALIDATED", "model_calls": 0, "simulation_calls": 0}
    if selected is None:
        report["status"] = "NO_BOUNDED_NATIVE_IK_PATH_FOUND"; worker.base.save(output / "authoring.json", report); return report
    with sources.source_preflight_dispatch():
        placement.author(base_candidate, output / "placement_neutral", neutral_wrist_position_m=selected["neutral_wrist_position_m"], yaw_delta_degrees=selected["yaw_degrees"])
    authored = bake_robot_reset(output / "placement_neutral", output / "candidate", selected["reset_q"])
    require(not authored["initial_geometry_screen"]["potential_overlaps"], "Safe approach reset has input collider AABB overlaps")
    steps = [{"joint_targets_rad": selected["arc_targets"][0]["fit"]["joint_targets_rad"], "duration_s": 4.},
        {"joint_targets_rad": grip["pinch_joint_targets_rad"], "duration_s": 3.}]
    for target in selected["arc_targets"][1:]: steps.append({"joint_targets_rad": target["fit"]["joint_targets_rad"], "duration_s": 1.})
    steps.append({"joint_targets_rad": selected["arc_targets"][-1]["fit"]["joint_targets_rad"], "duration_s": 1.})
    for target in reversed(selected["arc_targets"][:-1]): steps.append({"joint_targets_rad": target["fit"]["joint_targets_rad"], "duration_s": 1.})
    plan = {"schema_version": "arctic.g1_joint_motor_plan/1", "steps": steps}
    worker.validate_plan(plan, authored); worker.base.save(output / "positive_motor_plan.json", plan)
    report.update({"status": "CPU_KINEMATIC_CONTROL_PREPARED_REQUIRES_NEW_MATCHED_PHYSICAL_CONTROLS",
        "candidate": str(output / "candidate"), "plan": worker.base.artifact(output / "positive_motor_plan.json"),
        "geometry_screen": authored["initial_geometry_screen"], "original_source_use_outcome": "NOT_VALIDATED"})
    worker.base.save(output / "authoring.json", report); return report


def prepare_hook(base_candidate, episode, guard, geometry_file, output, *, maximum_placements=36,
                 press_distance_m=.010):
    """One contact pre-open probe; deliberately no full-use-positive claim."""
    from pxr import Usd, UsdGeom
    require(type(press_distance_m) in (int, float) and math.isfinite(press_distance_m) and 0 < press_distance_m <= .02,
            "Bound prospective robot target preload to20mm; object remains passive")
    output = Path(output).absolute(); require(not output.exists(), "Use a fresh private hook authoring directory")
    measured = baseline(episode, guard); spec = sources.preflight(base_candidate); geometry = worker.read(geometry_file)
    require(geometry.get("schema_version") == "b06.box435_exterior_hook_geometry/1" and
        geometry.get("source_candidate_sha256") == worker.base.digest(Path(base_candidate) / "g1_candidate.json") and
        geometry.get("measured_trace_sha256") == measured["raw_trace"]["sha256"], "Exterior hook geometry belongs to another source/baseline")
    preset = geometry["hook_finger_preset_rad"]
    q = dict(spec["initial_joint_positions_rad"])
    for name, value in preset.items():
        require(name.startswith("right_") and spec["joints"].get(name, {}).get("group") == "hand", "Hook preset must use actual native right-hand DOFs")
        low, high = spec["joints"][name]["limits_rad"]
        require(math.isfinite(value) and low <= value <= high, "Hook preset exceeds native hand bounds")
        q[name] = value
    # The inactive left arm is explicitly stowed above the native source box;
    # the neutral left hand otherwise sweeps through the source initial pose.
    stow = {"left_shoulder_pitch_joint": -1.2}
    for name, value in stow.items():
        low, high = spec["joints"][name]["limits_rad"]
        require(low <= value <= high, "Left-arm stow must preserve native limits")
        q[name] = value
    with sources.source_preflight_dispatch(): model, _ = ik.load_candidate(base_candidate)
    stage = Usd.Stage.Open(str(Path(base_candidate) / spec["scene"]))
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"]).ComputeWorldBound(stage.GetPrimAtPath("/World/Table")).ComputeAlignedBox()
    bounds = [list(box.GetMin()), list(box.GetMax())]
    attempts = []; selected = None
    for configuration in geometry["valid_static_input_hull_configurations"]:
        require(not configuration["collisions"], "Hook hand has native input-hull collisions")
        pose = ik.pose_matrix(configuration["palm_pose"]["position_m"], configuration["palm_pose"]["orientation_wxyz"])
        # This is a motor-goal displacement, smoothly swept after reset. It is
        # not a body teleport, source-shape change or object force command.
        pose[:3, 3] -= press_distance_m * np.asarray(geometry["lid_outward_normal_world"])
        solution, trials = search(model, spec, pose, q, measured, bounds, maximum_placements=maximum_placements,
            opening_angle_rad=.15, reset_hand_q=preset,
            approach_offset_world_m=(.20 * np.asarray(geometry["lid_outward_normal_world"]) + np.array([0., 0., .10])).tolist())
        attempts.append({"roll_degrees": configuration["roll_degrees"], "placement_trials": trials})
        if solution is not None:
            selected = solution; break
    output.mkdir(parents=True)
    report = {"schema_version": VERSION, "number": 435, "mode": "EXTERIOR_HOOK_PREOPEN_CONTACT_PROBE",
        "geometry_evidence": worker.base.artifact(geometry_file), "measured_baseline": measured,
        "source_candidate": worker.base.artifact(Path(base_candidate) / "g1_candidate.json"),
        "prospective_target_press_m": press_distance_m, "prospective_open_arc_rad": .15,
        "inactive_arm_stow_rad": stow,
        "attempts": attempts, "selected": selected, "model_calls": 0, "simulation_calls": 0,
        "task_success": "NOT_VALIDATED", "full_positive_use_control": False}
    if selected is None:
        report["status"] = "NO_BOUNDED_NATIVE_HOOK_IK_PATH_FOUND"; worker.base.save(output / "authoring.json", report); return report
    with sources.source_preflight_dispatch():
        placement.author(base_candidate, output / "placement_neutral", neutral_wrist_position_m=selected["neutral_wrist_position_m"], yaw_delta_degrees=selected["yaw_degrees"])
    authored = bake_robot_reset(output / "placement_neutral", output / "candidate", selected["reset_q"])
    require(not authored["initial_geometry_screen"]["potential_overlaps"], "New hook approach has robot/object/table input AABB overlaps")
    steps = [{"joint_targets_rad": selected["arc_targets"][0]["fit"]["joint_targets_rad"], "duration_s": 4.}]
    for row in selected["arc_targets"][1:]: steps.append({"joint_targets_rad": row["fit"]["joint_targets_rad"], "duration_s": .5})
    steps.append({"joint_targets_rad": selected["arc_targets"][-1]["fit"]["joint_targets_rad"], "duration_s": 1.})
    plan = {"schema_version": "arctic.g1_joint_motor_plan/1", "steps": steps}; worker.validate_plan(plan, authored)
    worker.base.save(output / "hook_probe_motor_plan.json", plan)
    report.update({"status": "CPU_NATIVE_HOOK_PROBE_READY_REQUIRES_FRESH_MEASURED_CONTROLS", "candidate": str(output / "candidate"),
        "plan": worker.base.artifact(output / "hook_probe_motor_plan.json"), "geometry_screen": authored["initial_geometry_screen"]})
    worker.base.save(output / "authoring.json", report); return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base-candidate", "episode", "guard", "grip", "out"): p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--maximum-placements", type=int, default=36); p.add_argument("--hook", action="store_true")
    p.add_argument("--press-distance-m", type=float, default=.010); a = p.parse_args(argv)
    if a.hook:
        value = prepare_hook(a.base_candidate, a.episode, a.guard, a.grip, a.out,
            maximum_placements=a.maximum_placements, press_distance_m=a.press_distance_m)
    else: value = prepare(a.base_candidate, a.episode, a.guard, a.grip, a.out, maximum_placements=a.maximum_placements)
    print(json.dumps({"status": value["status"], "number": 435, "task_success": "NOT_VALIDATED"}))


if __name__ == "__main__": main()
