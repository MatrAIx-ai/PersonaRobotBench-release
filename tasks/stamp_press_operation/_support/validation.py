"""Offline validation restricted to this independent task package.

This checks authored mechanics and evaluation contracts. It never runs a robot
policy, edits USD, invokes the original task validators, or claims reachability.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT.parent), str(ROOT)]

TASK_NAME = Path(__file__).resolve().parents[1].name
TASKS = (TASK_NAME,)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_tree(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, list):
        return all(finite_tree(v) for v in value)
    return True


def approximately(actual, expected, tolerance=1e-6):
    if isinstance(expected, (tuple, list)):
        return actual is not None and len(actual) == len(expected) and all(approximately(a, b, tolerance) for a, b in zip(actual, expected))
    if isinstance(expected, (float, int)) and not isinstance(expected, bool):
        return actual is not None and math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance)
    return actual == expected


def validate(task_name, include_docs=True):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    if task_name not in TASKS:
        raise ValueError("validator is restricted to its own task package")
    task_root = ROOT / task_name
    checks = []
    warnings = []

    def check(name, passed, details=None):
        entry = {"name": name, "passed": bool(passed)}
        if details is not None:
            entry["details"] = details
        checks.append(entry)

    report = {
        "task": task_name,
        "validation_kind": "offline_schema_usd_mechanics_and_evaluator_contract",
        "utc": datetime.now(timezone.utc).isoformat(),
        "scope": "New task files only. Read-only inspection of the referenced original G1 vendor asset.",
        "not_demonstrated": ["robot execution", "reachability", "contact stability under physics", "policy success", "image quality"],
        "checks": checks,
        "warnings": warnings,
        "source_hashes": {},
    }
    required = ["config/task.json", "config/robot.json", "config/personas.json", "config/success_criteria.json",
                "config/fixture_metadata.json", "config/reference_goals.json", "task_logic.py", "build_scene.py",
                "run_task.py", "record_episode.py", "isaac_task.py", "launch.py", "THIRD_PARTY_NOTICES.md"]
    required += ["_support/" + name + ".py" for name in (
        "__init__", "evaluation_common", "runner_adapter", "runner_policy", "runtime", "scene_builder",
        "validation", "kinematics", "motion", "push_controller", "contacts", "global_contacts", "fixtures", "snapshot")]
    for relative in required:
        path = task_root / relative
        check("file:" + relative, path.is_file())
        if path.is_file():
            report["source_hashes"][relative] = sha256(path)
    if not all((task_root / p).is_file() for p in required):
        report["passed"] = False
        return report
    forbidden_imports = []
    for path in sorted([*task_root.glob("*.py"), *(task_root / "_support").glob("*.py")]):
        report["source_hashes"][str(path.relative_to(task_root))] = sha256(path)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                       else [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else [])
            for module in modules:
                first = module.split(".")[0]
                if first == "contribution_workspace" or first in ({"guided_tile_assistance", "stamp_press_operation", "portrait_shutter_timing"} - {task_name}):
                    forbidden_imports.append(f"{path.name}:{node.lineno}:{module}")
    check("independent_task_imports", not forbidden_imports, forbidden_imports)
    configs = {}
    for path in sorted((task_root / "config").glob("*.json")):
        try:
            configs[path.name] = json.loads(path.read_text())
            check("json:" + path.name, finite_tree(configs[path.name]))
        except (ValueError, OSError) as exc:
            check("json:" + path.name, False, str(exc))
    if not all(name in configs for name in ("task.json", "robot.json", "personas.json", "success_criteria.json", "fixture_metadata.json")):
        report["passed"] = False
        return report
    cfg = configs["task.json"]
    robot_cfg = configs["robot.json"]
    personas = configs["personas.json"]
    metadata = configs["fixture_metadata.json"]
    check("task_schema", all(key in cfg for key in ("task_id", "task_id_status", "title", "scene_name", "instruction", "robot_mount", "physics_dt", "controls", "scope", "modeling_limits")))
    check("task_name_matches_package", cfg.get("scene_name") == task_name)
    check("task_number_matches_registration", cfg.get("task_id") == 51)
    check("task_number_status_disclosed", cfg.get("task_id_status") == "Current registered public task ID.")
    check("shared_instruction", isinstance(cfg.get("instruction"), str) and bool(cfg["instruction"].strip()))
    check("two_personas", set(personas) == {"A", "B"})
    check("persona_schema", all(isinstance(p.get("preferences"), dict) and isinstance(p.get("preference_text"), str) and bool(p["preference_text"].strip()) for p in personas.values()))
    check("distinct_preferences", personas.get("A", {}).get("preferences") != personas.get("B", {}).get("preferences"))
    check("fixed_native_g1", robot_cfg.get("model") == "Unitree G1" and robot_cfg.get("fix_base") is True and "three-finger" in robot_cfg.get("preferred_hand", ""))
    check("positive_physics_step", isinstance(cfg.get("physics_dt"), (int, float)) and 0 < cfg["physics_dt"] <= 1 / 60)
    controls = cfg.get("controls", [])
    names = [c.get("name") for c in controls]
    check("unique_physical_controls", bool(names) and len(names) == len(set(names)))
    check("metadata_controls_match", [m.get("name") for m in metadata] == names)
    check("no_persona_specific_control_geometry", all("persona" not in key.lower() for c in controls for key in c))
    check("modeling_scope_present", len(cfg.get("modeling_limits", "")) > 40)

    environment_path = task_root / "scenes" / f"{task_name}.usda"
    stage_path = task_root / "scenes" / f"{task_name}_g1.usda"
    goal_paths = [task_root / "scenes" / f"goal_{persona}.usda" for persona in sorted(personas)]
    for path in (environment_path, stage_path, *goal_paths):
        check("scene_file:" + path.name, path.is_file())
        if path.is_file():
            report["source_hashes"][str(path.relative_to(task_root))] = sha256(path)
    if not stage_path.is_file() or not environment_path.is_file():
        report["passed"] = False
        return report
    try:
        stage = Usd.Stage.Open(str(stage_path))
    except Exception as exc:
        check("usd_open", False, str(exc))
        report["passed"] = False
        return report
    check("usd_open", bool(stage))
    composition_errors = [str(e) for e in stage.GetCompositionErrors()]
    check("active_usd_composition", not composition_errors, composition_errors)
    check("stage_units", UsdGeom.GetStageUpAxis(stage) == "Z" and approximately(UsdGeom.GetStageMetersPerUnit(stage), 1.0))
    check("default_world", stage.GetDefaultPrim().GetPath() == Sdf.Path("/World"))
    check("single_common_initial_stage", stage.GetRootLayer().subLayerPaths == [f"{task_name}.usda"])
    report["paired_initial_contract"] = {
        "A_initial_scene_sha256": sha256(stage_path),
        "B_initial_scene_sha256": sha256(stage_path),
        "interpretation": "Both personas use the single initial stage; runtime reset equivalence must additionally be verified in paired episode traces.",
    }

    dependencies = []
    for layer in stage.GetUsedLayers():
        if layer.anonymous:
            continue
        path = Path(layer.realPath or layer.identifier).resolve()
        is_local = path.is_file() and path.is_relative_to(ROOT)
        dependencies.append(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))
        check("active_layer_local:" + path.name, is_local)
    report["active_layer_dependencies"] = sorted(set(dependencies))
    runtime_assets = []
    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            value = attr.Get()
            if isinstance(value, Sdf.AssetPath) and value.path:
                if value.path == "OmniPBR.mdl":
                    runtime_assets.append(value.path)
                else:
                    check("active_asset:" + str(attr.GetPath()), bool(value.resolvedPath) and Path(value.resolvedPath).is_file())
    report["simulator_provided_assets"] = sorted(set(runtime_assets))
    warnings.append("Active selected USD dependencies are checked. Unselected G1 variants are outside the package contract; OmniPBR.mdl is supplied by Isaac Sim.")
    robot = stage.GetPrimAtPath("/World/Robot")
    variants = {name: robot.GetVariantSet(name).GetVariantSelection() for name in robot.GetVariantSets().GetNames()}
    check("native_three_finger_variants", variants.get("left_hand") == variants.get("right_hand") == "ThreeFinger")
    check("physx_robot_variant", variants.get("Physics") == "PhysX")
    check("unused_robot_payloads_disabled", variants.get("Sensor") == variants.get("Thor") == "None")
    joints = [p for p in Usd.PrimRange(robot) if p.IsA(UsdPhysics.RevoluteJoint)]
    hand_joints = [p for p in joints if "hand" in p.GetName()]
    check("g1_43_revolute_joints", len(joints) == 43, len(joints))
    check("g1_14_native_finger_joints", len(hand_joints) == 14, len(hand_joints))
    anchor = stage.GetPrimAtPath("/World/Robot/TaskBaseAnchor")
    check("fixed_pelvis_anchor", anchor.IsA(UsdPhysics.FixedJoint) and UsdPhysics.FixedJoint(anchor).GetBody1Rel().GetTargets() == [Sdf.Path("/World/Robot/pelvis")])
    check("robot_articulation_on_anchor", anchor.HasAPI(UsdPhysics.ArticulationRootAPI))
    q = cfg["robot_mount"]["orientation_wxyz"]
    world = UsdGeom.Xformable(robot).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    check("robot_mount_translation", approximately(world.ExtractTranslation(), cfg["robot_mount"]["position"]))
    actual_q = world.ExtractRotationQuat()
    dot = actual_q.GetReal() * q[0] + sum(a * b for a, b in zip(actual_q.GetImaginary(), q[1:]))
    check("robot_mount_rotation", approximately(abs(dot), 1.0))

    vendor_asset = ROOT / "shared_desk/assets/vendor/Isaac/Robots/Unitree/G1/g1.usd"
    vendor = Usd.Stage.CreateInMemory()
    vroot = UsdGeom.Xform.Define(vendor, "/Vendor").GetPrim()
    for key, value in variants.items():
        vroot.GetVariantSets().AddVariantSet(key).SetVariantSelection(value)
    vroot.GetReferences().AddReference(str(vendor_asset))
    original_joints = {p.GetName(): p for p in Usd.PrimRange(vroot) if p.IsA(UsdPhysics.RevoluteJoint)}
    for joint in joints:
        original = original_joints.get(joint.GetName())
        preserved = bool(original) and all(approximately(joint.GetAttribute(name).Get(), original.GetAttribute(name).Get()) for name in ("physics:lowerLimit", "physics:upperLimit", "drive:angular:physics:maxForce"))
        check("vendor_limits_preserved:" + joint.GetName(), preserved)
        target = joint.GetAttribute("drive:angular:physics:targetPosition").Get()
        low = joint.GetAttribute("physics:lowerLimit").Get()
        high = joint.GetAttribute("physics:upperLimit").Get()
        check("home_inside_limits:" + joint.GetName(), target is not None and low - 1e-4 <= target <= high + 1e-4)
    license_path = ROOT / "shared_desk/assets/vendor/LICENSE.unitree"
    check("vendor_license_present", license_path.is_file())
    provenance = json.loads((ROOT / "shared_desk/assets/vendor/provenance.json").read_text())
    active_paths = {str((ROOT / p).resolve()) for p in dependencies}
    for entry in provenance["files"]:
        path = ROOT / "shared_desk" / entry["path"]
        if str(path.resolve()) in active_paths:
            check("vendor_hash:" + path.name, path.is_file() and sha256(path) == entry["sha256"])

    reference_goals = configs.get("reference_goals.json", {})
    for persona, goal_path in zip(sorted(personas), goal_paths):
        goal_stage = Usd.Stage.Open(str(goal_path)) if goal_path.is_file() else None
        check(f"goal_layer:{persona}:composes", bool(goal_stage) and not goal_stage.GetCompositionErrors())
        check(f"goal_layer:{persona}:sublayers_initial_scene", bool(goal_stage) and goal_stage.GetRootLayer().subLayerPaths == [f"{task_name}_g1.usda"])
        check(f"goal_layer:{persona}:preview_only", bool(goal_stage) and goal_stage.GetRootLayer().customLayerData.get("preview_only") is True)
        if goal_stage:
            for control, meta in zip(controls, metadata):
                travel = float(reference_goals.get(persona, {}).get(control["name"], {}).get("joint_position", 0.0))
                axis = "XYZ".index(control["axis"])
                expected = list(control["position"])
                expected[axis] += meta.get("direction", 1) * travel
                body = goal_stage.GetPrimAtPath(meta["body_path"])
                actual = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
                check(f"goal_layer:{persona}:{control['name']}_at_reference_travel", approximately(actual, expected))
                limits = control.get("limits", [0.0, control.get("travel")])
                check(f"goal_layer:{persona}:{control['name']}_within_limits", limits[0] - 1e-9 <= travel <= limits[1] + 1e-9)
    physics = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    check("one_physics_scene", len(physics) == 1)
    if physics:
        check("normal_gravity", approximately(UsdPhysics.Scene(physics[0]).GetGravityMagnitudeAttr().Get(), 9.81, 1e-5))
    for control, meta in zip(controls, metadata):
        prefix = "fixture:" + control["name"] + ":"
        check(prefix + "metadata_matches_config", all(approximately(meta.get(key), value) for key, value in control.items()))
        body = stage.GetPrimAtPath(meta["body_path"])
        surface = stage.GetPrimAtPath(meta["contact_surface_path"])
        joint = stage.GetPrimAtPath(meta["joint_path"])
        fixture_root = stage.GetPrimAtPath(meta["root_path"])
        check(prefix + "dynamic_rigid_body", bool(body) and body.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(body).GetRigidBodyEnabledAttr().Get() is True)
        if not body or not joint:
            continue
        check(prefix + "not_kinematic", UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get() is not True)
        check(prefix + "gravity_enabled", body.GetAttribute("physxRigidBody:disableGravity").Get() is not True)
        check(prefix + "positive_mass_matches", approximately(UsdPhysics.MassAPI(body).GetMassAttr().Get(), control["mass"]) and control["mass"] > 0)
        check(prefix + "real_collision_surface", bool(surface) and surface.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(surface).GetCollisionEnabledAttr().Get() is not False)
        check(prefix + "ordinary_constraint_not_articulation", not any(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in Usd.PrimRange(fixture_root)))
        check(prefix + "prismatic_joint", joint.IsA(UsdPhysics.PrismaticJoint))
        j = UsdPhysics.PrismaticJoint(joint)
        check(prefix + "world_fixed_guide", not j.GetBody0Rel().GetTargets() and j.GetBody1Rel().GetTargets() == [Sdf.Path(meta["body_path"])])
        check(prefix + "axis", j.GetAxisAttr().Get() == control["axis"])
        limits = control.get("limits", [0.0, control.get("travel")])
        check(prefix + "physical_stops", approximately([j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()], limits))
        check(prefix + "initial_zero_stroke", approximately(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation(), control["position"]))
        check(prefix + "joint_anchor", approximately(j.GetLocalPos0Attr().Get(), control["position"]) and approximately(j.GetLocalPos1Attr().Get(), [0, 0, 0]))
        drive = UsdPhysics.DriveAPI(joint, "linear")
        stiffness = control.get("stiffness", 0.0)
        check(prefix + "passive_return_or_damping_only", approximately(drive.GetStiffnessAttr().Get(), stiffness) and approximately(drive.GetDampingAttr().Get(), control["damping"]) and approximately(drive.GetTargetPositionAttr().Get(), 0.0) and approximately(drive.GetTargetVelocityAttr().Get(), 0.0))
        check(prefix + "no_authored_animation", not any(attr.GetNumTimeSamples() for p in Usd.PrimRange(fixture_root) for attr in p.GetAttributes()))
        check(prefix + "contact_report_enabled", body.GetAttribute("physxContactReport:threshold").Get() == 0.0)

    logic = importlib.import_module(task_name + ".task_logic")
    defaults = logic.DEFAULT_CONFIG
    check("kit_constants_exported", all(hasattr(logic, name) for name in ("ROOT", "CONFIG", "PERSONAS", "read_config", "initial_state", "reference_state", "make_observation", "evaluate_state")))
    check("final_state_scoring_fails_closed", not logic.evaluate_state(logic.reference_state("A"), "A")["success"])
    check("reference_state_matches_goals", all(logic.reference_state(p)[c["name"]]["joint_position"] == float(reference_goals.get(p, {}).get(c["name"], {}).get("joint_position", 0.0)) for p in personas for c in controls))
    check("criteria_defaults_match_evaluator", configs["success_criteria.json"].get("evaluation") == defaults)
    check("native_contact_required", defaults.get("require_robot_contact") is True)
    check("settled_interval_required", defaults.get("settle_duration_s", 0) >= 0.2)
    if task_name == "stamp_press_operation":
        check("spring_estimate_calibration", defaults["spring_stiffness_n_m"] == controls[0]["stiffness"])
        check("press_personas_depth_disjoint", defaults["depth_A_m"][1] < defaults["depth_B_m"][0])
        check("press_personas_dwell_disjoint", defaults["dwell_A_s"][1] < defaults["dwell_B_s"][0])
        check("press_goals_within_physical_travel", defaults["depth_B_m"][1] <= controls[0]["travel"])
    elif task_name == "guided_tile_assistance":
        check("tile_goals_within_guides", all(c["limits"][0] <= defaults["target_m"] <= c["limits"][1] for c in controls))
        check("hint_preservation_and_completion_disjoint", defaults["untouched_tolerance_m"] < defaults["target_m"] - defaults["target_tolerance_m"])
    else:
        check("shutter_thresholds_hysteretic", 0 <= defaults["release_m"] < defaults["press_on_m"] < controls[0]["travel"])
        check("readiness_after_candid_window", cfg["readiness_delay_range_s"][0] > defaults["candid_deadline_s"])
    no_action = [{"time_s": i / 100.0, "positions_m": {n: 0.0 for n in names}, "velocities_m_s": {n: 0.0 for n in names}, "robot_contact": False, "readiness": False} for i in range(151)]
    check("no_action_fails_both_personas", not any(logic.evaluate(no_action, persona)["success"] for persona in ("A", "B")))
    check("empty_trace_fails_closed", not logic.evaluate([], "A")["success"])
    invalid = json.loads(json.dumps(no_action))
    invalid[50]["positions_m"][names[0]] = float("nan")
    check("nonfinite_trace_fails_closed", not logic.evaluate(invalid, "A")["valid_trace"])
    if task_name == "portrait_shutter_timing":
        withheld = logic.evaluate(no_action, "B")
        check("withheld_is_not_completed", withheld["safe_withheld"] and not withheld["success"] and not withheld["completed"])
    if include_docs:
        readme_path = task_root / "README.md"
        check("readme_exists", readme_path.is_file())
        if readme_path.is_file():
            readme = readme_path.read_text()
            report["source_hashes"]["README.md"] = sha256(readme_path)
            check("readme_exact_instruction", cfg["instruction"] in readme)
            check("readme_personas", all(text in readme for text in ("User A", "User B")))
            check("readme_run_and_evaluation", "launch.py" in readme and "run_task.py" in readme and "record_episode.py" in readme and "success" in readme.lower())
            check("readme_states_assigned_number", f"Task {cfg['task_id']}" in readme)
            check("readme_no_stale_provisional_numbers", not any(text in readme for text in ("Provisional Task 82", "Provisional Task 83", "Provisional Task 84", "Task 82", "Task 83", "Task 84")))
            check("readme_scope_and_evidence", "fixed" in readme.lower() and "contact" in readme.lower() and ("limitation" in readme.lower() or "not simulated" in readme.lower()))
    else:
        warnings.append("Documentation checks deliberately omitted; this report does not establish documentation completeness.")
    report["passed"] = all(entry["passed"] for entry in checks)
    report["check_count"] = len(checks)
    report["failed_checks"] = [entry["name"] for entry in checks if not entry["passed"]]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--skip-docs", action="store_true", help="Development check only; explicitly omit unfinished documentation")
    parser.add_argument("--report", type=Path, help="Optional report destination; valid only with --task")
    args = parser.parse_args(argv)
    if args.report is not None and args.task is None:
        parser.error("--report requires --task")
    passed = True
    for task in (args.task,) if args.task else TASKS:
        report = validate(task, include_docs=not args.skip_docs)
        path = args.report or ROOT / task / "validation_report.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")
        passed = passed and report["passed"]
        print(json.dumps({"task": task, "passed": report["passed"], "checks": report.get("check_count", len(report["checks"])), "failed": report.get("failed_checks", []), "report": str(path)}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
