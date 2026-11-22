"""Offline validation for task-kit packages (46-65, 88-94): USD composition, G1, physics metadata, personas, negatives."""
import copy
import hashlib
import json
import sys
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics
from scripts.task_kit import TaskLogic, state_from_stage, plan


def validate(root):
    root = Path(root)
    logic = TaskLogic(root)
    config = logic.config
    checks = {}
    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)
    states = {}
    personas = sorted(logic.personas)
    # Process tasks (same final arrangement for every user, scored on the recorded trajectory) set
    # "same_final_state": their reference goals must pass every user, and only the process differs.
    same_final = bool(config.get("same_final_state"))
    for file in (config["scene_name"]+".usda", config["scene_name"]+"_g1.usda", *("goal_"+p+".usda" for p in personas)):
        stage = Usd.Stage.Open(str(root/"scenes"/file))
        check(file+"_opens", stage is not None and not stage.GetCompositionErrors())
        check(file+"_units", UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == "Z")
        check(file+"_physics", sum(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()) == 1)
        check(file+"_camera", stage.GetPrimAtPath("/World/Cameras/Overview").IsA(UsdGeom.Camera))
        if "_g1" in file or file.startswith("goal_"):
            robot = stage.GetPrimAtPath("/World/Robot")
            check(file+"_G1_43_joints", sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot)) == 43)
            check(file+"_fixed_base", stage.GetPrimAtPath("/World/Robot/TaskBaseAnchor").HasAPI(UsdPhysics.ArticulationRootAPI))
        for name, cfg in config["objects"].items():
            prim = stage.GetPrimAtPath(cfg["prim_path"])
            check(file+"_"+name+"_dynamic", prim.HasAPI(UsdPhysics.RigidBodyAPI))
            check(file+"_"+name+"_collision", any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim)))
            check(file+"_"+name+"_mass", UsdPhysics.MassAPI(prim).GetMassAttr().Get() > 0)
        for name, fixture in config.get("fixtures", {}).items():
            link = stage.GetPrimAtPath(fixture["link_path"])
            joint = stage.GetPrimAtPath(fixture["joint_path"])
            check(file+"_"+name+"_link_dynamic", link.HasAPI(UsdPhysics.RigidBodyAPI))
            check(file+"_"+name+"_link_collision", any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(link)))
            check(file+"_"+name+"_joint", joint.IsA(UsdPhysics.RevoluteJoint if fixture["type"] == "revolute" else UsdPhysics.PrismaticJoint))
            check(file+"_"+name+"_articulation_root", stage.GetPrimAtPath(fixture["prim_path"]).HasAPI(UsdPhysics.ArticulationRootAPI))
        if "_g1" in file:
            states["initial"] = state_from_stage(stage, config)
        if file.startswith("goal_"):
            states[file[5]] = state_from_stage(stage, config)
    initial = logic.initial_state()
    check("initial_matches_config", all(_close(states["initial"][k], initial[k]) for k in initial))
    for persona in personas:
        result = logic.evaluate(states[persona], persona)
        check(persona+"_goal_passes", result["success"])
        check(persona+"_goal_progress_complete", result["metrics"]["progress"] >= 0.999)
        for other in personas:
            if other == persona:
                continue
            if same_final:
                check(persona+"_goal_also_passes_"+other, logic.evaluate(states[persona], other)["success"])
            else:
                name = persona+"_goal_fails_other" if len(personas) == 2 else persona+"_goal_fails_"+other
                check(name, not logic.evaluate(states[persona], other)["success"])
        check(persona+"_initial_fails", not logic.evaluate(states["initial"], persona)["success"])
        movable = [n for n, c in config["objects"].items() if c["movable"]]
        bad = copy.deepcopy(states[persona])
        if movable:
            bad[movable[0]]["position"][0] = float("nan")
        else:
            bad[next(iter(config["fixtures"]))]["joint_position"] = float("nan")
        check(persona+"_invalid_rejected", not logic.evaluate(bad, persona)["success"])
        if movable:
            bad = copy.deepcopy(states[persona]); bad[movable[0]]["position"][2] += .3
            check(persona+"_lifted_rejected", not logic.evaluate(bad, persona)["success"])
        # Swapping in the other persona's placement of any object or fixture must fail this persona.
        def requirements(p, name):
            return sorted(json.dumps({k: v for k, v in item.items() if k != "name"}, sort_keys=True)
                          for item in logic.criteria[p] if item.get("object") == name or item.get("fixture") == name)
        # Swapping in the other user's placement, object by object: the objects whose requirements differ must
        # each be rejected unless the other user's placement happens to satisfy this user's requirement too
        # (e.g. both want the bowl in the cabinet); at least one swap must be rejected.
        if same_final:
            continue
        rejected = 0
        for other, name in ((o, n) for o in personas if o != persona for n in logic.read_config("reference_goals.json")[o]):
            mine, theirs = set(requirements(persona, name)), set(requirements(other, name))
            swapped = copy.deepcopy(states[persona])
            swapped[name] = copy.deepcopy(states[other][name])
            if swapped[name] == states[persona][name] or mine <= theirs:
                continue
            result = logic.evaluate(swapped, persona)
            own = [item for item in logic.criteria[persona] if item.get("object") == name or item.get("fixture") == name]
            if all(result["checks"].get(item["name"], False) for item in own):
                continue  # the other placement also meets this user's requirement for that object
            check(f"{persona}_{name}_other_placement_rejected", not result["success"])
            rejected += 1
        check(f"{persona}_some_other_placement_rejected", rejected >= 1)
    initial_eval = logic.evaluate(states["initial"], personas[0])
    check("initial_progress_zero", initial_eval["metrics"]["progress"] <= 1e-9)
    observations = [logic.make_observation(states["initial"], p) for p in personas]
    check("same_instruction", all(o["instruction"] == config["instruction"] for o in observations))
    check("same_initial_objects", all(o["objects"] == observations[0]["objects"] for o in observations))
    check("different_preferences", all(a["persona"]["preferences"] != b["persona"]["preferences"]
                                       for i, a in enumerate(observations) for b in observations[i+1:]))
    if not same_final:
        check("different_plans", all(plan(logic, a)["actions"] != plan(logic, b)["actions"]
                                     for i, a in enumerate(personas) for b in personas[i+1:]))
    check("criteria_named", all(len({i["name"] for i in logic.criteria[p]}) == len(logic.criteria[p]) for p in personas))
    # The G1 copy is this package's own, or another package's (task.json "robot_asset").
    robot = (root/"scenes"/config.get("robot_asset", "../assets/vendor/Isaac/Robots/Unitree/G1/g1.usd")).resolve()
    owner = next(parent.parent.parent for parent in robot.parents if parent.name == "vendor")
    manifest = json.loads((owner/"assets/vendor/provenance.json").read_text())
    for item in manifest["files"]:
        check("vendor_"+Path(item["path"]).name, hashlib.sha256((owner/item["path"]).read_bytes()).hexdigest() == item["sha256"])
    report = {"passed": len(checks), "checks": checks,
              "scope": "Offline composition, physics metadata, robot, personas, success criteria, negative cases and assets; runtime testing separate."}
    (root/"validation_report.json").write_text(json.dumps(report, indent=2)+"\n")
    print("Passed", len(checks), "checks for", config["title"])
    return report


def _close(a, b, tol=1e-4):
    if isinstance(a, dict):
        return all(k in b and _close(a[k], b[k], tol) for k in a if k != "world_corners")
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    try:
        return abs(float(a)-float(b)) <= tol
    except (TypeError, ValueError):
        return a == b
