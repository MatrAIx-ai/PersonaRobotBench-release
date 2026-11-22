"""Offline checks for persona separation, reference goals, and USD composition."""
from pathlib import Path
import copy
import json
from pxr import Usd, UsdGeom, UsdPhysics
from task_logic import ROOT, CONFIG, PERSONAS, initial_state, reference_state, make_observation, evaluate


def main():
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)

    check("two_personas", set(PERSONAS) == {"A", "B"})
    check("different_preferences", PERSONAS["A"]["preferences"] != PERSONAS["B"]["preferences"])
    obs_a = make_observation(initial_state(), "A")
    obs_b = make_observation(initial_state(), "B")
    check("identical_initial_scene", obs_a["objects"] == obs_b["objects"])
    check("identical_instruction", obs_a["instruction"] == obs_b["instruction"] == CONFIG["instruction"])
    check("goals_hidden_from_observation", "reference_goal" not in json.dumps(obs_a) and "target_position" not in json.dumps(obs_a))
    for persona in ("A", "B"):
        goal = reference_state(persona)
        check("reference_" + persona + "_passes", evaluate(goal, persona)["success"])
        other = "B" if persona == "A" else "A"
        check("reference_" + persona + "_fails_" + other, not evaluate(goal, other)["success"])
        check("initial_fails_" + persona, not evaluate(initial_state(), persona)["success"])
        bad = copy.deepcopy(goal)
        first = next(iter(CONFIG["objects"]))
        bad[first]["position"][0] = float("nan")
        check("invalid_state_fails_" + persona, not evaluate(bad, persona)["success"])
    required = (CONFIG["scene_name"] + ".usda", CONFIG["scene_name"] + "_g1.usda", "goal_A.usda", "goal_B.usda")
    for filename in required:
        path = ROOT / "scenes" / filename
        check(filename + "_exists", path.is_file())
        stage = Usd.Stage.Open(str(path))
        check(filename + "_opens", stage is not None and not stage.GetCompositionErrors())
        check(filename + "_world", bool(stage.GetPrimAtPath("/World")))
        if filename.endswith("_g1.usda") or filename.startswith("goal_"):
            robot = stage.GetPrimAtPath("/World/Robot")
            check(filename + "_43_joints", sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot)) == 43)
    env = Usd.Stage.Open(str(ROOT / "scenes" / (CONFIG["scene_name"] + ".usda")))
    check("physics_scene", bool(env.GetPrimAtPath("/World/PhysicsScene")))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
    def world_bounds(path):
        return cache.ComputeWorldBound(env.GetPrimAtPath(path)).ComputeAlignedRange()
    cfg = CONFIG['objects']['tabletop']
    low, high = CONFIG['mechanical_height_limits_m']
    initial_surface = cfg['initial_position'][2] + cfg['size'][2]/2
    joint = UsdPhysics.PrismaticJoint(env.GetPrimAtPath('/World/LiftTable/HeightJoint'))
    check('lower_limit_matches_config', abs(joint.GetLowerLimitAttr().Get() + initial_surface - low) < 1e-6)
    check('upper_limit_matches_config', abs(joint.GetUpperLimitAttr().Get() + initial_surface - high) < 1e-6)
    for i in range(2):
        outer = world_bounds(f'/World/LiftTable/OuterSleeve{i}')
        collar = world_bounds(f'/World/LiftTable/SleeveCollar{i}')
        inner = world_bounds(cfg['prim_path'] + f'/InnerSleeve{i}')
        check(f'leg_{i}_fixed_parts_below_minimum_top', max(outer.GetMax()[2], collar.GetMax()[2]) < low-cfg['size'][2])
        check(f'leg_{i}_inner_attached_to_tabletop', env.GetPrimAtPath(cfg['prim_path'] + f'/InnerSleeve{i}').GetParent().GetPath() == cfg['prim_path'])
        check(f'leg_{i}_never_protrudes_above_slab', inner.GetMax()[2] < initial_surface-cfg['size'][2])
        for label, height in (('low',low), ('high',high)):
            shift = height-initial_surface
            check(f'leg_{i}_{label}_sleeves_overlap', inner.GetMin()[2]+shift < outer.GetMax()[2]
                  and inner.GetMax()[2]+shift > outer.GetMin()[2])
    for name, cfg in CONFIG["objects"].items():
        prim = env.GetPrimAtPath(cfg["prim_path"])
        check(name + "_exists", bool(prim))
        check(name + "_rigid", prim.HasAPI(UsdPhysics.RigidBodyAPI))
    report = {"passed": len(checks), "checks": checks, "reference_scores": {p: evaluate(reference_state(p), p) for p in ("A", "B")}}
    (ROOT / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Passed", len(checks), "checks for", CONFIG["title"])


if __name__ == "__main__":
    main()
