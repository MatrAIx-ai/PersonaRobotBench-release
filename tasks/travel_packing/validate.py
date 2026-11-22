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
    floor = world_bounds('/World/Bag/Lining')
    check('bag_scoring_surface_matches_liner', abs(floor.GetMax()[2]-CONFIG['regions']['bag']['surface_z']) < 1e-5)
    bottom = world_bounds('/World/Bag/Bottom')
    check('liner_and_shell_no_coplanar_top', floor.GetMax()[2]-bottom.GetMax()[2] > .005)
    wheel = world_bounds('/World/Bag/Wheel0_0')
    stand = world_bounds('/World/LuggageStand/Top')
    check('suitcase_wheels_supported', abs(wheel.GetMin()[2]-stand.GetMax()[2]) < 1e-5)
    check('suitcase_open_lid', world_bounds('/World/Bag/Lid').GetMax()[2] > 1.1)
    shell = env.GetPrimAtPath('/World/Bag/Shell')
    check('suitcase_shell_keeps_concave_interior', shell.HasAPI(UsdPhysics.CollisionAPI)
          and not shell.HasAPI(UsdPhysics.MeshCollisionAPI))
    for name in ('shirt','pants','jacket'):
        prim = env.GetPrimAtPath(CONFIG['objects'][name]['prim_path'] + '/Fabric')
        check(name+'_shaped_mesh', prim.IsA(UsdGeom.Mesh) and len(UsdGeom.Mesh(prim).GetPointsAttr().Get()) > 30)
        check(name+'_dynamic_convex_collision', UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == 'convexHull')
    for name in ('Lotion/Body','Cosmetic/Body','SunscreenTube'):
        check('visible_toiletry_'+name, bool(env.GetPrimAtPath('/World/Objects/Toiletries/'+name)))
    for name, cfg in CONFIG["objects"].items():
        prim = env.GetPrimAtPath(cfg["prim_path"])
        check(name + "_exists", bool(prim))
        check(name + "_rigid", prim.HasAPI(UsdPhysics.RigidBodyAPI))
    report = {"passed": len(checks), "checks": checks, "reference_scores": {p: evaluate(reference_state(p), p) for p in ("A", "B")}}
    (ROOT / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Passed", len(checks), "checks for", CONFIG["title"])


if __name__ == "__main__":
    main()
