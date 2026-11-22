"""Meaningful offline checks of scene composition and persona-dependent success."""
import copy
import hashlib
import json
import math
from pxr import Usd, UsdGeom, UsdPhysics
from task_logic import ROOT, CONFIG, initial_state, make_observation, evaluate, read_config

def state_from_usd(stage):
    cache = UsdGeom.XformCache()
    result = {}
    for name, cfg in CONFIG["objects"].items():
        matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(cfg["prim_path"]))
        q = matrix.ExtractRotationQuat()
        result[name] = {"position": list(matrix.ExtractTranslation()),
                        "orientation_wxyz": [q.GetReal(), *q.GetImaginary()]}
    return result

def main():
    checks = {}
    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)
    env = Usd.Stage.Open(str(ROOT/"scenes/shared_desk.usda"))
    g1 = Usd.Stage.Open(str(ROOT/"scenes/shared_desk_g1.usda"))
    check("USD_composition_resolves", not env.GetCompositionErrors() and not g1.GetCompositionErrors())
    check("meters_and_Z_up", UsdGeom.GetStageMetersPerUnit(env)==1 and UsdGeom.GetStageUpAxis(env)=="Z")
    check("single_physics_scene", len([p for p in g1.Traverse() if p.IsA(UsdPhysics.Scene)])==1)
    robot = g1.GetPrimAtPath("/World/Robot")
    check("G1_three_finger_both_hands", all(robot.GetVariantSet(side+"_hand").GetVariantSelection()=="ThreeFinger" for side in ("left","right")))
    check("G1_base_is_rigid", g1.GetPrimAtPath("/World/Robot/pelvis").HasAPI(UsdPhysics.RigidBodyAPI))
    check("one_anchored_articulation", [str(p.GetPath()) for p in g1.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]==["/World/Robot/TaskBaseAnchor"])
    revolute = [p for p in g1.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    check("G1_43_revolute_joints", len(revolute)==43)
    check("seven_joints_per_hand", all(len([p for p in revolute if f"/{side}_hand/" in str(p.GetPath())])==7 for side in ("left","right")))
    for name in ("mouse","notebook","mug"):
        prim = env.GetPrimAtPath(CONFIG["objects"][name]["prim_path"])
        check(f"{name}_dynamic_with_mass_and_collisions", prim.HasAPI(UsdPhysics.RigidBodyAPI)
              and UsdPhysics.MassAPI(prim).GetMassAttr().Get()>0
              and any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim)))
    actual_initial = state_from_usd(env)
    check("USD_matches_shared_initial_state", actual_initial==initial_state())
    obs_a, obs_b = (make_observation(copy.deepcopy(actual_initial), p) for p in ("A","B"))
    check("identical_instruction_and_scene", obs_a["instruction"]==obs_b["instruction"] and obs_a["objects"]==obs_b["objects"])
    check("different_persona_only", obs_a["persona"]!=obs_b["persona"])
    check("goals_hidden_from_observations", "goal" not in json.dumps(obs_a).lower())
    scores = {}
    for persona, wrong in (("A","B"),("B","A")):
        stage = Usd.Stage.Open(str(ROOT/f"scenes/goal_{persona}.usda"))
        check(f"goal_{persona}_USD_resolves", not stage.GetCompositionErrors())
        state = state_from_usd(stage)
        scores[persona] = evaluate(state, persona)
        check(f"goal_{persona}_passes_own_persona", scores[persona]["success"])
        check(f"goal_{persona}_fails_wrong_persona", not evaluate(state,wrong)["success"])
        check(f"initial_fails_persona_{persona}", not evaluate(actual_initial,persona)["success"])
        lifted = copy.deepcopy(state); lifted["mug"]["position"][2] += .1
        check(f"held_mug_fails_{persona}", not evaluate(lifted,persona)["success"])
        tilted = copy.deepcopy(state); tilted["mug"]["orientation_wxyz"] = [math.sqrt(.5),math.sqrt(.5),0,0]
        check(f"spilled_mug_fails_{persona}", not evaluate(tilted,persona)["success"])
        changed = copy.deepcopy(state); changed["keyboard"]["position"][0] += .02
        check(f"moved_keyboard_fails_{persona}", not evaluate(changed,persona)["success"])
        alternative = copy.deepcopy(state); alternative["mouse"]["position"][0] += -.01 if persona=="A" else .01
        check(f"valid_alternative_layout_passes_{persona}", evaluate(alternative,persona)["success"])
    invalid = copy.deepcopy(actual_initial); invalid["mouse"]["position"][0] = float("nan")
    check("invalid_positions_fail", not evaluate(invalid,"A")["success"])
    # Parse and resolve after relocating the package to ensure relative references are portable.
    report = {"passed": len(checks), "checks": checks, "example_goal_scores": scores,
        "initial_scene_sha256": hashlib.sha256((ROOT/"scenes/shared_desk.usda").read_bytes()).hexdigest(),
        "runtime_validation": "Offline USD/task checks only; this validator does not execute PhysX or RTX capture."}
    (ROOT/"validation_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(f"Passed {len(checks)} checks. Wrote {ROOT/'validation_report.json'}")

if __name__ == "__main__":
    main()
