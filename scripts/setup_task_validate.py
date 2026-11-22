"""Offline composition and task checks; never represents a robot rollout."""
import copy
import json
from pathlib import Path

from scripts.setup_task_logic import SetupTaskLogic, state_from_stage


def validate(root):
    from pxr import Usd, UsdGeom, UsdPhysics
    root = Path(root)
    logic = SetupTaskLogic(root)
    cfg = logic.config
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(str(root.name)+": "+name)

    for layout in ["initial", *logic.personas]:
        filename = cfg["scene_name"]+"_g1.usda" if layout == "initial" else "goal_"+layout+".usda"
        stage = Usd.Stage.Open(str(root/"scenes"/filename))
        check(layout+"_composes", stage is not None and not stage.GetCompositionErrors())
        check(layout+"_units", UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1)
        robot = stage.GetPrimAtPath("/World/Robot")
        check(layout+"_G1", sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot)) == 43)
        for name, obj in cfg["objects"].items():
            prim = stage.GetPrimAtPath(obj["prim_path"])
            check(layout+"_"+name+"_rigid", prim.HasAPI(UsdPhysics.RigidBodyAPI))
            check(layout+"_"+name+"_collider", any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim)))
        for name, f in cfg.get("fixtures", {}).items():
            check(layout+"_"+name+"_joint", stage.GetPrimAtPath(f["joint_path"]).IsA(UsdPhysics.Joint))
        state = state_from_stage(stage, cfg)
        if cfg["scene_name"] == "window_blind":
            slats = [(name, f) for name, f in cfg["fixtures"].items() if "slat_index" in f]
            check(layout+"_thirteen_slat_hinges", len(slats) == 13)
            cache = UsdGeom.XformCache()
            bounds = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_], useExtentsHint=False)
            furniture_bounds = [(f["name"], bounds.ComputeWorldBound(stage.GetPrimAtPath("/World/Furniture/"+f["name"])).ComputeAlignedRange())
                                for f in cfg["furniture"]]
            for name, fixture in cfg["fixtures"].items():
                box = bounds.ComputeWorldBound(stage.GetPrimAtPath(fixture["link_path"])).ComputeAlignedRange()
                lo, hi = box.GetMin(), box.GetMax()
                for furniture_name, other in furniture_bounds:
                    other_lo, other_hi = other.GetMin(), other.GetMax()
                    check(layout+"_"+name+"_clears_"+furniture_name,
                          any(hi[i] <= other_lo[i] or other_hi[i] <= lo[i] for i in range(3)))
            for name, f in slats:
                joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f["joint_path"]))
                check(layout+"_"+name+"_horizontal_hinge", joint.GetAxisAttr().Get() == "X")
                matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f["link_path"]))
                center = matrix.ExtractTranslation()
                check(layout+"_"+name+"_fixed_hinge_center", abs(center[1]-.57) < 1e-5
                      and abs(center[2]-(1.35+f["parent_offset"][2]+state["raise"]["joint_position"])) < 1e-5)
                check(layout+"_"+name+"_same_tilt", abs(state[name]["joint_position"]-state["slats"]["joint_position"]) < 1e-5)
                if f.get("coupled_to_fixture"):
                    drive = UsdPhysics.DriveAPI(joint, "angular")
                    check(layout+"_"+name+"_force_drive", drive.GetStiffnessAttr().Get() > 0 and drive.GetMaxForceAttr().Get() > 0)
        if layout == "initial":
            for p in logic.personas:
                check(p+"_initial_fails", not logic.evaluate(state, p, require_contacts=False)["success"])
        else:
            result = logic.evaluate(state, layout, require_contacts=False)
            check(layout+"_goal_geometry", result["success"])
            check(layout+"_progress_complete", result["metrics"]["progress"] >= .999)
            check(layout+"_requires_runtime_evidence", not logic.evaluate(state, layout)["success"])
            for other in logic.personas:
                if other != layout:
                    check(layout+"_rejects_"+other, not logic.evaluate(state, other, require_contacts=False)["success"])
    report = {"scope": "offline_composition_and_geometry_only", "checks": checks, "passed": len(checks)}
    (root/"validation_report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(root.name, "passed", len(checks), "offline checks")
    return report
