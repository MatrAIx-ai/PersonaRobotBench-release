"""Offline validation of temporal tasks; no simulator completion claims."""
import copy
import json
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scripts.behavior_task_logic import BehaviorLogic
from scripts.task_kit import state_from_stage


def validate(root):
    root=Path(root); logic=BehaviorLogic(root); checks={}
    def check(name,condition):
        checks[name]=bool(condition)
        if not condition: raise AssertionError(name)
    for name in [logic.config["scene_name"],logic.config["scene_name"]+"_g1",*["goal_"+p for p in logic.personas]]:
        stage=Usd.Stage.Open(str(root/"scenes"/(name+".usda")))
        check(name+"_composes",bool(stage) and not stage.GetCompositionErrors())
        check(name+"_units",UsdGeom.GetStageMetersPerUnit(stage)==1 and UsdGeom.GetStageUpAxis(stage)=="Z")
        check(name+"_physics",sum(p.IsA(UsdPhysics.Scene) for p in stage.Traverse())==1)
        for obj,cfg in logic.config["objects"].items():
            prim=stage.GetPrimAtPath(cfg["prim_path"])
            check(name+obj+"_rigid",prim.HasAPI(UsdPhysics.RigidBodyAPI))
            check(name+obj+"_collisions",any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim)))
            check(name+obj+"_mass",UsdPhysics.MassAPI(prim).GetMassAttr().Get()>0)
        if name!=logic.config["scene_name"]:
            robot=stage.GetPrimAtPath("/World/Robot")
            check(name+"_robot",sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot))==43)
        state=state_from_stage(stage,logic.config)
        check(name+"_poses_cannot_prove_behavior",not any(logic.evaluate(state,p,require_contacts=False)["success"] for p in logic.personas))
        for tool,cfg in logic.config.get("sliding_tools",{}).items():
            base=logic.config["objects"][tool]["prim_path"]
            jaw=logic.config["objects"][cfg["jaw"]]["prim_path"]
            joint=UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(base+"/JawSlide"))
            check(name+tool+"_connected_slider",bool(joint) and list(map(str,joint.GetBody0Rel().GetTargets()))==[base] and list(map(str,joint.GetBody1Rel().GetTargets()))==[jaw])
            position=logic.slider_position(state,tool)
            check(name+tool+"_slider_within_limits",joint.GetLowerLimitAttr().Get()-1e-6<=position<=joint.GetUpperLimitAttr().Get()+1e-6)
            if name.startswith("goal_"):
                authored=joint.GetPrim().GetAttribute("state:linear:physics:position").Get()
                check(name+tool+"_reference_joint_matches_geometry",authored is not None and abs(authored-position)<1e-5)
        for obj,cfg in logic.config["objects"].items():
            if cfg.get("kinematic"):
                check(name+obj+"_participant_kinematic",UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(cfg["prim_path"])).GetKinematicEnabledAttr().Get())
        if logic.config["task_type"]=="table_tennis":
            for target in ("/World/Objects/Ball/Ball","/World/TennisTable/Top"):
                material,_=UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(target)).ComputeBoundMaterial(materialPurpose="physics")
                check(name+target+"_rebound_material",bool(material) and UsdPhysics.MaterialAPI(material.GetPrim()).GetRestitutionAttr().Get()>.8)
    fixtures=logic.read_config("synthetic_evidence.json")["states"]
    for p,state in fixtures.items():
        result=logic.evaluate(state,p)
        check(p+"_synthetic_evaluator_accepts",result["success"])
        check(p+"_synthetic_not_runtime",not result["runtime_completion_verified"])
        check(p+"_other_personas_rejected",all(not logic.evaluate(state,other)["success"] for other in logic.personas if p!=other))
        stripped=copy.deepcopy(state); stripped.pop("_evidence")
        check(p+"_history_required",not logic.evaluate(stripped,p)["success"])
    report={"scope":"OFFLINE composition and synthetic evidence validation only","passed":sum(checks.values()),"checks":checks,"isaac_sim":"NOT_RUN","policy_success":"NOT_EVALUATED"}
    (root/"validation_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(root.name,report["passed"],"offline checks passed")
    return report
