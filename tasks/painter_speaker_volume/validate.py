"""Offline USD/contract checks; these do not establish robot execution."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parent
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from pxr import Usd, UsdGeom, UsdPhysics
from painter_speaker_volume.task_logic import CONFIG, PERSONAS, evaluate_state, initial_state, reference_state
from scripts.task_registry import resolve_task


def validate():
    checks={}
    for filename in ("painter_speaker_volume.usda","painter_speaker_volume_g1.usda","goal_A.usda","goal_B.usda"):
        stage=Usd.Stage.Open(str(ROOT/"scenes"/filename))
        checks[filename+":composition"]=bool(stage) and not stage.GetCompositionErrors()
        checks[filename+":meters_z_up"]=UsdGeom.GetStageMetersPerUnit(stage)==1 and UsdGeom.GetStageUpAxis(stage)=="Z"
        if filename.startswith("goal_"):
            checks[filename+":preview_only"]=stage.GetRootLayer().customLayerData.get("preview_only") is True
    stage=Usd.Stage.Open(str(ROOT/"scenes/painter_speaker_volume_g1.usda"))
    checks["43_native_G1_revolute_joints"]=sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")))==43
    speaker=stage.GetPrimAtPath("/World/Speaker/Body")
    checks["speaker_free_dynamic_body"]=speaker.HasAPI(UsdPhysics.RigidBodyAPI) and not UsdPhysics.RigidBodyAPI(speaker).GetKinematicEnabledAttr().Get()
    checks["speaker_mass_18kg"]=UsdPhysics.MassAPI(speaker).GetMassAttr().Get()==18
    joints=[UsdPhysics.Joint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint) and not str(p.GetPath()).startswith("/World/Robot")]
    checks["only_two_speaker_joints"]=len(joints)==2
    metadata=json.loads((ROOT/"config/fixture_metadata.json").read_text())
    for f in metadata:
        name=f["name"];joint=UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(f["joint_path"]))
        checks[name+":attached_to_speaker"]=list(map(str,joint.GetBody0Rel().GetTargets()))==[str(speaker.GetPath())]
        checks[name+":cap_body"]=list(map(str,joint.GetBody1Rel().GetTargets()))==[f["body_path"]]
        checks[name+":passive_spring"]=UsdPhysics.DriveAPI(joint,"linear").GetTargetPositionAttr().Get()==0
        checks[name+":40mm_hard_stop"]=abs(joint.GetUpperLimitAttr().Get()-.04)<1e-7
        # Standalone usd-core does not register NVIDIA's schema classes; inspect
        # the authored API token rather than asking its local schema registry.
        cap=stage.GetPrimAtPath(f["body_path"])
        checks[name+":native_contact_reporting"]=("PhysxContactReportAPI" in cap.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
            and cap.GetAttribute("physxContactReport:threshold").Get()==0.)
        checks[name+":sleeves_move_with_cabinet"]=all(stage.GetPrimAtPath(f"/World/Speaker/Body/{name}_Sleeve_{axis}_{sign}") for axis in (0,2) for sign in ("P","M"))
    checks["initial_volume_50"]=CONFIG["initial_volume_percent"]==50
    checks["twenty_percentage_point_step"]=CONFIG["step_percent"]==20
    checks["persona_targets"]=PERSONAS["A"]["target_volume_percent"]==30 and PERSONAS["B"]["target_volume_percent"]==70
    checks["registry_87"]=resolve_task(87)=="painter_speaker_volume"
    for persona in PERSONAS:
        checks[persona+":initial_not_success"]=not evaluate_state(initial_state(),persona)["success"]
        checks[persona+":reference_not_execution"]=not evaluate_state(reference_state(persona),persona)["success"]
    for camera in ("Overview","Detail","TopDown"):
        checks[camera+":camera"]=stage.GetPrimAtPath("/World/Cameras/"+camera).IsA(UsdGeom.Camera)
    return {"scope":"Offline composition and task contract only; no physical execution claim",
            "passed":sum(checks.values()),"failed":sum(not x for x in checks.values()),"checks":checks}


if __name__=="__main__":
    result=validate()
    (ROOT/"validation_report.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    sys.exit(bool(result["failed"]))
