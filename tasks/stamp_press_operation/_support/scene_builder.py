"""Build the three contribution scenes without changing original task assets."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from scripts.task_kit_scene import Builder
from .fixtures import (
    PassiveSliderSpec, SpringButtonSpec, build_passive_slider, build_spring_button,
)

REPO = Path(__file__).resolve().parents[3]
ROBOT_ASSET = REPO / "tasks/shared_desk/assets/vendor/Isaac/Robots/Unitree/G1/g1.usd"


class ContributionBuilder(Builder):
    def compose_robot(self):
        """Reference the existing licensed robot, with a task-local fixed anchor."""
        cfg = self.config
        path = self.out / (cfg["scene_name"] + "_g1.usda")
        stage = Usd.Stage.CreateNew(str(path))
        stage.GetRootLayer().subLayerPaths = [cfg["scene_name"] + ".usda"]
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        robot = UsdGeom.Xform.Define(stage, "/World/Robot")
        for name, value in (("left_hand", "ThreeFinger"), ("right_hand", "ThreeFinger"),
                            ("Physics", "PhysX"), ("Sensor", "None"), ("Thor", "None")):
            robot.GetPrim().GetVariantSets().AddVariantSet(name).SetVariantSelection(value)
        robot.GetPrim().GetReferences().AddReference(os.path.relpath(ROBOT_ASSET, path.parent))
        mount = cfg["robot_mount"]
        q = mount["orientation_wxyz"]
        matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
        matrix.SetTranslateOnly(Gf.Vec3d(*mount["position"]))
        robot.MakeMatrixXform().Set(matrix)
        anchor = UsdPhysics.FixedJoint.Define(stage, "/World/Robot/TaskBaseAnchor")
        anchor.CreateBody1Rel().SetTargets(["/World/Robot/pelvis"])
        anchor.CreateLocalPos0Attr(Gf.Vec3f(*mount["position"]))
        anchor.CreateLocalRot0Attr(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
        anchor.CreateLocalPos1Attr(Gf.Vec3f(0.))
        anchor.CreateLocalRot1Attr(Gf.Quatf(1.))
        for prim in Usd.PrimRange(robot.GetPrim()):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
        robot.GetPrim().AddAppliedSchema("PhysxArticulationAPI")
        robot.GetPrim().CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(True)
        home = self.read_config("robot.json")["home_joint_positions_rad"]
        for prim in Usd.PrimRange(robot.GetPrim()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.AddAppliedSchema("PhysxContactReportAPI")
                prim.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.)
            if not prim.IsA(UsdPhysics.RevoluteJoint):
                continue
            target = 0.
            for pattern, value in home.items():
                if re.fullmatch(pattern, prim.GetName()):
                    target = math.degrees(value)
            drive = UsdPhysics.DriveAPI(prim, "angular")
            if drive:
                drive.GetTargetPositionAttr().Set(target)
                tuning = self.read_config("robot.json").get("drive_tuning", {})
                group = "finger" if "hand" in prim.GetName() else "wrist" if "wrist" in prim.GetName() else "body"
                if group in tuning:
                    drive.GetStiffnessAttr().Set(tuning[group]["stiffness"])
                    drive.GetDampingAttr().Set(tuning[group]["damping"])
        stage.GetRootLayer().Save()


def scene(builder):
    cfg = builder.config
    # A real collision-bearing workbench. The robot stands at its near edge.
    builder.table("/World/Workbench", (.10, .03, 0.), 1.12, .66, .80, "darkwood", "metal")
    builder.cube("/World/Mat", (.17, -.035, .804), (.85, .48, .008), "cream", True)
    controls = []
    for raw in cfg["controls"]:
        spec = dict(raw)
        kind = spec.pop("kind")
        if kind == "spring":
            metadata = build_spring_button(builder.stage, SpringButtonSpec(**spec))
        elif kind == "slider":
            metadata = build_passive_slider(builder.stage, PassiveSliderSpec(**spec))
        else:
            raise ValueError("Unknown control kind " + kind)
        metadata["kind"] = kind
        controls.append(metadata)
        x, y, z = spec["position"]
        # Stand is under the mechanism, leaving all front contact surfaces open.
        mount_y = y + .11 if kind == "slider" else y + .05
        mount_depth = .06 if kind == "slider" else .14
        builder.cube(f"/World/Mounts/{spec['name']}", (x, mount_y, (.81+z-.075)/2),
                     (.10, mount_depth, z-.075-.81), "metal", True)
    (builder.root / "config/fixture_metadata.json").write_text(json.dumps(controls, indent=2) + "\n")

    if cfg["scene_name"] == "guided_tile_assistance":
        for i, c in enumerate(cfg["controls"]):
            x, y, z = c["position"]
            builder.cube(f"/World/GoalMarkers/Tile{i+1}", (x, y+.08, z-.056),
                         (.13, .045, .005), "yellow", False)
            for sign in (-1, 1):
                builder.cube(f"/World/Rails/Tile{i+1}_{sign+1}", (x+sign*.066, y+.04, z-.042),
                             (.008, .12, .025), "silver", True)
    elif cfg["scene_name"] == "stamp_press_operation":
        builder.cube("/World/CardBacking", (.20, -.13, .95), (.22, .012, .21), "darkwood", True)
        builder.cube("/World/BlankCard", (.20, -.139, .95), (.18, .004, .15), "white", False)
        # A visible shaft explains how the front platen transmits load.
        builder.cylinder("/World/Controls/press/Cap/Shaft", (0, .033, 0), .014, .065,
                         "silver", False, axis="Y")
    elif cfg["scene_name"] == "portrait_shutter_timing":
        builder.cube("/World/CameraStand", (-.24, .10, .955), (.05, .05, .30), "metal", True)
        builder.cube("/World/CameraBody", (-.24, .10, 1.15), (.18, .10, .12), "black", True)
        builder.cylinder("/World/CameraLens", (-.24, .165, 1.15), .044, .05, "black", False, axis="Y")
        builder.cylinder("/World/CameraGlass", (-.24, .192, 1.15), .034, .003, "blue", False, axis="Y")
        builder.cube("/World/ReadinessLampStand", (-.02, .20, .91), (.045, .045, .20), "metal", True)
        builder.sphere("/World/ReadinessLamp", (-.02, .20, 1.04), (.08, .08, .08), "red", False)
        # Stylized rigid subject, for camera framing only; explicitly no human dynamics.
        builder.cube("/World/Subject/Body", (-.24, 1.30, .78), (.38, .20, .62), "teal", False)
        builder.sphere("/World/Subject/Head", (-.24, 1.30, 1.23), (.24, .22, .28), "cream", False)
        for side in (-1, 1):
            builder.cube(f"/World/Subject/Leg{side+1}", (-.24+side*.095, 1.30, .235),
                         (.14, .17, .47), "metal", False)
            builder.cube(f"/World/Subject/Arm{side+1}", (-.24+side*.23, 1.30, .79),
                         (.07, .14, .48), "teal", False)
            builder.sphere(f"/World/Subject/Eye{side+1}", (-.24+side*.039, 1.196, 1.255),
                           (.020, .013, .025), "black", False)
        builder.cube("/World/Subject/Mouth", (-.24, 1.192, 1.19), (.055, .007, .009), "brown", False)
        builder.camera("/World/Cameras/Portrait", (-.24, .198, 1.15), (-.24, 1.30, 1.12), focal=42)
    builder.camera("/World/Cameras/Detail", (.98, -1.08, 1.39), (.19, -.20, .95), focal=48)


def apply_reference(root, stage, persona):
    """Place fixture caps at a persona's reference travel; preview only, never evidence.

    Travel is applied to the cap body translation and to the prismatic joint state,
    both in the stage's current edit target (the session layer for live viewing, the
    goal layer when building). Spring and slider controls return to zero when physics
    runs without a robot, which is exactly what a directly authored layout shows.
    """
    root = Path(root).resolve()
    goals = json.loads((root / "config/reference_goals.json").read_text()).get(persona, {})
    metadata = json.loads((root / "config/fixture_metadata.json").read_text())
    for fixture in metadata:
        travel = goals.get(fixture["name"], {}).get("joint_position")
        if travel is None:
            continue
        axis = "XYZ".index(fixture["axis"])
        direction = fixture.get("direction", 1)
        position = list(fixture["position"])
        position[axis] += direction * float(travel)
        body = stage.OverridePrim(fixture["body_path"])
        body.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*position))
        joint = stage.OverridePrim(fixture["joint_path"])
        joint.CreateAttribute("state:linear:physics:position", Sdf.ValueTypeNames.Float, custom=False).Set(float(travel))


def build_goal_layers(root, builder):
    """Write goal_<persona>.usda sublayers of the initial scene, as every task package does."""
    cfg = builder.config
    personas = json.loads((root / "config/personas.json").read_text())
    for persona in personas:
        path = builder.out / f"goal_{persona}.usda"
        stage = Usd.Stage.CreateNew(str(path))
        stage.GetRootLayer().subLayerPaths = [cfg["scene_name"] + "_g1.usda"]
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        stage.GetRootLayer().customLayerData = {
            "preview_only": True, "persona": persona, "task_id": cfg["task_id"],
            "note": "Directly authored reference layout of the fixtures; not an executed robot policy. "
                    "Success is scored from the recorded trajectory, so this layout alone never establishes success."}
        apply_reference(root, stage, persona)
        stage.GetRootLayer().Save()


def build_task(root):
    root = Path(root).resolve()
    builder = ContributionBuilder(root)
    builder.build_environment(scene)
    builder.compose_robot()
    stage_path = builder.out / (builder.config["scene_name"] + "_g1.usda")
    stage = Usd.Stage.Open(str(stage_path))
    errors = [str(e) for e in stage.GetCompositionErrors()]
    if errors:
        raise RuntimeError("USD composition errors: " + "; ".join(errors))
    build_goal_layers(root, builder)
    for persona in json.loads((root / "config/personas.json").read_text()):
        goal = Usd.Stage.Open(str(builder.out / f"goal_{persona}.usda"))
        errors = [str(e) for e in goal.GetCompositionErrors()]
        if errors:
            raise RuntimeError(f"goal_{persona} composition errors: " + "; ".join(errors))
    print("Built", stage_path, "and goal layers")
