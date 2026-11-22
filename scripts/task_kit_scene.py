"""USD authoring helpers shared by tasks 46-65 (primitive geometry, joints, G1, goals)."""
import json
import math
import os
import re
from pathlib import Path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from scripts.task_kit import AXES, quat_axis_angle, quat_multiply

PALETTE = {"wood": (0.62, 0.43, 0.27), "white": (0.9, 0.9, 0.86), "metal": (0.18, 0.22, 0.25),
           "black": (0.055, 0.065, 0.075), "teal": (0.10, 0.58, 0.56), "blue": (0.14, 0.34, 0.72),
           "orange": (0.85, 0.38, 0.12), "brown": (0.25, 0.11, 0.045), "silver": (0.65, 0.70, 0.73),
           "floor": (0.72, 0.76, 0.79), "glass": (0.68, 0.81, 0.86), "green": (0.22, 0.55, 0.25),
           "darkgreen": (0.10, 0.32, 0.14), "red": (0.72, 0.12, 0.10), "yellow": (0.92, 0.78, 0.18),
           "cream": (0.93, 0.88, 0.76), "terracotta": (0.72, 0.36, 0.22), "grey": (0.45, 0.47, 0.5),
           "darkwood": (0.36, 0.22, 0.12), "purple": (0.42, 0.22, 0.55), "pink": (0.9, 0.55, 0.65)}

class Builder:
    """Holds the stage and the task configuration while a scene is authored."""
    def __init__(self, root):
        self.root = Path(root)
        self.out = self.root/"scenes"
        self.config = self.read_config("task.json")
        self.stage = None

    def read_config(self, name):
        return json.loads((self.root/"config"/name).read_text())

    # --- primitives ---------------------------------------------------------------
    def xform(self, path, pos=(0, 0, 0), orientation=(1, 0, 0, 0)):
        obj = UsdGeom.Xform.Define(self.stage, path)
        obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
        obj.AddOrientOp().Set(Gf.Quatf(orientation[0], Gf.Vec3f(*orientation[1:])))
        return obj

    def finish(self, shape, color, collision=False):
        prim = shape.GetPrim()
        shape.CreateDisplayColorAttr([Gf.Vec3f(*PALETTE[color])])
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(self.stage.GetPrimAtPath(f"/World/Looks/{color}")))
        if collision:
            UsdPhysics.CollisionAPI.Apply(prim)
            prim.AddAppliedSchema("PhysxCollisionAPI")
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.002)
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
            UsdShade.MaterialBindingAPI(prim).Bind(UsdShade.Material(self.stage.GetPrimAtPath("/World/Looks/Contact")), materialPurpose="physics")
        return shape

    def cube(self, path, pos, size, color, collision=False, yaw=0, pitch=0):
        obj = UsdGeom.Cube.Define(self.stage, path)
        obj.CreateSizeAttr(1)
        obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if yaw:
            obj.AddRotateZOp().Set(yaw)
        if pitch:
            obj.AddRotateXOp().Set(pitch)
        obj.AddScaleOp().Set(Gf.Vec3f(*size))
        return self.finish(obj, color, collision)

    def cylinder(self, path, pos, radius, height, color, collision=False, axis="Z"):
        obj = UsdGeom.Cylinder.Define(self.stage, path)
        obj.CreateRadiusAttr(radius)
        obj.CreateHeightAttr(height)
        obj.CreateAxisAttr(axis)
        obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
        return self.finish(obj, color, collision)

    def cone(self, path, pos, radius, height, color, collision=False, axis="Z"):
        obj = UsdGeom.Cone.Define(self.stage, path)
        obj.CreateRadiusAttr(radius)
        obj.CreateHeightAttr(height)
        obj.CreateAxisAttr(axis)
        obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
        return self.finish(obj, color, collision)

    def sphere(self, path, pos, size, color, collision=False):
        obj = UsdGeom.Sphere.Define(self.stage, path)
        obj.CreateRadiusAttr(1)
        obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
        obj.AddScaleOp().Set(Gf.Vec3f(*(v/2 for v in size)))
        return self.finish(obj, color, collision)

    def rigid(self, path, position, mass, orientation=(1, 0, 0, 0)):
        body = self.xform(path, position, orientation)
        prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        prim.AddAppliedSchema("PhysxRigidBodyAPI")
        prim.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
        prim.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)
        prim.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(0.5)
        prim.CreateAttribute("physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float).Set(0.1)
        return body

    def table(self, path, center, width, depth, surface, color="wood", leg_color="metal"):
        self.xform(path, center)
        self.cube(path+"/Top", (0, 0, surface-0.025), (width, depth, 0.05), color, True)
        for i, (x, y) in enumerate(((-width/2+.07, -depth/2+.07), (width/2-.07, -depth/2+.07),
                                    (-width/2+.07, depth/2-.07), (width/2-.07, depth/2-.07))):
            self.cube(path+f"/Leg{i}", (x, y, (surface-.05)/2), (.055, .055, surface-.05), leg_color, True)

    def box_open_top(self, path, center, size, wall, color, collision=True, bottom=True):
        """Open-top container; ``center`` is the centre of the floor slab's top face."""
        w, d, h = size
        cx, cy, cz = center
        if bottom:
            self.cube(path+"/Bottom", (cx, cy, cz-wall/2), (w, d, wall), color, collision)
        for key, x in (("Left", cx-w/2+wall/2), ("Right", cx+w/2-wall/2)):
            self.cube(path+"/"+key, (x, cy, cz+h/2), (wall, d, h), color, collision)
        for key, y in (("Front", cy-d/2+wall/2), ("Back", cy+d/2-wall/2)):
            self.cube(path+"/"+key, (cx, y, cz+h/2), (w-2*wall, wall, h), color, collision)

    def ring(self, path, center, radius, height, color, segments=24, thickness=0.006, collision=True):
        cx, cy, cz = center
        for i in range(segments):
            a = 2*math.pi*i/segments
            self.cube(path+f"/Wall{i}", (cx+radius*math.cos(a), cy+radius*math.sin(a), cz),
                      (thickness, 2*math.pi*radius/segments*1.05, height), color, collision, math.degrees(a))

    # --- fixtures with joints -----------------------------------------------------------
    def fixture_link(self, name):
        """Create the moving link of a furniture joint from config['fixtures'][name].

        The link prim's origin is the hinge pivot (revolute) or the closed position (prismatic).
        Geometry under the link must therefore be authored relative to that origin.
        """
        fixture = self.config["fixtures"][name]
        q = quat_axis_angle(fixture["axis"], math.radians(fixture["initial"])) if fixture["type"] == "revolute" else (1, 0, 0, 0)
        p0 = list(fixture["link_initial_position"])
        if fixture["type"] == "prismatic":
            p0 = [p0[i]+AXES[fixture["axis"]][i]*fixture["initial"] for i in range(3)]
        link = self.rigid(fixture["link_path"], p0, fixture.get("mass", 1.0), q)
        root = self.stage.GetPrimAtPath(fixture["prim_path"])
        if not root.HasAPI(UsdPhysics.ArticulationRootAPI):
            UsdPhysics.ArticulationRootAPI.Apply(root)
            root.AddAppliedSchema("PhysxArticulationAPI")
            root.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
        if fixture["type"] == "revolute":
            joint = UsdPhysics.RevoluteJoint.Define(self.stage, fixture["joint_path"])
            lo, hi = fixture["limits"]
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        else:
            joint = UsdPhysics.PrismaticJoint.Define(self.stage, fixture["joint_path"])
            lo, hi = fixture["limits"]
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
        joint.CreateBody1Rel().SetTargets([fixture["link_path"]])
        joint.CreateAxisAttr(fixture["axis"])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*fixture["link_initial_position"]))
        joint.CreateLocalRot0Attr(Gf.Quatf(1))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1))
        joint.CreateLowerLimitAttr(lo)
        joint.CreateUpperLimitAttr(hi)
        # Passive joints: friction plus light damping keep doors, lids and knobs where the robot leaves them.
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(fixture.get("damping", 2.0))
        drive.CreateMaxForceAttr(1000.0)
        joint.GetPrim().AddAppliedSchema("PhysxJointAPI")
        joint.GetPrim().CreateAttribute("physxJoint:jointFriction", Sdf.ValueTypeNames.Float).Set(fixture.get("friction", 1.0))
        # The link's mesh colliders sit inside the furniture's mesh (knob in its housing, drawer in its cavity):
        # ignore contacts between the two; the joint limits and friction define the motion.
        UsdPhysics.FilteredPairsAPI.Apply(link.GetPrim()).CreateFilteredPairsRel().AddTarget(fixture["prim_path"])
        joint.GetPrim().AddAppliedSchema("PhysicsJointStateAPI:"+("angular" if fixture["type"] == "revolute" else "linear"))
        key = "angular" if fixture["type"] == "revolute" else "linear"
        joint.GetPrim().CreateAttribute(f"state:{key}:physics:position", Sdf.ValueTypeNames.Float, custom=False).Set(float(fixture["initial"]))
        joint.GetPrim().CreateAttribute(f"state:{key}:physics:velocity", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
        return link

    def object_articulation(self, name):
        """Movable object with its own hinged links (laptop lid), in the garment ``fold_joints`` format."""
        cfg = self.config["objects"][name]
        # Base and hinged links are siblings under a placement Xform (no nested rigid bodies).
        self.xform(cfg["placement_path"], cfg["initial_position"], cfg.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        base = self.rigid(cfg["prim_path"], (0, 0, 0), cfg["mass"]*.6)
        UsdPhysics.ArticulationRootAPI.Apply(base.GetPrim())
        links = {}
        for key, joint_cfg in cfg["fold_joints"].items():
            link = self.rigid(joint_cfg["link_path"], joint_cfg["hinge"], cfg["mass"]*.4/len(cfg["fold_joints"]))
            joint = UsdPhysics.RevoluteJoint.Define(self.stage, cfg["prim_path"]+"/Joints/"+key)
            joint.CreateBody0Rel().SetTargets([base.GetPath()])
            joint.CreateBody1Rel().SetTargets([link.GetPath()])
            joint.CreateAxisAttr(joint_cfg["axis"])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*joint_cfg["hinge"]))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            joint.CreateLocalRot0Attr(Gf.Quatf(1))
            joint.CreateLocalRot1Attr(Gf.Quatf(1))
            joint.CreateLowerLimitAttr(joint_cfg["limits_deg"][0])
            joint.CreateUpperLimitAttr(joint_cfg["limits_deg"][1])
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(0.0)
            drive.CreateDampingAttr(joint_cfg.get("damping", 0.5))
            drive.CreateMaxForceAttr(200.0)
            joint.GetPrim().AddAppliedSchema("PhysxJointAPI")
            joint.GetPrim().CreateAttribute("physxJoint:jointFriction", Sdf.ValueTypeNames.Float).Set(joint_cfg.get("friction", 2.0))
            links[key] = link
        return base, links

    # --- stage assembly -----------------------------------------------------------------
    def camera(self, path, eye, target, up=(0, 0, 1), focal=35):
        cam = UsdGeom.Camera.Define(self.stage, path)
        cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up)).GetInverse())
        cam.CreateFocalLengthAttr(focal)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.01, 100))

    def build_environment(self, scene):
        cfg = self.config
        self.out.mkdir(exist_ok=True)
        stage = self.stage = Usd.Stage.CreateNew(str(self.out/(cfg["scene_name"]+".usda")))
        world = self.xform("/World")
        stage.SetDefaultPrim(world.GetPrim())
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        stage.SetTimeCodesPerSecond(120)
        stage.GetRootLayer().customLayerData = {"task_id": cfg["task_id"], "instruction": cfg["instruction"],
            "initial_state": "Identical for both personas; preferences supplied by the task adapter."}
        self.xform("/World/Looks")
        for name, color in PALETTE.items():
            mat = UsdShade.Material.Define(stage, "/World/Looks/"+name)
            shader = UsdShade.Shader.Define(stage, str(mat.GetPath())+"/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.4)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        mat = UsdShade.Material.Define(stage, "/World/Looks/Contact")
        physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        physics.CreateStaticFrictionAttr(.8)
        physics.CreateDynamicFrictionAttr(.65)
        physics.CreateRestitutionAttr(0)
        scene_prim = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene_prim.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene_prim.CreateGravityMagnitudeAttr(9.81)
        scene_prim.GetPrim().AddAppliedSchema("PhysxSceneAPI")
        scene_prim.GetPrim().CreateAttribute("physxScene:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
        scene_prim.GetPrim().CreateAttribute("physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool).Set(False)
        floor = cfg.get("floor", {})
        fx, fy = floor.get("center_xy", (0, 0))
        self.cube("/World/Floor", (fx, fy, -.025), (*floor.get("size_xy", (4, 4)), .05), "floor", True)
        self.xform("/World/Objects")
        scene(self)
        self.apply_realism()
        dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Ambient")
        dome.CreateIntensityAttr(650)
        light = UsdLux.RectLight.Define(stage, "/World/Lights/Key")
        light.CreateIntensityAttr(1800)
        light.CreateWidthAttr(2)
        light.CreateHeightAttr(2)
        light.AddTranslateOp().Set(Gf.Vec3d(.3, -.5, 2.7))
        cam = cfg["preview_camera"]
        self.camera("/World/Cameras/Overview", cam["position"], cam["target"], focal=cam.get("focal_length_mm", 26))
        top = cfg.get("topdown_camera", {})
        tx, ty = top.get("center_xy", (0, 0))
        self.camera("/World/Cameras/TopDown", (tx, ty, top.get("height_m", 3.2)), (tx, ty, .6), (0, 1, 0))
        stage.GetRootLayer().Save()

    def apply_realism(self):
        """Swap primitive visuals for generated meshes listed in assets/realism.json (written with the assets).

        The primitive shapes that authored each item's box are removed and the generated asset (textured mesh
        plus CoACD convex-decomposition colliders of that same mesh) is referenced in their place, so collision
        and appearance come from one model. Walls and other excluded children are kept.
        """
        realism = self.root/"assets"/"realism.json"
        if not realism.exists() or os.environ.get("PRB_PRIMITIVES_ONLY"):
            return
        stage = self.stage
        for item in json.loads(realism.read_text())["items"]:
            prim = stage.GetPrimAtPath(item["prim"])
            if not prim:
                raise RuntimeError("realism target missing: "+item["prim"])
            exclude = set(item.get("exclude", []))|{"Joints"}
            include = set(item.get("include", []))
            for child in list(prim.GetChildren()):
                if child.GetName() in exclude or child.GetName().startswith("Model"):
                    continue
                if include and child.GetName() not in include:
                    continue
                if child.IsA(UsdGeom.Xform) and child.HasAPI(UsdPhysics.RigidBodyAPI):
                    continue  # joint links are separate realism items
                if child.IsA(UsdPhysics.Joint):
                    continue  # furniture joints (hinges, slides, knob axes) stay
                stage.RemovePrim(child.GetPath())  # the textured mesh carries its own convex-decomposition colliders
            model = UsdGeom.Xform.Define(stage, item["prim"]+"/Model"+item.get("suffix", ""))
            model.AddTranslateOp().Set(Gf.Vec3d(*item["translate"]))
            if item.get("yaw_deg"):
                model.AddRotateZOp().Set(float(item["yaw_deg"]))
            model.GetPrim().GetReferences().AddReference(item["asset"])

    def compose_robot(self):
        cfg = self.config
        stage = Usd.Stage.CreateNew(str(self.out/(cfg["scene_name"]+"_g1.usda")))
        stage.GetRootLayer().subLayerPaths = [cfg["scene_name"]+".usda"]
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        robot = UsdGeom.Xform.Define(stage, "/World/Robot")
        for name, value in (("left_hand", "ThreeFinger"), ("right_hand", "ThreeFinger"), ("Physics", "PhysX"), ("Sensor", "None"), ("Thor", "None")):
            robot.GetPrim().GetVariantSets().AddVariantSet(name).SetVariantSelection(value)
        robot.GetPrim().GetReferences().AddReference(cfg.get("robot_asset", "../assets/vendor/Isaac/Robots/Unitree/G1/g1.usd"))
        mount = cfg["robot_mount"]
        q = mount["orientation_wxyz"]
        matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
        matrix.SetTranslateOnly(Gf.Vec3d(*mount["position"]))
        robot.MakeMatrixXform().Set(matrix)
        anchor = UsdPhysics.FixedJoint.Define(stage, "/World/Robot/TaskBaseAnchor")
        anchor.CreateBody1Rel().SetTargets(["/World/Robot/pelvis"])
        anchor.CreateLocalPos0Attr(Gf.Vec3f(*mount["position"]))
        anchor.CreateLocalRot0Attr(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
        anchor.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        anchor.CreateLocalRot1Attr(Gf.Quatf(1))
        for prim in Usd.PrimRange(robot.GetPrim()):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
        if not cfg.get("fixed_base", True):
            anchor.GetPrim().SetActive(False)
            UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/World/Robot/pelvis"))
        home = self.read_config("robot.json")["home_joint_positions_rad"]
        for prim in Usd.PrimRange(robot.GetPrim()):
            if not prim.IsA(UsdPhysics.RevoluteJoint):
                continue
            target = 0.0
            for pattern, value in home.items():
                if re.fullmatch(pattern, prim.GetName()):
                    target = math.degrees(value)
            drive = UsdPhysics.DriveAPI(prim, "angular")
            if drive:
                drive.GetTargetPositionAttr().Set(target)
        stage.GetRootLayer().Save()

    def apply_reference(self, stage, persona):
        cfg = self.config
        for name, target in self.read_config("reference_goals.json")[persona].items():
            if name in cfg["objects"]:
                obj = cfg["objects"][name]
                prim = stage.OverridePrim(obj.get("placement_path", obj["prim_path"]))
                prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*target["position"]))
                q = target["orientation_wxyz"]
                prim.GetAttribute("xformOp:orient").Set(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
                for key, angle in target.get("fold_angles_rad", {}).items():
                    joint_cfg = obj["fold_joints"][key]
                    qa = quat_axis_angle(joint_cfg["axis"], angle)
                    stage.OverridePrim(joint_cfg["link_path"]).GetAttribute("xformOp:orient").Set(Gf.Quatf(qa[0], Gf.Vec3f(*qa[1:])))
                    joint = stage.OverridePrim(obj["prim_path"]+"/Joints/"+key)
                    joint.AddAppliedSchema("PhysicsJointStateAPI:angular")
                    joint.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float, custom=False).Set(math.degrees(angle))
                    joint.CreateAttribute("state:angular:physics:velocity", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
            else:
                fixture = cfg["fixtures"][name]
                value = float(target["joint_position"])
                link = stage.OverridePrim(fixture["link_path"])
                joint = stage.OverridePrim(fixture["joint_path"])
                if fixture["type"] == "revolute":
                    q = quat_axis_angle(fixture["axis"], value)
                    link.GetAttribute("xformOp:orient").Set(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
                    joint.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float, custom=False).Set(math.degrees(value))
                    joint.CreateAttribute("state:angular:physics:velocity", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
                else:
                    axis = AXES[fixture["axis"]]
                    p0 = fixture["link_initial_position"]
                    link.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*[p0[i]+axis[i]*value for i in range(3)]))
                    joint.CreateAttribute("state:linear:physics:position", Sdf.ValueTypeNames.Float, custom=False).Set(value)
                    joint.CreateAttribute("state:linear:physics:velocity", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)

    def build(self, scene):
        cfg = self.config
        self.build_environment(scene)
        self.compose_robot()
        for persona in self.read_config("personas.json"):
            stage = Usd.Stage.CreateNew(str(self.out/("goal_"+persona+".usda")))
            stage.GetRootLayer().subLayerPaths = [cfg["scene_name"]+"_g1.usda"]
            stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
            UsdGeom.SetStageUpAxis(stage, "Z")
            UsdGeom.SetStageMetersPerUnit(stage, 1)
            stage.GetRootLayer().customLayerData = {"preview_only": True, "persona": persona,
                "note": "Directly authored example arrangement; not an executed robot policy."}
            self.apply_reference(stage, persona)
            stage.GetRootLayer().Save()
        # Document tasks share a view fitted to the robot and every persona's
        # geometry. Historical task packages keep their existing authored views.
        from scripts.document_task_cameras import fit_document_task_cameras
        fit_document_task_cameras(self.root, environment_stage=self.stage)
        print("Built", cfg["title"], "in", self.out)
