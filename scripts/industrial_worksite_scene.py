"""Reusable, portable construction settings for the Cervo task pairs.

Tasks 83/85 share an unfinished timber-framed room and carpenter; tasks 84/86
share an indoor electrical switchgear room and an arriving, bareheaded worker.
People and background equipment are static scenery, identical across personas.
The task's own objects, articulated fixtures, coordinates and scoring are kept.
"""
from pxr import Gf, Sdf, UsdGeom, UsdShade

from scripts.setup_task_scene import SetupBuilder


class IndustrialWorksiteBuilder(SetupBuilder):
    """Small authoring helpers shared by both industrial backgrounds."""

    def material(self, name, color, roughness=.8, metallic=0):
        material = UsdShade.Material.Define(self.stage, "/World/Looks/" + name)
        shader = UsdShade.Shader.Define(self.stage, str(material.GetPath()) + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material

    def bind(self, shape, material):
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
        return shape

    def segment(self, path, start, end, radius, color):
        start, end = Gf.Vec3d(*start), Gf.Vec3d(*end)
        direction = end - start
        shape = UsdGeom.Capsule.Define(self.stage, path)
        shape.CreateRadiusAttr(radius)
        shape.CreateHeightAttr(direction.GetLength())
        shape.CreateAxisAttr("Z")
        shape.AddTranslateOp().Set((start + end) / 2)
        rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), direction.GetNormalized()).GetQuat()
        shape.AddOrientOp().Set(Gf.Quatf(rotation.GetReal(), Gf.Vec3f(rotation.GetImaginary())))
        return self.finish(shape, color)

    def board(self, path, position, size, *, variant=0, grain=True, collision=False):
        """Sawn timber with a few subtle grain lines, without texture assets."""
        material = self.timber_materials[variant % len(self.timber_materials)]
        shape = self.bind(self.cube(path, position, size, "wood", collision), material)
        if grain:
            x, y, z = position
            width, depth, height = size
            # Grain on the broad, front-facing face of framing timber.
            for i, offset in enumerate((-.24, .18)):
                if height > width:
                    line_pos = (x + width * offset, y - depth / 2 - .0005, z)
                    line_size = (.0012, .0008, height * (.76 - .11 * i))
                else:
                    line_pos = (x, y - depth / 2 - .0005, z + height * offset)
                    line_size = (width * (.80 - .13 * i), .0008, .0012)
                self.bind(self.cube(path + f"Grain{i}", line_pos, line_size, "darkwood"), self.grain_material)
        return shape

    def materials(self):
        self.timber_materials = [
            self.material("TimberHoney", (.58, .40, .23), .93),
            self.material("TimberPale", (.68, .50, .30), .91),
            self.material("TimberWarm", (.62, .43, .25), .93),
        ]
        self.grain_material = self.material("SubtleWoodGrain", (.39, .27, .15), .98)
        self.skin_material = self.material("WorkerSkin", (.58, .38, .25), .85)
        self.concrete_material = self.material("SiteConcrete", (.43, .43, .40), .97)

    def person(self, path, position, *, role, electrician=False):
        """Static person facing the work area at -Y; no extra task bodies."""
        self.xform(path, position)
        self.stage.GetPrimAtPath(path).SetCustomDataByKey("role", role)
        self.stage.GetPrimAtPath(path).SetCustomDataByKey("staticScenery", True)
        shirt = "blue" if electrician else "cream"
        trousers = "metal" if electrician else "blue"
        for side, x, foot_y in (("Left", -.12, -.035), ("Right", .12, .055)):
            self.cube(path + "/" + side + "Boot", (x, foot_y - .025, .065), (.15, .27, .13), "black")
            self.segment(path + "/" + side + "Shin", (x, foot_y, .16), (x, 0, .51), .067, trousers)
            self.segment(path + "/" + side + "Thigh", (x, 0, .51), (x * .78, 0, .91), .083, trousers)
        self.sphere(path + "/Hips", (0, 0, .94), (.34, .23, .23), trousers)
        self.sphere(path + "/Shirt", (0, 0, 1.23), (.43, .28, .49), shirt)
        self.cube(path + "/Belt", (0, -.005, 1.018), (.34, .27, .04), "brown")
        self.cube(path + "/Buckle", (0, -.146, 1.02), (.045, .012, .037), "silver")
        neck = self.cylinder(path + "/Neck", (0, 0, 1.49), .055, .08, "cream")
        head = self.sphere(path + "/Head", (0, -.007, 1.61), (.18, .21, .24), "cream")
        self.bind(neck, self.skin_material)
        self.bind(head, self.skin_material)
        self.bind(self.sphere(path + "/Nose", (0, -.117, 1.61), (.042, .035, .05), "cream"), self.skin_material)
        self.sphere(path + "/ShortHair", (0, .008, 1.698), (.187, .193, .095), "brown")
        for i, x in enumerate((-.041, .041)):
            self.sphere(path + f"/Eye{i}", (x, -.108, 1.635), (.012, .01, .012), "black")
        if electrician:
            # Task 84 starts before PPE collection; the shared worker wears no hat.
            self.stage.GetPrimAtPath(path).SetCustomDataByKey("headwear", "none; arriving before hardhat collection")
            self.cube(path + "/HiVisFront", (0, -.143, 1.25), (.345, .02, .38), "yellow")
            for i, x in enumerate((-.11, .11)):
                self.cube(path + f"/ReflectiveStrip{i}", (x, -.155, 1.27), (.032, .005, .31), "silver")
            self.cube(path + "/ReflectiveBelt", (0, -.156, 1.13), (.348, .005, .032), "silver")
            arms = (
                ("Left", (-.22, 0, 1.40), (-.26, -.08, 1.17), (-.27, -.10, .96)),
                ("Right", (.22, 0, 1.40), (.25, -.13, 1.17), (.15, -.29, 1.10)),
            )
        else:
            self.cube(path + "/Apron", (0, -.151, 1.17), (.33, .025, .40), "brown")
            self.cube(path + "/ApronPocket", (.025, -.171, 1.16), (.18, .02, .14), "darkwood")
            self.cube(path + "/ApronPencil", (-.045, -.184, 1.28), (.012, .012, .15), "yellow")
            arms = (
                ("Left", (-.22, 0, 1.40), (-.29, -.22, 1.17), (-.22, -.41, .98)),
                ("Right", (.22, 0, 1.40), (.26, -.23, 1.14), (.09, -.43, .99)),
            )
        for side, shoulder, elbow, wrist in arms:
            self.segment(path + "/" + side + "Sleeve", shoulder, elbow, .060, shirt)
            self.bind(self.segment(path + "/" + side + "Forearm", elbow, wrist, .043, "cream"), self.skin_material)
            self.bind(self.sphere(path + "/" + side + "Hand", wrist, (.08, .09, .11), "cream"), self.skin_material)


class CarpentryWorksiteBuilder(IndustrialWorksiteBuilder):
    """An unfinished timber stud wall and a woodworker at a rear work stand."""

    def table(self, path, center, width, depth, surface, color="wood", leg_color="metal"):
        """Solid wood bench; the original support surface and footprint are exact."""
        self.xform(path, center)
        self.board(path + "/Top", (0, 0, surface - .04), (width, depth, .08), collision=True)
        for i in range(1, 7):
            self.cube(path + f"/TopLaminateSeam{i}", (0, -depth / 2 + i * depth / 7, surface - .0003),
                      (width - .008, .0012, .0006), "darkwood")
        for i, (x, y) in enumerate(((-width / 2 + .10, -depth / 2 + .10),
                                    (width / 2 - .10, -depth / 2 + .10),
                                    (-width / 2 + .10, depth / 2 - .10),
                                    (width / 2 - .10, depth / 2 - .10))):
            self.board(path + f"/Leg{i}", (x, y, (surface - .08) / 2), (.105, .105, surface - .08),
                       variant=i, collision=True)
            self.cube(path + f"/FootPad{i}", (x, y, .012), (.11, .11, .024), "black")
        for i, y in enumerate((-.5, .5)):
            self.board(path + f"/LongApron{i}", (0, y * (depth - .12), surface - .15),
                       (width - .1, .055, .15), variant=1, collision=True)
            self.board(path + f"/LowerStretcher{i}", (0, y * (depth - .20), .21),
                       (width - .16, .07, .09), variant=2, collision=True)
        for i, x in enumerate((-width / 2 + .1, width / 2 - .1)):
            self.board(path + f"/EndRail{i}", (x, 0, .21), (.07, depth - .2, .09), collision=True)
        self.board(path + "/LowerShelf", (0, 0, .22), (width - .28, depth - .28, .035), grain=False)
        # A side-mounted vice is outside the task tabletop and robot's front approach.
        self.cube(path + "/ViceFixedJaw", (-width / 2 - .018, .20, surface - .09), (.035, .28, .14), "metal")
        self.board(path + "/ViceMovingJaw", (-width / 2 - .072, .20, surface - .09), (.045, .28, .14), grain=False)
        self.cylinder(path + "/ViceScrew", (-width / 2 - .07, .20, surface - .12), .014, .15, "silver", axis="X")
        self.cylinder(path + "/ViceHandle", (-width / 2 - .15, .20, surface - .12), .009, .20, "silver", axis="Z")

    def timber_framing(self):
        # All framing is open: there is no plasterboard, panel, or hidden wall skin.
        path = "/World/Background/RearWall"
        self.stage.RemovePrim(path)
        self.xform(path)
        self.stage.GetPrimAtPath(path).SetCustomDataByKey("construction", "exposed sawn timber studs; no drywall or sheathing")
        for i, z in enumerate((.023, 2.42, 2.465)):
            self.board(path + f"/Plate{i}", (0, 1.56, z), (3.65, .13, .045), variant=i)
        xs = [-1.79 + i * .4475 for i in range(9)]
        for i, x in enumerate(xs):
            self.board(path + f"/Stud{i}", (x, 1.56, 1.22), (.055, .13, 2.35), variant=i)
        for i, (left, right) in enumerate(zip(xs, xs[1:])):
            self.board(path + f"/Blocking{i}", ((left + right) / 2, 1.56, 1.13 + .055 * (i % 2)),
                       (right - left - .055, .13, .045), variant=i + 1)
        side = "/World/Background/SideWall"
        self.xform(side)
        for i, z in enumerate((.023, 2.42, 2.465)):
            self.board(side + f"/Plate{i}", (-1.79, .99, z), (.13, 1.15, .045), variant=i, grain=False)
        for i, y in enumerate((.44, .98)):
            self.board(side + f"/Stud{i}", (-1.79, y, 1.22), (.13, .055, 2.35), variant=i, grain=False)

    def work_in_progress(self):
        path = "/World/Background/CarpenterStation"
        self.xform(path)
        self.person("/World/Background/Carpenter", (1.10, 1.12, 0),
                    role="Static carpenter preparing a timber offcut; not a simulated human policy")
        # Compact support behind the task; all task objects remain in the foreground.
        self.board(path + "/WorkSupport", (1.12, .70, .915), (.76, .34, .055), variant=1)
        for i, x in enumerate((.84, 1.40)):
            self.board(path + f"/Stand{i}", (x, .70, .45), (.065, .065, .90), grain=False)
            self.board(path + f"/StandFoot{i}", (x, .70, .035), (.13, .42, .07), grain=False)
        self.board(path + "/Workpiece", (1.12, .70, .965), (.90, .16, .045), variant=2)
        self.cube(path + "/PlaneBody", (1.18, .69, 1.018), (.21, .073, .059), "metal")
        self.cube(path + "/PlaneBlade", (1.15, .69, 1.05), (.035, .061, .012), "silver")
        self.sphere(path + "/PlaneHandle", (1.24, .69, 1.064), (.045, .046, .045), "darkwood")
        self.cube(path + "/ClampBar", (.82, .74, .92), (.025, .028, .25), "silver")
        self.cube(path + "/ClampJaw", (.82, .70, 1.01), (.065, .15, .025), "red")
        supplies = "/World/Background/Lumber"
        self.xform(supplies)
        for i in range(5):
            self.board(supplies + f"/StackedBoard{i}", (-1.09, 1.05 + (i % 2) * .02, .045 + i * .045),
                       (1.10, .24, .04), variant=i)
        for i in range(3):
            self.board(supplies + f"/Offcut{i}", (-1.50 + i * .17, .87, .04), (.12, .26, .075), variant=i)

    def scene(self, unused):
        self.materials()
        super().scene(unused)
        self.bind(UsdGeom.Cube(self.stage.GetPrimAtPath("/World/Floor")), self.concrete_material)
        self.timber_framing()
        self.work_in_progress()
        if self.config["scene_name"] == "auxiliary_table":
            # Dress the telescoping lift while preserving its joint, travel,
            # tabletop support slab, top height, and wood block placement.
            path = "/World/Furniture/LiftDetails"
            self.xform(path)
            self.cube(path + "/BaseCover", (0, 0, .104), (.56, .46, .008), "blue")
            self.cube(path + "/FootPedal", (.25, -.34, .09), (.15, .16, .035), "black", pitch=12)
            self.cube(path + "/PedalLink", (.25, -.23, .065), (.035, .17, .025), "silver")
            for i, x in enumerate((-.26, .26)):
                self.cube(path + f"/RubberFoot{i}", (x, 0, .015), (.09, .59, .03), "black")
            link = "/World/Fixtures/Height/HeightLink"
            self.bind(UsdGeom.Cube(self.stage.GetPrimAtPath(link + "/Part0")), self.timber_materials[1])
            # Hardwood apron thickens the bench visually below its unchanged
            # 50 mm support slab. Every moving detail follows the existing link.
            for i, y in enumerate((-.23, .23)):
                self.board(link + f"/HardwoodApron{i}", (0, y, -.078), (.65, .04, .07), variant=1)
            for i, x in enumerate((-.30, .30)):
                self.board(link + f"/HardwoodEnd{i}", (x, 0, -.078), (.05, .42, .07), variant=1)
            for i in range(1, 6):
                self.cube(link + f"/LaminateSeam{i}", (-.325 + i * .65 / 6, 0, -.0003),
                          (.001, .49, .0006), "darkwood")
            for i, x in enumerate((-.23, .23)):
                self.cube(path + f"/TelescopicSleeve{i}", (x, 0, .35), (.08, .08, .50), "blue")
                self.cube(link + f"/TelescopicPost{i}", (x, 0, -.27), (.053, .053, .44), "silver")
                self.cube(link + f"/UpperSupport{i}", (x, 0, -.055), (.07, .43, .045), "metal")
            self.cube(link + "/ViceFixedJaw", (-.346, .055, -.07), (.035, .23, .11), "metal")
            self.board(link + "/ViceWoodJaw", (-.402, .055, -.07), (.045, .23, .11), variant=2, grain=False)
            self.cylinder(link + "/ViceScrew", (-.407, .055, -.09), .012, .17, "silver", axis="X")
            self.cylinder(link + "/ViceHandle", (-.49, .055, -.09), .009, .18, "silver", axis="Z")


class ElectricalWorksiteBuilder(IndustrialWorksiteBuilder):
    """Closed switchgear, concrete service room, and worker at the entry."""

    def table(self, path, center, width, depth, surface, color="wood", leg_color="metal"):
        self.xform(path, center)
        # The green service surface is the collision slab itself. An overlay
        # with a coincident top face causes Z-fighting in actual RTX captures.
        self.cube(path + "/Top", (0, 0, surface - .025), (width, depth, .05), "darkgreen", True)
        for i, (x, y) in enumerate(((-width / 2 + .08, -depth / 2 + .08),
                                    (width / 2 - .08, -depth / 2 + .08),
                                    (-width / 2 + .08, depth / 2 - .08),
                                    (width / 2 - .08, depth / 2 - .08))):
            self.cube(path + f"/Leg{i}", (x, y, (surface - .05) / 2), (.055, .055, surface - .05), "metal", True)
            self.cube(path + f"/Foot{i}", (x, y, .015), (.09, .09, .03), "black")
        for i, y in enumerate((-depth / 2 + .08, depth / 2 - .08)):
            self.cube(path + f"/Rail{i}", (0, y, .23), (width - .1, .045, .055), "metal", True)
        self.cube(path + "/Shelf", (0, 0, .21), (width - .20, depth - .20, .03), "grey", True)

    def room(self):
        path = "/World/Background/RearWall"
        self.stage.RemovePrim(path)
        self.xform(path)
        paint = self.material("ElectricalRoomPaint", (.66, .69, .66), .95)
        # A real doorway leaves room for the arriving worker at the right end.
        for name, pos, size in (
            ("Main", (-.56, 1.60, 1.35), (2.68, .08, 2.70)),
            ("DoorRight", (1.80, 1.60, 1.35), (.20, .08, 2.70)),
            ("DoorHeader", (1.25, 1.60, 2.43), (.90, .08, .54)),
        ):
            self.bind(self.cube(path + "/" + name, pos, size, "grey"), paint)
        for i, x in enumerate((.82, 1.68)):
            self.cube(path + f"/DoorJamb{i}", (x, 1.55, 1.07), (.075, .14, 2.14), "metal")
        self.cube(path + "/DoorLintel", (1.25, 1.55, 2.14), (.94, .14, .075), "metal")
        self.cube(path + "/Threshold", (1.25, 1.54, .018), (.89, .18, .036), "silver")
        self.cube(path + "/OpenDoor", (1.89, 1.98, 1.07), (.06, .85, 2.08), "grey")
        self.cube(path + "/DoorWindow", (1.855, 2.07, 1.49), (.012, .35, .36), "glass")
        self.cube(path + "/DoorPushBar", (1.848, 2.04, .95), (.025, .46, .04), "silver")
        self.cube(path + "/Skirting", (-.56, 1.548, .065), (2.68, .02, .13), "metal")
        side = "/World/Background/SideWall"
        self.xform(side)
        self.bind(self.cube(side + "/Concrete", (-1.90, 1.03, 1.35), (.08, 1.22, 2.70), "grey"), paint)
        # Wall-mounted conduit and a high cable tray are architectural decoration.
        for i, z in enumerate((2.22, 2.32)):
            self.cylinder(path + f"/Conduit{i}", (-.58, 1.52, z), .015, 2.63, "silver", axis="X")
        self.cube(path + "/CableTray", (-.62, 1.40, 2.43), (2.50, .18, .07), "silver")
        for i in range(16):
            self.cube(path + f"/TraySlot{i}", (-1.76 + i * .15, 1.304, 2.43), (.07, .004, .035), "metal")

    def switchgear(self):
        path = "/World/Background/Switchgear"
        self.xform(path)
        self.stage.GetPrimAtPath(path).SetCustomDataByKey("role", "Static enclosed indoor switchgear; no electrical simulation")
        enamel = self.material("SwitchgearEnamel", (.39, .48, .49), .43, .15)
        for i, x in enumerate((-1.38, -.70, -.02)):
            cabinet = path + f"/Cabinet{i + 1}"
            self.xform(cabinet, (x, 1.25, 0))
            self.cube(cabinet + "/Plinth", (0, 0, .075), (.65, .56, .15), "metal")
            self.bind(self.cube(cabinet + "/Housing", (0, 0, 1.06), (.65, .56, 1.82), "grey"), enamel)
            for j, z in enumerate((.51, 1.36)):
                self.bind(self.cube(cabinet + f"/Door{j}", (0, -.29, z), (.603, .028, .74 if j == 0 else .90), "grey"), enamel)
                self.cube(cabinet + f"/Handle{j}", (.237, -.32, z), (.025, .03, .15), "black")
                for k, hz in enumerate((z - .26, z + .26)):
                    self.cube(cabinet + f"/Hinge{j}_{k}", (-.288, -.313, hz), (.026, .027, .064), "silver")
            self.cube(cabinet + "/MeterPanel", (-.05, -.312, 1.53), (.32, .024, .30), "metal")
            self.cube(cabinet + "/MeterGlass", (-.05, -.326, 1.59), (.22, .008, .13), "glass")
            for k, xx in enumerate((-.14, -.05, .04)):
                self.cylinder(cabinet + f"/Indicator{k}", (xx, -.338, 1.41), .018, .015,
                              "green" if k == 0 else ("red" if k == 1 else "black"), axis="Y")
            for j in range(5):
                self.cube(cabinet + f"/Vent{j}", (0, -.311, .30 + j * .045), (.35, .014, .009), "metal")
            nameplate = cabinet + "/Nameplate"
            self.xform(nameplate, (0, -.317, 1.83))
            self.cube(nameplate + "/Backing", (0, 0, 0), (.31, .009, .074), "white")
            self.label(nameplate, "LV" + str(i + 1), (.29, .01, .065), "black")
            self.cube(cabinet + "/WarningPlate", (0, -.311, .85), (.13, .012, .13), "yellow")
            self.cube(cabinet + "/WarningMark", (0, -.320, .86), (.012, .004, .057), "black")
            self.cube(cabinet + "/WarningDot", (0, -.320, .817), (.014, .004, .014), "black")
            self.cylinder(cabinet + "/CableDrop", (0, .12, 2.11), .028, .28, "metal")
        # Clearance marking lies behind the task bench, outside scored regions.
        self.cube(path + "/FloorClearanceLine", (-.70, .81, .0015), (2.10, .035, .003), "yellow")
        for i in range(2):
            self.cube(path + f"/FloorReturn{i}", (-1.75 + i * 2.10, 1.02, .0015), (.035, .45, .003), "yellow")

    def scene(self, unused):
        self.materials()
        super().scene(unused)
        floor = UsdGeom.Cube(self.stage.GetPrimAtPath("/World/Floor"))
        self.bind(floor, self.concrete_material)
        self.room()
        self.switchgear()
        # Continue the slab through the open doorway, with the work surface
        # coordinates and original floor elevation left unchanged.
        floor.GetPrim().GetAttribute("xformOp:scale").Set(Gf.Vec3f(4.0, 4.5, .05))
        floor.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(0, .25, -.025))
        path = "/World/Background/Electrician"
        self.person(path, (1.25, 1.16, 0), electrician=True,
                    role="Static arriving electrician before collecting PPE; not a simulated human policy")
        # A carried inspection case reinforces the arrival pose without extra task objects.
        self.cube(path + "/InspectionCase", (-.29, -.11, .74), (.13, .32, .31), "metal")
        self.cube(path + "/CaseHandle", (-.29, -.10, .925), (.075, .16, .025), "black")
        for i, z in enumerate((.65, .82)):
            self.cube(path + f"/CaseBand{i}", (-.363, -.11, z), (.015, .325, .027), "silver")
