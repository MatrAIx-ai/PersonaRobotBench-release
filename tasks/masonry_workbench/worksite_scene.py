"""Task 82's compact tiling worksite, authored from portable USD primitives.

The tiled wall and posed worker communicate the work in progress. They are
static scenery, identical for both personas; only the four bench objects are
task bodies. No human motion or tile-installation policy is implied.
"""
import math

from pxr import Gf, Sdf, UsdGeom, UsdShade

from scripts.setup_task_scene import SetupBuilder


class MasonryWorksiteBuilder(SetupBuilder):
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
        """Rounded limb or metal tube between two world/local points."""
        start, end = Gf.Vec3d(*start), Gf.Vec3d(*end)
        direction = end - start
        capsule = UsdGeom.Capsule.Define(self.stage, path)
        capsule.CreateRadiusAttr(radius)
        capsule.CreateHeightAttr(direction.GetLength())
        capsule.CreateAxisAttr("Z")
        capsule.AddTranslateOp().Set((start + end) / 2)
        rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), direction.GetNormalized()).GetQuat()
        capsule.AddOrientOp().Set(Gf.Quatf(rotation.GetReal(), Gf.Vec3f(rotation.GetImaginary())))
        return self.finish(capsule, color)

    def table(self, path, center, width, depth, surface, color="wood", leg_color="metal"):
        """A narrow plywood top on two folding steel trestles."""
        self.xform(path, center)
        self.cube(path + "/Top", (0, 0, surface - .02), (width, depth, .04), color, True)
        for side, x in enumerate((-.43, .43)):
            for leg, sign in enumerate((-1, 1)):
                # Each leg leans out toward its foot; collision remains simple.
                lower, upper = (x, sign * .24, .025), (x, sign * .085, surface - .04)
                direction = Gf.Vec3d(*upper) - Gf.Vec3d(*lower)
                length = direction.GetLength()
                pitch = -math.degrees(math.atan2(direction[1], direction[2]))
                self.cube(path + f"/Trestle{side}Leg{leg}",
                          tuple((lower[i] + upper[i]) / 2 for i in range(3)),
                          (.038, .038, length), "metal", True, pitch=pitch)
                self.cube(path + f"/Foot{side}_{leg}", (x, sign * .24, .015), (.085, .065, .03), "black", True)
            self.cube(path + f"/Crossbar{side}", (x, 0, .30), (.03, .34, .03), "metal", True)
            self.cube(path + f"/TopSupport{side}", (x, 0, surface - .06), (.045, .49, .04), "metal", True)
        for i, x in enumerate((-.56, .56)):
            self.cube(path + f"/EdgeCap{i}", (x, 0, surface - .02), (.02, depth, .038), "darkwood")

    def object_shape(self, path, obj):
        w, d, h = obj["size"]
        if obj["shape"] == "mortar_tray":
            self.box_open_top(path, (0, 0, -h / 2 + .009), (w, d, h - .009), .009, "grey")
            self.cube(path + "/Mortar", (0, 0, -.025), (w - .025, d - .025, .07), "cream")
            for i, x in enumerate((-.085, -.045, -.005, .035, .075)):
                self.cube(path + f"/MortarRidge{i}", (x, 0, .012), (.007, d - .04, .006), "grey")
        elif obj["shape"] == "trowel":
            # The blade's true bottom agrees with the scoring bounding box.
            self.cube(path + "/Blade", (0, 0, -h / 2 + .003), (w, d, .006), "silver", True)
            self.cube(path + "/HandleMount", (0, 0, -.007), (.025, .025, .04), "silver", True)
            self.cylinder(path + "/Grip", (0, 0, h / 2 - .013), .013, w * .60, "orange", True, "X")
        else:
            super().object_shape(path, obj)

    def tiled_wall(self):
        path = "/World/Background/TilingWall"
        self.xform(path)
        concrete = self.material("WarmConcrete", (.46, .43, .38), .95)
        tile = self.material("CeramicIvory", (.78, .76, .67), .27)
        adhesive = self.material("TileAdhesive", (.61, .59, .52), .98)
        wall = UsdGeom.Cube(self.stage.GetPrimAtPath("/World/Background/RearWall"))
        wall.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(0, 1.55, 1.35))
        self.bind(wall, concrete)
        # A slightly irregular edge of installed tiles leaves visible bare wall
        # and combed adhesive where the worker is placing the next tile.
        pitch = .204
        for row in range(7):
            count = 14 if row < 4 else (10 if row < 6 else 6)
            for col in range(count):
                x, z = -1.326 + col * pitch, .122 + row * pitch
                shape = self.cube(path + f"/InstalledTile_{row}_{col}", (x, 1.509, z),
                                  (.20, .014, .20), "cream")
                self.bind(shape, tile)
        patch = self.cube(path + "/FreshAdhesive", (.855, 1.507, 1.15), (.53, .010, .67), "cream")
        self.bind(patch, adhesive)
        for i in range(30):
            ridge = self.cube(path + f"/AdhesiveRidge{i}", (.604 + i * .017, 1.500, 1.15),
                              (.004, .004, .65), "cream")
            self.bind(ridge, adhesive)
        self.cube(path + "/StarterBatten", (0, 1.47, .015), (2.92, .05, .025), "wood")

    def worker(self):
        path = "/World/Background/Tiler"
        self.xform(path, (.92, .93, 0))
        self.stage.GetPrimAtPath(path).SetCustomDataByKey("role", "Static tiler at work; not a simulated human policy")
        self.cube(path + "/LeftBoot", (-.12, .01, .065), (.15, .29, .13), "black")
        self.cube(path + "/RightBoot", (.13, -.07, .065), (.15, .29, .13), "black")
        for side, x, knee_y, ankle_y in (("Left", -.12, .04, .01), ("Right", .13, -.04, -.07)):
            self.segment(path + "/" + side + "Shin", (x, ankle_y, .16), (x, knee_y, .52), .073, "blue")
            self.segment(path + "/" + side + "Thigh", (x, knee_y, .52), (x * .8, .025, .91), .088, "blue")
            self.cube(path + "/" + side + "Kneepad", (x, knee_y + .071, .52), (.115, .045, .13), "black")
        self.sphere(path + "/Hips", (0, .015, .94), (.36, .23, .23), "blue")
        self.sphere(path + "/Shirt", (0, .075, 1.22), (.44, .28, .50), "orange")
        self.cube(path + "/VestBack", (0, -.056, 1.24), (.35, .018, .40), "orange")
        for i, x in enumerate((-.12, .12)):
            self.cube(path + f"/ReflectiveStrip{i}", (x, -.070, 1.26), (.037, .009, .35), "silver")
        self.cube(path + "/ReflectiveBelt", (0, -.072, 1.13), (.355, .012, .038), "silver")
        self.cylinder(path + "/Neck", (0, .085, 1.49), .055, .09, "cream")
        self.sphere(path + "/Head", (0, .10, 1.61), (.18, .21, .24), "cream")
        self.xform(path + "/Hardhat", (0, .10, 1.73))
        super().object_shape(path + "/Hardhat", {"size": [.25, .29, .14], "color": "yellow", "shape": "hardhat"})
        # Two hands hold one tile against the adhesive patch. This is scenery,
        # not a fifth task object and not part of the A/B scoring state.
        for side, shoulder, elbow, wrist in (
            ("Left", (-.23, .08, 1.40), (-.25, .32, 1.19), (-.15, .52, 1.14)),
            ("Right", (.23, .08, 1.40), (.25, .32, 1.23), (.10, .52, 1.17)),
        ):
            self.segment(path + "/" + side + "Sleeve", shoulder, elbow, .062, "orange")
            self.segment(path + "/" + side + "Forearm", elbow, wrist, .047, "cream")
            self.sphere(path + "/" + side + "Glove", wrist, (.09, .095, .12), "grey")
        self.cube(path + "/TileBeingPlaced", (-.04, .561, 1.145), (.20, .014, .20), "cream")

    def supplies(self):
        path = "/World/Background/Supplies"
        self.xform(path)
        self.cylinder(path + "/BucketBase", (-1.03, .82, .0125), .16, .025, "grey")
        self.ring(path + "/Bucket", (-1.03, .82, .1575), .155, .29, "grey", thickness=.012, collision=False)
        self.cylinder(path + "/Mortar", (-1.03, .82, .2025), .144, .012, "cream")
        for i in range(5):
            self.cube(path + f"/SpareTile{i}", (-.82, 1.18, .006 + .012 * i), (.20, .20, .012), "cream")
        for i in range(2):
            self.cube(path + f"/TileCarton{i}", (-1.37, 1.13, .10 + .20 * i), (.38, .29, .20), "wood")
            self.cube(path + f"/PackingTape{i}", (-1.37, .981, .10 + .20 * i), (.07, .004, .20), "cream")

    def scene(self, unused):
        super().scene(unused)
        floor = UsdGeom.Cube(self.stage.GetPrimAtPath("/World/Floor"))
        self.bind(floor, self.material("SiteFloor", (.39, .38, .35), .98))
        self.tiled_wall()
        self.worker()
        self.supplies()
