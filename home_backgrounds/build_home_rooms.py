"""Build visual-only, warm off-white home backgrounds for the task scenes.

Task 6 uses the separate kitchen builder because its fixed counter needs
material refinishing. Each backdrop is a separate USD layer over the original
scene; its meshes have no colliders.
"""
from pathlib import Path
import math
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
from hd_materials import ASSETS, box_uv_mesh, upgrade_material

HERE = Path(__file__).resolve().parent
TASKS = ("shared_desk", "glass_organization", "lift_table", "travel_packing",
         "coffee_station", "shoe_storage", "laundry_organization", "dining_table",
         "bedside_table", "mug_handover", "living_room")
BACK_WALL_Y = (0.85, 0.90, 0.87, 1.23, 0.73, 1.02, 1.07, 1.03, 1.06, 1.36, 1.36)


class HomeRoom:
    def __init__(self, task, back_y):
        self.task, self.back_y = task, back_y
        self.output = HERE / f"{task}_home.usda"
        self.stage = Usd.Stage.CreateNew(str(self.output))
        self.stage.GetRootLayer().subLayerPaths = [f"../tasks/{task}/scenes/{task}_g1.usda"]
        self.stage.SetDefaultPrim(self.stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(self.stage, "Z")
        UsdGeom.SetStageMetersPerUnit(self.stage, 1)
        UsdGeom.Xform.Define(self.stage, "/World/HomeSet")
        UsdGeom.Xform.Define(self.stage, "/World/HomeLooks")
        self.setup_materials()
        self.room_shell()
        self.furnish()
        self.lights()
        self.stage.GetRootLayer().customLayerData = {
            "purpose": "Visual-only home backdrop; task physics and scene are unchanged.",
            "wall_color": "warm off-white RGB (0.91, 0.90, 0.86)",
            "textures": "Poly Haven CC0; see texture_sources.json",
        }
        self.stage.GetRootLayer().Save()
        self.output.write_text(self.output.read_text().rstrip() + "\n")
        errors = self.stage.GetCompositionErrors()
        if errors:
            raise RuntimeError(f"{task}: {errors}")
        print("BUILT", self.output, flush=True)

    def solid(self, name, color, rough=.6, metal=0):
        mat = UsdShade.Material.Define(self.stage, f"/World/HomeLooks/{name}")
        shader = UsdShade.Shader.Define(self.stage, str(mat.GetPath()) + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    def textured(self, name, filename, rough=.6, brightness=1, emissive=False):
        mat = UsdShade.Material.Define(self.stage, f"/World/HomeLooks/{name}")
        shader = UsdShade.Shader.Define(self.stage, str(mat.GetPath()) + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        reader = UsdShade.Shader.Define(self.stage, str(mat.GetPath()) + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        tex = UsdShade.Shader.Define(self.stage, str(mat.GetPath()) + "/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("textures/" + filename))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(brightness, brightness, brightness, 1))
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        if emissive:
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        if filename in ASSETS:
            upgrade_material(self.stage, str(mat.GetPath()), ASSETS[filename])
        return mat

    def setup_materials(self):
        self.wall = self.solid("WarmOffWhiteWall", (.91, .90, .86), .88)
        self.cream = self.solid("WarmCream", (.86, .82, .73), .7)
        self.ivory = self.solid("Ivory", (.94, .93, .88), .55)
        self.sage = self.solid("Sage", (.37, .47, .38), .65)
        self.sage_dark = self.solid("DeepSage", (.21, .31, .25), .6)
        self.blue = self.solid("DustyBlue", (.40, .51, .59), .72)
        self.clay = self.solid("Terracotta", (.59, .37, .26), .73)
        self.brass = self.solid("Brass", (.67, .49, .24), .3, .75)
        self.ink = self.solid("Ink", (.11, .13, .14), .5)
        self.leaf = self.solid("Leaf", (.20, .44, .24), .7)
        self.floor_mat = self.textured("OakFloor", "wood_floor.jpg", .55, 1.15)
        self.wood = self.textured("OakJoinery", "kitchen_wood.jpg", .53, 1.05)
        self.marble = self.textured("Quartz", "marble_01.jpg", .38, 1.28)
        self.garden = self.textured("GardenView", "symmetrical_garden.jpg", .9, 1.18, True)

    def bind(self, prim, material):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

    def box(self, name, xyz, size, material):
        g = UsdGeom.Cube.Define(self.stage, "/World/HomeSet/" + name)
        g.CreateSizeAttr(1)
        g.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        g.AddScaleOp().Set(Gf.Vec3f(*size))
        self.bind(g.GetPrim(), material)

        if material.GetPrim().GetCustomDataByKey("textureResolution"):
            box_uv_mesh(self.stage, g.GetPrim())

    def cylinder(self, name, xyz, radius, height, material, rotate_x=0):
        g = UsdGeom.Cylinder.Define(self.stage, "/World/HomeSet/" + name)
        g.CreateRadiusAttr(radius)
        g.CreateHeightAttr(height)
        g.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        if rotate_x:
            g.AddRotateXOp().Set(rotate_x)
        self.bind(g.GetPrim(), material)

    def sphere(self, name, xyz, size, material):
        g = UsdGeom.Sphere.Define(self.stage, "/World/HomeSet/" + name)
        g.CreateRadiusAttr(1)
        g.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        g.AddScaleOp().Set(Gf.Vec3f(*size))
        self.bind(g.GetPrim(), material)

    def quad(self, name, points, uv, material):
        m = UsdGeom.Mesh.Define(self.stage, "/World/HomeSet/" + name)
        m.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        m.CreateFaceVertexCountsAttr([4])
        m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        m.CreateDoubleSidedAttr(True)
        UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set([Gf.Vec2f(*p) for p in uv])
        self.bind(m.GetPrim(), material)
        return m

    def vertical(self, name, x0, x1, y, z0, z1, material, repeat=(1, 1)):
        return self.quad(name, [(x0,y,z0),(x1,y,z0),(x1,y,z1),(x0,y,z1)],
                         [(0,0),(repeat[0],0),(repeat[0],repeat[1]),(0,repeat[1])], material)

    def room_shell(self):
        y = self.back_y
        self.quad("OakFloor", [(-3.2,-3.1,.003),(3.2,-3.1,.003),(3.2,1.8,.003),(-3.2,1.8,.003)],
                  [(0,0),(3.8,0),(3.8,3),(0,3)], self.floor_mat)
        # Solid warm off-white wall, with an opening for an outdoor view.
        self.vertical("RearWallLeft", -2.55, .83, y, 0, 2.72, self.wall)
        self.vertical("RearWallRight", 2.10, 2.55, y, 0, 2.72, self.wall)
        self.vertical("BelowWindow", .83, 2.10, y, 0, 1.22, self.wall)
        self.vertical("AboveWindow", .83, 2.10, y, 2.21, 2.72, self.wall)
        self.quad("LeftWall", [(-2.55,-3,0),(-2.55,y,0),(-2.55,y,2.72),(-2.55,-3,2.72)],
                  [(0,0),(3.8,0),(3.8,2.7),(0,2.7)], self.wall)
        self.box("RearBaseboard", (0,y-.036,.07), (5.1,.072,.14), self.ivory)
        self.box("LeftBaseboard", (-2.52,-1,.07), (.065,3.9,.14), self.ivory)
        w = self.vertical("GardenThroughWindow", .86, 2.07, y+.20, 1.25, 2.18, self.garden)
        UsdGeom.PrimvarsAPI(w).GetPrimvar("st").Set([Gf.Vec2f(.31,.27),Gf.Vec2f(.57,.27),Gf.Vec2f(.57,.70),Gf.Vec2f(.31,.70)])
        for label, x in (("Left", .83), ("Right", 2.10)):
            self.box("WindowFrame"+label, (x,y-.08,1.72), (.066,.12,1.05), self.ivory)
        for label, z in (("Bottom",1.22),("Top",2.21)):
            self.box("WindowFrame"+label, (1.465,y-.08,z), (1.34,.12,.066), self.ivory)
        self.box("WindowMullion", (1.465,y-.10,1.72), (.035,.10,.97), self.ivory)
        self.box("WindowCrossbar", (1.465,y-.10,1.72), (1.28,.10,.035), self.ivory)
        self.box("WindowSill", (1.465,y-.14,1.20), (1.42,.23,.045), self.wood)

    def plant(self, name, x, y, z=.16, scale=1):
        self.cylinder(name+"Pot", (x,y,z), .10*scale, .24*scale, self.clay)
        for i,a in enumerate((-.9,-.45,0,.45,.9,1.35,1.8)):
            self.sphere(name+f"Leaf{i}", (x+.10*math.sin(a)*scale,y+.055*math.cos(a)*scale,z+(.16+.08*math.cos(a*1.5))*scale),
                        (.095*scale,.04*scale,.055*scale),self.leaf)

    def picture(self, name, x, y, z, width, height, center_color):
        self.box(name+"Frame", (x,y,z), (width+.045,.045,height+.045), self.wood)
        self.box(name+"Mat", (x,y-.030,z), (width,.007,height), self.ivory)
        self.box(name+"Art", (x,y-.036,z), (width*.75,.003,height*.73), center_color)
        self.box(name+"ArtStripe", (x,y-.040,z-height*.17), (width*.59,.003,height*.06), self.brass)

    def furnish(self):
        y = self.back_y
        if self.task == "shared_desk":
            # Bookcase and wall art turn the desk into a home office.
            self.box("OfficeBookcase", (-2.18,y-.35,1.01), (.54,.57,2.02), self.wood)
            for i,z in enumerate((.45,.94,1.43,1.89)):
                self.box(f"BookcaseShelf{i}", (-2.18,y-.66,z), (.51,.04,.04), self.ivory)
                for j,x in enumerate((-2.34,-2.22,-2.10)):
                    self.box(f"Book{i}_{j}", (x,y-.50,z+.12), (.07,.16,.20), [self.blue,self.sage,self.clay][(i+j)%3])
            self.picture("OfficePrint", -.98,y-.045,1.84,.64,.56,self.blue)
            self.box("OfficeSideboard", (-1.45,y-.40,.34), (1.05,.53,.63), self.wood)
            self.box("OfficeDrawer", (-1.45,y-.70,.43), (.95,.025,.26), self.ivory)
            self.plant("OfficePlant", 2.22,y-.31,.15,1.1)
        elif self.task == "glass_organization":
            # Light kitchen storage around the original glass shelves.
            self.box("KitchenUpper", (-1.58,y-.25,1.88), (1.45,.42,.72), self.sage_dark)
            for i,x in enumerate((-1.94,-1.22)):
                self.box(f"KitchenDoor{i}", (x,y-.48,1.88), (.69,.035,.68), self.sage)
                self.box(f"KitchenPull{i}", (x+.24,y-.51,1.82), (.016,.035,.13), self.brass)
            for i,z in enumerate((1.28,1.55)):
                self.box(f"OpenShelf{i}", (-1.42,y-.34,z), (1.52,.36,.045), self.wood)
            self.box("QuartzSideboard", (-1.54,y-.45,.45), (1.30,.58,.88), self.sage)
            self.box("QuartzSideboardTop", (-1.54,y-.45,.90), (1.36,.63,.045), self.marble)
            self.plant("KitchenPlant", 2.27,y-.28,.13,.85)
        elif self.task == "lift_table":
            # Dining/living corner around the adjustable table.
            self.box("SofaSeat", (-1.62,y-.48,.36), (1.30,.59,.33), self.blue)
            self.box("SofaBack", (-1.62,y-.18,.64), (1.30,.20,.85), self.blue)
            for i,x in enumerate((-2.09,-1.16)):
                self.box(f"SofaArm{i}", (x,y-.48,.47), (.22,.64,.54), self.blue)
            self.box("SofaThrow", (-1.72,y-.80,.57), (.44,.07,.055), self.cream)
            self.picture("DiningPrint", -.78,y-.044,1.82,.58,.57,self.clay)
            self.plant("DiningPlant", 2.25,y-.35,.17,1.15)
        elif self.task == "travel_packing":
            # A bedroom edge and wardrobe set the bag in a real packing context.
            self.box("BedFrame", (-1.65,.51,.25), (1.35,1.28,.38), self.wood)
            self.box("BedMattress", (-1.65,.50,.49), (1.25,1.19,.16), self.ivory)
            self.box("Duvet", (-1.65,.38,.60), (1.25,.80,.06), self.cream)
            self.box("Pillow", (-1.65,.91,.63), (.76,.24,.13), self.ivory)
            self.box("Headboard", (-1.65,1.14,.69), (1.36,.10,1.25), self.sage)
            self.picture("BedroomPrint", -.65,y-.04,1.93,.54,.58,self.clay)
            self.box("Wardrobe", (-2.17,-.56,1.05), (.70,.70,2.10), self.wood)
            self.box("WardrobeDoor", (-2.17,-.94,1.05), (.66,.03,2.01), self.ivory)
            self.box("WardrobePull", (-1.95,-.97,1.05), (.02,.03,.27), self.brass)
            self.plant("BedroomPlant", 2.22,y-.35,.17,1.0)
        elif self.task == "coffee_station":
            # A bright built-in coffee nook with shelves and pale tile.
            self.box("CoffeeSideCabinet", (-1.58,y-.29,1.95), (1.48,.40,.72), self.sage_dark)
            for i,x in enumerate((-1.93,-1.22)):
                self.box(f"CoffeeDoor{i}", (x,y-.52,1.95), (.69,.036,.68), self.sage)
                self.box(f"CoffeePull{i}", (x+.25,y-.55,1.90), (.015,.03,.14), self.brass)
            self.box("CoffeeBacksplash", (-.85,y-.035,1.15), (1.4,.028,.58), self.ivory)
            for i,z in enumerate((1.56,1.84)):
                self.box(f"CoffeeShelf{i}", (-.27,y-.34,z), (.91,.31,.045), self.wood)
                self.cylinder(f"CoffeeShelfCup{i}", (-.56,y-.35,z+.08), .05,.11,self.cream)
            self.box("CoffeeSideboard", (-1.58,y-.38,.41), (1.33,.59,.80), self.sage)
            self.box("CoffeeSideboardTop", (-1.58,y-.38,.83), (1.39,.65,.047), self.marble)
            self.plant("CoffeePlant", 2.28,y-.29,.15,.95)

        elif self.task == "shoe_storage":
            # An entryway: coat hooks, a mirror, and a basket flank the shoe rack.
            self.box("EntryConsole", (-1.62,y-.39,.42), (1.14,.53,.78), self.wood)
            self.box("EntryConsoleTop", (-1.62,y-.39,.83), (1.21,.57,.045), self.marble)
            self.picture("EntryMirror", -1.63,y-.045,1.70,.75,.82,self.blue)
            for i,x in enumerate((-2.06,-1.65,-1.24)):
                self.box(f"CoatHookRail{i}", (x,y-.06,2.36), (.22,.06,.09), self.wood)
                self.sphere(f"CoatHook{i}", (x,y-.12,2.29), (.025,.035,.025), self.brass)
            self.cylinder("UmbrellaBasket", (1.91,y-.43,.28), .17,.56,self.clay)
            self.plant("EntryPlant", 2.27,y-.32,.14,.82)
        elif self.task == "laundry_organization":
            # Stacked appliances and a hamper give the closet a laundry-room context.
            for i,z in enumerate((.51,1.42)):
                self.box(f"WasherBody{i}", (-1.65,y-.44,z), (.92,.67,.86), self.ivory)
                self.cylinder(f"WasherDoorRim{i}", (-1.65,y-.79,z), .26,.035,self.ink,90)
                self.cylinder(f"WasherDoorGlass{i}", (-1.65,y-.81,z), .21,.037,self.blue,90)
                self.box(f"WasherControl{i}", (-1.65,y-.80,z+.34), (.73,.025,.09), self.cream)
            self.box("LaundryHamper", (1.78,y-.47,.36), (.49,.49,.69), self.wood)
            self.box("HamperLid", (1.78,y-.47,.72), (.55,.54,.045), self.cream)
            self.picture("LaundryPrint", -.79,y-.045,2.13,.55,.53,self.sage)
            self.plant("LaundryPlant", 2.30,y-.27,.14,.75)
        elif self.task == "dining_table":
            # A sideboard and dining chairs make the table read as a dining room.
            self.box("DiningSideboard", (-1.62,y-.37,.47), (1.12,.55,.88), self.wood)
            self.box("DiningSideboardTop", (-1.62,y-.37,.93), (1.18,.60,.045), self.marble)
            for i,x in enumerate((-1.92,-1.32)):
                self.box(f"DiningCabinetDoor{i}", (x,y-.67,.50), (.54,.03,.72), self.ivory)
                self.box(f"DiningCabinetPull{i}", (x+.18,y-.69,.55), (.016,.03,.12), self.brass)
            self.picture("DiningArtwork", -1.63,y-.045,1.82,.73,.64,self.clay)
            self.box("DiningChairSeat", (1.48,.22,.46), (.55,.51,.11), self.wood)
            self.box("DiningChairBack", (1.48,.48,.78), (.55,.09,.73), self.sage)
            self.box("DiningChairCushion", (1.48,.22,.525), (.49,.44,.04), self.cream)
            for i,(x,chair_y) in enumerate(((1.24,-.01),(1.72,-.01),
                                            (1.24,.45),(1.72,.45))):
                self.box(f"DiningChairLeg{i}", (x,chair_y,.23), (.065,.065,.46), self.wood)
            self.plant("DiningRoomPlant", 2.30,y-.30,.14,.90)
        elif self.task == "bedside_table":
            # The original bed remains the task furniture; this adds a headboard.
            self.box("BedHeadboard", (-1.03,.87,.88), (1.26,.11,1.13), self.sage)
            self.picture("BedsideArtwork", -1.03,y-.045,1.93,.77,.61,self.blue)
            self.box("BedroomWardrobe", (-2.14,-.29,1.04), (.63,.70,2.08), self.wood)
            self.box("BedroomWardrobeDoor", (-2.14,-.66,1.04), (.59,.03,1.99), self.ivory)
            self.box("BedroomWardrobePull", (-1.95,-.69,1.03), (.018,.03,.25), self.brass)
            self.plant("BedsidePlant", 2.24,y-.34,.15,1.0)
        elif self.task == "mug_handover":
            # A calm dining nook frames the receiver without entering handover space.
            self.box("HandoverSideboard", (-1.67,y-.40,.44), (1.10,.56,.82), self.wood)
            self.box("HandoverTop", (-1.67,y-.40,.87), (1.16,.62,.045), self.marble)
            self.picture("HandoverArtwork", -1.62,y-.045,1.92,.78,.67,self.sage)
            self.box("HandoverShelf", (2.22,y-.30,.73), (.36,.42,.045), self.wood)
            self.plant("HandoverPlant", 2.27,y-.31,.17,.85)
        elif self.task == "living_room":
            # Shelving and a floor lamp surround the original sofa and tables.
            self.box("LivingBookcase", (-2.10,y-.37,1.01), (.59,.61,2.02), self.wood)
            for i,z in enumerate((.45,.90,1.35,1.80)):
                self.box(f"LivingShelf{i}", (-2.10,y-.71,z), (.56,.04,.04), self.ivory)
                self.box(f"LivingBook{i}", (-2.22,y-.53,z+.10), (.08,.18,.18),
                         (self.blue,self.clay,self.sage,self.cream)[i])
            self.picture("LivingPrint", -1.08,y-.045,1.91,.60,.53,self.blue)
            self.cylinder("FloorLampStem", (2.23,y-.46,.79), .022,1.58,self.brass)
            self.cylinder("FloorLampBase", (2.23,y-.46,.055), .19,.11,self.wood)
            self.cylinder("FloorLampShade", (2.23,y-.46,1.61), .20,.25,self.cream)
            self.plant("LivingPlant", 2.29,y-.02,.17,.93)

    def lights(self):
        ambient = UsdLux.DomeLight(self.stage.GetPrimAtPath("/World/Lights/Ambient"))
        ambient.CreateIntensityAttr().Set(420)
        ambient.CreateTextureFileAttr().Set(Sdf.AssetPath("textures/hd/residential_garden_4k.hdr"))
        key = UsdLux.RectLight(self.stage.GetPrimAtPath("/World/Lights/Key"))
        key.CreateIntensityAttr().Set(1150)
        window = UsdLux.RectLight.Define(self.stage, "/World/HomeSet/WindowLight")
        window.CreateIntensityAttr(1350)
        window.CreateWidthAttr(1.15)
        window.CreateHeightAttr(.85)
        window.CreateColorAttr(Gf.Vec3f(.92,.96,1))
        window.AddTranslateOp().Set(Gf.Vec3d(1.46,self.back_y-.06,1.73))
        window.AddRotateXOp().Set(-90)
        fill = UsdLux.RectLight.Define(self.stage, "/World/HomeSet/SoftInteriorFill")
        fill.CreateIntensityAttr(1650)
        fill.CreateWidthAttr(3.4)
        fill.CreateHeightAttr(1.8)
        fill.CreateColorAttr(Gf.Vec3f(1,.94,.87))
        fill.AddTranslateOp().Set(Gf.Vec3d(.1,-1.9,2.24))
        fill.AddRotateXOp().Set(90)

if __name__ == "__main__":
    for task, y in zip(TASKS, BACK_WALL_Y):
        HomeRoom(task, y)
