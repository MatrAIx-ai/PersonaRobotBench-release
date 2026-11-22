"""Author visual room scenery for seven independently maintained task packages.

The context layer contains no physics schemas, task objects or camera overrides.
It is composed by each native task scene, so previews and policy observations
see the same room. Native collisions, joints and task state remain unchanged.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

ROOT = Path(__file__).resolve().parents[1]
CONTEXT_PATH = "/World/TaskContext"
ROOMS = {
    "whiteboard_reset": {
        "id": 14, "theme": "meeting_room", "back_y": 1.9,
        "accent": (.28, .43, .37), "floor": "wood", "trim": (.81, .76, .65),
    },
    "document_camera_setup": {
        "id": 25, "theme": "document_studio", "back_y": 1.545,
        "accent": (.35, .46, .50), "floor": "wood", "trim": (.72, .76, .74),
    },
    "socket_set_preparation": {
        "id": 30, "theme": "tool_workshop", "back_y": 1.545,
        "accent": (.26, .35, .39), "floor": "stone", "trim": (.79, .57, .25),
    },
    "drill_press_setup": {
        "id": 33, "theme": "machining_workshop", "back_y": 1.545,
        "accent": (.30, .38, .35), "floor": "stone", "trim": (.75, .51, .28),
    },
    "inspection_turntable_setup": {
        "id": 34, "theme": "inspection_lab", "back_y": 1.545,
        "accent": (.37, .51, .55), "floor": "stone", "trim": (.75, .82, .80),
    },
    "stamp_press_operation": {
        "id": 51, "theme": "print_workshop", "back_y": 1.75,
        "accent": (.40, .34, .29), "floor": "wood", "trim": (.78, .65, .44),
    },
    "presentation_kit_preparation": {
        "id": 89, "theme": "presentation_workspace", "back_y": 1.545,
        "accent": (.31, .36, .47), "floor": "wood", "trim": (.80, .69, .51),
    },
}


class ContextRoom:
    """Small, texture-light room whose decor stays outside the task workspace."""

    def __init__(self, package_root):
        self.package = Path(package_root).resolve()
        self.config = ROOMS[self.package.name]
        self.output = self.package / "scenes/context_room.usda"
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.)
        UsdGeom.SetStageUpAxis(self.stage, "Z")
        world = UsdGeom.Xform.Define(self.stage, "/World")
        self.stage.SetDefaultPrim(world.GetPrim())
        context = UsdGeom.Xform.Define(self.stage, CONTEXT_PATH)
        context.GetPrim().SetCustomData({
            "scope": "Visual room scenery only; no task actions, collisions or rigid bodies.",
            "theme": self.config["theme"], "task_id": self.config["id"],
        })
        self.stage.GetRootLayer().customLayerData = {
            "generated_by": "scripts/task_context_rooms.py",
            "scope": "Pure visual task context; native physics, task geometry and cameras are inherited unchanged.",
            "task_id": self.config["id"], "theme": self.config["theme"],
        }
        self.materials = {}
        self.material("Plaster", (.83, .82, .76), roughness=.94)
        self.material("Accent", self.config["accent"], roughness=.88)
        self.material("Trim", self.config["trim"], roughness=.65)
        self.material("Ivory", (.86, .85, .79), roughness=.65)
        self.material("Dark", (.075, .09, .10), roughness=.55)
        self.material("Steel", (.35, .39, .41), roughness=.38, metallic=.7)
        self.material("Sage", (.30, .43, .34), roughness=.9)
        self.material("Paper", (.87, .84, .73), roughness=.85)
        self.material("Blue", (.20, .34, .44), roughness=.8)
        self.material("Terracotta", (.51, .27, .17), roughness=.88)
        self.material("Oak", (.70, .59, .44), texture="kitchen_wood.jpg", roughness=.7)
        floor_texture = "wood_floor.jpg" if self.config["floor"] == "wood" else "marble_01.jpg"
        tint = (.72, .69, .62) if self.config["floor"] == "wood" else (.45, .49, .50)
        self.material("Floor", tint, texture=floor_texture, roughness=.88)
        self.material("FrostedGlass", (.66, .78, .81), roughness=.65)

    def material(self, name, color, texture=None, roughness=.65, metallic=0.):
        path = CONTEXT_PATH + "/Looks/" + name
        material = UsdShade.Material.Define(self.stage, path)
        shader = UsdShade.Shader.Define(self.stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        if texture:
            reader = UsdShade.Shader.Define(self.stage, path + "/UV")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            tex = UsdShade.Shader.Define(self.stage, path + "/Texture")
            tex.CreateIdAttr("UsdUVTexture")
            asset = ROOT / "home_backgrounds/textures" / texture
            if not asset.is_file():
                raise FileNotFoundError(asset)
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(os.path.relpath(asset, self.output.parent)))
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*color, 1.))
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
        self.materials[name] = material

    def mesh(self, name, points, faces, material, uv=None):
        mesh = UsdGeom.Mesh.Define(self.stage, CONTEXT_PATH + "/" + name)
        mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
        mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
        mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        if uv is None:
            uv = [(0, 0), (1, 0), (1, 1), (0, 1)] * len(faces)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                               UsdGeom.Tokens.faceVarying).Set(uv)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self.materials[material])
        return mesh

    def box(self, name, center, size, material):
        x, y, z = center
        a, b, c = (value / 2 for value in size)
        points = [(x-a,y-b,z-c),(x+a,y-b,z-c),(x+a,y+b,z-c),(x-a,y+b,z-c),
                  (x-a,y-b,z+c),(x+a,y-b,z+c),(x+a,y+b,z+c),(x-a,y+b,z+c)]
        return self.mesh(name, points, [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)], material)

    def shell(self):
        back = self.config["back_y"]
        # A non-colliding finish sits above the original physical floor. Walls
        # are behind all native fixtures; the foreground remains open to camera.
        self.mesh("Room/FloorFinish", [(-4,-5.5,.003),(4,-5.5,.003),(4,back,.003),(-4,back,.003)],
                  [(0,1,2,3)], "Floor", [(0,0),(4,0),(4,4),(0,4)])
        self.box("Room/RearWall", (0,back+.025,1.65), (8,.05,3.3), "Plaster")
        self.box("Room/LeftWall", (-3.45,(back-5.5)/2,1.65), (.05,back+5.5,3.3), "Plaster")
        self.box("Room/RightWall", (3.7,(back-5.5)/2,1.65), (.05,back+5.5,3.3), "Plaster")
        self.box("Room/RearBaseboard", (0,back-.012,.065), (6.9,.025,.13), "Ivory")
        self.box("Room/AccentBand", (0,back-.034,.38), (6.9,.018,.47), "Accent")
        self.box("Room/Cornice", (0,back-.025,3.08), (6.9,.045,.09), "Ivory")
        # Vertical acoustic strips provide visible room scale without looking
        # like task controls or a second functional board.
        for index in range(9):
            self.box(f"Room/AcousticSlat{index}", (-2.9+index*.095,back-.047,1.67),
                     (.035,.032,1.82), "Oak")
        self.box("Room/FrostedWindowFrame", (2.40,back-.060,1.97), (1.12,.07,1.15), "Ivory")
        self.box("Room/FrostedWindow", (2.40,back-.101,1.97), (.99,.012,1.02), "FrostedGlass")
        for x in (2.23,2.57):
            self.box("Room/WindowMullion"+str(x).replace('.','_'), (x,back-.113,1.97), (.018,.016,1.02), "Ivory")

    def cabinet(self, name, x, width=.72, height=1.12, finish="Oak", drawers=False):
        back = self.config["back_y"]
        y = back - .31
        self.box(name+"/Carcass", (x,y,height/2+.07), (width,.46,height), finish)
        self.box(name+"/Plinth", (x,y,.055), (width-.07,.40,.11), "Dark")
        self.box(name+"/Top", (x,y,height+.10), (width+.035,.49,.045), "Ivory")
        count = 4 if drawers else 2
        for index in range(count):
            if drawers:
                cx, cz, sx, sz = x, .12+(index+.5)*(height-.06)/count, width-.05, (height-.06)/count-.016
            else:
                cx, cz, sx, sz = x+(index-.5)*width/2, height/2+.07, width/2-.018, height-.04
            self.box(f"{name}/Front{index}", (cx,y-.24,cz), (sx,.025,sz), "Accent")
            self.box(f"{name}/Pull{index}", (cx,y-.264,cz+.03), (.16,.024,.014), "Steel")

    def shelf(self, name, x, papers=False):
        back = self.config["back_y"]
        for index, z in enumerate((1.48,1.92,2.36)):
            self.box(f"{name}/Shelf{index}", (x,back-.19,z), (.79,.30,.032), "Oak")
            for side, bracket_x in enumerate((x-.26,x+.26)):
                self.box(f"{name}/Bracket{index}_{side}", (bracket_x,back-.10,z-.065), (.02,.14,.13), "Steel")
            for item in range(3):
                material = ("Paper", "Blue", "Sage")[(item+index)%3]
                if papers:
                    size = (.18,.19,.075+item*.012)
                    center = (x-.24+item*.24,back-.19,z+.019+size[2]/2)
                else:
                    size = (.18,.19,.23+item*.025)
                    center = (x-.24+item*.24,back-.19,z+.019+size[2]/2)
                self.box(f"{name}/Storage{index}_{item}", center, size, material)

    def plant(self, name, x):
        y = self.config["back_y"]-.48
        self.box(name+"/Planter", (x,y,.26), (.28,.28,.48), "Terracotta")
        self.box(name+"/Stem", (x,y,.75), (.022,.022,.60), "Oak")
        for index in range(7):
            leaf = UsdGeom.Sphere.Define(self.stage, CONTEXT_PATH+f"/{name}/Leaf{index}")
            leaf.CreateRadiusAttr(1)
            sign = -1 if index%2 else 1
            leaf.AddTranslateOp().Set(Gf.Vec3d(x+sign*.11,y+(index%3-1)*.07,.63+index*.067))
            leaf.AddScaleOp().Set(Gf.Vec3f(.17,.065,.045))
            UsdShade.MaterialBindingAPI.Apply(leaf.GetPrim()).Bind(self.materials["Sage"])

    def geometric_art(self, name, x, material="Trim"):
        back = self.config["back_y"]
        self.box(name+"/Frame", (x,back-.045,2.07), (.64,.033,.77), "Oak")
        self.box(name+"/Canvas", (x,back-.067,2.07), (.58,.012,.71), "Ivory")
        for index, width in enumerate((.24,.37,.16)):
            self.box(f"{name}/AbstractBar{index}", (x+(index-1)*.035,back-.078,1.90+index*.15),
                     (width,.012,.07), material)

    def furnish(self):
        theme = self.config["theme"]
        if theme == "meeting_room":
            self.cabinet("Meeting/Sideboard", -1.92, 1.0, .86)
            self.geometric_art("Meeting/Art", -.35)
            self.shelf("Meeting/ReferenceShelf", 1.56, papers=False)
            self.plant("Meeting/Plant", -2.73)
        elif theme == "document_studio":
            self.cabinet("Documents/ArchiveCabinet", -1.86, .90, 1.05, drawers=True)
            self.shelf("Documents/PaperShelves", 1.66, papers=True)
            self.geometric_art("Documents/Print", -.32, "Blue")
            self.plant("Documents/Plant", -2.69)
        elif theme in ("tool_workshop", "machining_workshop"):
            self.cabinet("Workshop/PartsCabinet", -1.83, .88, 1.08, "Steel", drawers=True)
            self.cabinet("Workshop/ToolStorage", 1.80, .78, 1.28, "Steel", drawers=True)
            self.shelf("Workshop/StockShelves", -1.82, papers=False)
            self.geometric_art("Workshop/GeometryPrint", -.20, "Trim")
            if theme == "machining_workshop":
                self.box("Workshop/WallRail", (.69,self.config['back_y']-.05,1.77), (.92,.035,.055), "Steel")
                for index in range(5):
                    self.box(f"Workshop/PanelSlat{index}", (.35+index*.17,self.config['back_y']-.045,2.18), (.085,.025,.49), "Accent")
        elif theme == "inspection_lab":
            self.cabinet("Lab/SampleArchive", -1.82, .84, 1.02, "Ivory", drawers=True)
            self.cabinet("Lab/CleanStorage", 1.84, .78, 1.26, "Ivory")
            self.geometric_art("Lab/AbstractPrint", -.15, "Blue")
            self.shelf("Lab/ArchiveShelves", -1.83, papers=False)
        elif theme == "print_workshop":
            self.cabinet("Print/PaperCabinet", -1.69, .95, .99, drawers=True)
            self.shelf("Print/PaperStock", 1.55, papers=True)
            self.geometric_art("Print/GeometricPrint", -.13, "Terracotta")
            self.plant("Print/Plant", -2.65)
        elif theme == "presentation_workspace":
            self.cabinet("Presentation/EquipmentCabinet", -1.85, .90, 1.08)
            self.shelf("Presentation/StorageShelves", 1.72, papers=False)
            self.geometric_art("Presentation/AbstractPrint", -.28, "Blue")
            self.plant("Presentation/Plant", -2.70)

    def lights(self):
        for name, eye, target, intensity, size in [
            ("Softbox", (-1.45,-.6,2.98), (0,.2,.9), 220., (1.7,1.2)),
            ("WindowFill", (2.35,.7,2.65), (0,0,1.), 100., (.9,1.1)),
        ]:
            light = UsdLux.RectLight.Define(self.stage, CONTEXT_PATH+"/Lights/"+name)
            light.CreateIntensityAttr(intensity)
            light.CreateWidthAttr(size[0])
            light.CreateHeightAttr(size[1])
            light.CreateColorAttr(Gf.Vec3f(1.,.96,.88))
            matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0,0,1)).GetInverse()
            light.AddTransformOp().Set(matrix)

    def build(self):
        self.shell()
        self.furnish()
        self.lights()
        self.stage.GetRootLayer().Export(str(self.output))
        return self.output


def ensure_task_context(package_root):
    """Regenerate context and attach it to the native base scene idempotently."""
    package = Path(package_root).resolve()
    if package.name not in ROOMS:
        raise ValueError("No visual context design for " + package.name)
    scene = package / "scenes" / (package.name + ".usda")
    if not scene.is_file():
        raise FileNotFoundError(scene)
    output = ContextRoom(package).build()
    layer = Sdf.Layer.FindOrOpen(str(scene))
    if not layer:
        raise RuntimeError("Cannot read native scene: " + str(scene))
    if "context_room.usda" not in layer.subLayerPaths:
        layer.subLayerPaths.append("context_room.usda")
        layer.Save()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", choices=sorted(ROOMS), help="Default: all seven packages")
    args = parser.parse_args()
    for name in args.task or ROOMS:
        print(ensure_task_context(ROOT / "tasks" / name))


if __name__ == "__main__":
    main()
