#!/usr/bin/env python3
"""Build the shared café stage without changing any source task package.

Run from the repository root with ``bash scripts/usd_python.sh scene_sets/cafe/build.py``.
USD is the only scene-building dependency. Pillow is used once to regenerate
the checked-in, high-resolution café signage; existing signage can be reused.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEXTURES = ROOT / "home_backgrounds/textures/hd"


def signage():
    """Typography is authored graphics, not task state or success evidence."""
    from PIL import Image, ImageDraw, ImageFont

    out = HERE / "assets"
    out.mkdir(parents=True, exist_ok=True)
    fonts = Path("/usr/share/fonts/truetype/dejavu")

    def font(size, serif=False, bold=False):
        name = "DejaVuSerif" if serif else "DejaVuSans"
        name += "-Bold" if bold else ""
        path = fonts / (name + ".ttf")
        return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size=size)

    def center(draw, text, y, face, fill, width=2048):
        bounds = draw.textbbox((0, 0), text, font=face)
        draw.text(((width - bounds[2] + bounds[0]) / 2, y), text, font=face, fill=fill)

    im = Image.new("RGB", (2048, 1024), "#183b33")
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((32, 32, 2016, 992), 20, outline="#bca26b", width=4)
    center(d, "P E R S O N A", 145, font(140, serif=True), "#efe8d6")
    center(d, "C A F É", 365, font(165, serif=True), "#efe8d6")
    d.line((610, 640, 1438, 640), fill="#bca26b", width=4)
    center(d, "COFFEE  /  TEA  /  GOOD COMPANY", 723, font(47), "#d5c29b")
    im.save(out / "cafe_sign.png")

    im = Image.new("RGB", (1536, 2048), "#f0e9da")
    d = ImageDraw.Draw(im)
    d.rectangle((58, 58, 1478, 1990), outline="#355546", width=6)
    center(d, "THE DAILY MENU", 155, font(85, serif=True), "#234437", width=1536)
    center(d, "Thoughtfully prepared, just for you", 285, font(37), "#7a715d", width=1536)
    rows = [("COFFEE", [("Espresso", "3.0"), ("Flat white", "4.5"), ("Filter coffee", "4.0")]),
            ("TEA", [("Gongfu tea service", "6.0"), ("English breakfast", "5.0"), ("Garden mint", "4.5")]),
            ("AT YOUR TABLE", [("Morning pastry", "4.0"), ("Seasonal fruit", "5.5"), ("A moment to slow down", "")])]
    y = 440
    for title, items in rows:
        d.text((165, y), title, font=font(48, bold=True), fill="#99684d")
        y += 100
        for label, price in items:
            d.text((165, y), label, font=font(43), fill="#244336")
            if price:
                d.text((1240, y), price, font=font(43), fill="#244336")
            y += 100
        y += 60
    im.save(out / "menu.png")

    for name, title, subtitle in (
        ("coffee", "COFFEE BAR", "Your everyday ritual"),
        ("tea", "TEA SERVICE", "A familiar cup, your way"),
        ("glasses", "GLASS RETURN", "Ready for the next guest"),
        ("tray", "SERVICE ISLAND", "Care in every detail"),
        ("handover", "GUEST PICKUP", "Made for you"),
        ("dining", "WINDOW TABLE", "A place to pause"),
    ):
        im = Image.new("RGB", (1536, 384), "#eadfca")
        d = ImageDraw.Draw(im)
        d.rectangle((12, 12, 1524, 372), outline="#ac8357", width=4)
        center(d, title, 65, font(77, bold=True), "#284537", width=1536)
        center(d, subtitle, 220, font(45, serif=True), "#74624d", width=1536)
        im.save(out / f"{name}_sign.png")


def ensure_signage():
    if all((HERE / "assets" / f"{name}.png").is_file() for name in
           ("cafe_sign", "menu", "coffee_sign", "tea_sign", "glasses_sign", "tray_sign", "handover_sign", "dining_sign")):
        return
    try:
        signage()
    except ImportError:
        python = shutil.which("python3")
        if not python or Path(python).resolve() == Path(sys.executable).resolve():
            raise RuntimeError("Pillow is needed to generate café signage (or retain checked-in assets).")
        subprocess.run([python, str(Path(__file__).resolve()), "--signage-only"], check=True)


def build():
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    ensure_signage()
    manifest = json.loads((HERE / "config.json").read_text())
    stage_path = ROOT / manifest["scene"]
    stage = Usd.Stage.CreateNew(str(stage_path))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.SetTimeCodesPerSecond(120)
    stage.GetRootLayer().customLayerData = {
        "sceneSet": manifest["id"],
        "description": "One interactive café; six native task stations; one shared fixed-base G1.",
        "sourceTasks": "2, 5, 9, 11, 26, 79",
        "renderArchitecture": "North/west walls are full height; south/east walls are architectural cutaways with retained collision boundaries.",
        "materials": "Poly Haven CC0 4096px PBR textures; existing repository assets, no new downloads.",
    }
    for path in ("/World/Architecture", "/World/Furnishings", "/World/Decor", "/World/Looks", "/World/Lights", "/World/Cameras", "/World/Stations", "/World/Presentation"):
        UsdGeom.Xform.Define(stage, path)
    physics = UsdPhysics.Scene.Define(stage, manifest["physics_prim"])
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    physics.GetPrim().CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt).Set(120)
    physics.GetPrim().CreateAttribute("physxScene:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)

    def relative(path):
        return os.path.relpath(path, HERE).replace(os.sep, "/")

    materials = {}

    def material(name, color=(1, 1, 1), roughness=.55, metallic=0, texture=None, image=None, emission=0):
        mat = UsdShade.Material.Define(stage, "/World/Looks/" + name)
        shader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        if image or texture:
            uv = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/UV")
            uv.CreateIdAttr("UsdPrimvarReader_float2")
            uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            entries = {"diff": image or TEXTURES / f"{texture}_diff_4k.jpg"}
            if texture:
                entries.update(rough=TEXTURES / f"{texture}_rough_4k.jpg", nor=TEXTURES / f"{texture}_nor_gl_4k.jpg")
            for kind, file in entries.items():
                if not Path(file).is_file():
                    raise FileNotFoundError(file)
                tex = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/" + kind)
                tex.CreateIdAttr("UsdUVTexture")
                tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(relative(file)))
                tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB" if kind == "diff" else "raw")
                tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
                tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
                tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
                tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
                if kind == "diff":
                    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
                    if emission:
                        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
                elif kind == "rough":
                    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), "r")
                else:
                    tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
                    tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
                    shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
            mat.GetPrim().SetCustomDataByKey("textureResolution", "4096x4096" if texture else "authored signage")
        elif emission:
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(emission * c for c in color)))
        materials[name] = mat
        return mat

    material("OakFloor", texture="wood_floor")
    material("Oak", texture="kitchen_wood")
    material("Stone", texture="marble_01", roughness=.35)
    material("Plaster", (.86, .84, .78), .88)
    material("Cream", (.86, .81, .68), .58)
    material("Sage", (.19, .32, .25), .58)
    material("DeepGreen", (.055, .12, .10), .57)
    material("Terracotta", (.45, .23, .15), .82)
    material("Tile", (.54, .28, .19), .3)
    material("Brass", (.57, .37, .12), .23, .85)
    material("Charcoal", (.038, .045, .043), .38, .2)
    material("Ceramic", (.89, .86, .77), .28)
    material("Leaf", (.13, .27, .115), .78)
    material("LeafLight", (.24, .38, .16), .74)
    material("Soil", (.055, .035, .018), 1)
    material("Glow", (1.0, .83, .55), .6, emission=2)
    material("Upholstery", (.54, .28, .16), .88)
    material("Paper", (.77, .64, .43), .88)
    material("GuestSkin", (.50, .32, .22), .75)
    material("GuestShirt", (.14, .23, .26), .83)
    material("GuestHair", (.055, .035, .023), .88)
    material("GuestTrousers", (.09, .115, .12), .90)
    material("StudioGround", (.18, .175, .16), 1)
    material("PresentationBase", (.43, .43, .37), .85)
    material("Garden", image=ROOT / "home_backgrounds/textures/symmetrical_garden.jpg", emission=.3)
    for name in ("cafe_sign", "menu", "coffee_sign", "tea_sign", "glasses_sign", "tray_sign", "handover_sign", "dining_sign"):
        material(name, image=HERE / "assets" / f"{name}.png", roughness=.8)
    contact = UsdShade.Material.Define(stage, "/World/Looks/Contact")
    contact_api = UsdPhysics.MaterialAPI.Apply(contact.GetPrim())
    contact_api.CreateStaticFrictionAttr(.8)
    contact_api.CreateDynamicFrictionAttr(.7)
    contact_api.CreateRestitutionAttr(0)

    def finish(prim, mat, collision=False):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[mat])
        if collision:
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdShade.MaterialBindingAPI(prim).Bind(contact, materialPurpose="physics")
            prim.SetCustomDataByKey("sceneSetStaticCollider", True)
        return prim

    def box(path, pos, size, mat, collision=True, yaw=0):
        # Explicit metre-scaled UVs avoid stretched countertop or wall textures.
        mesh = UsdGeom.Mesh.Define(stage, path)
        sx, sy, sz = size
        mesh.CreatePointsAttr([Gf.Vec3f(x * sx / 2, y * sy / 2, z * sz / 2) for x, y, z in
                               ((-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1))])
        indices = [0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7]
        mesh.CreateFaceVertexCountsAttr([4] * 6)
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateSubdivisionSchemeAttr("none")
        uv = []
        for width, height in ((sy,sx),(sx,sy),(sx,sz),(sy,sz),(sx,sz),(sy,sz)):
            uv.extend([Gf.Vec2f(0,0), Gf.Vec2f(width,0), Gf.Vec2f(width,height), Gf.Vec2f(0,height)])
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(uv)
        mesh.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if yaw:
            mesh.AddRotateZOp().Set(yaw)
        finish(mesh.GetPrim(), mat, collision)
        return mesh

    def cylinder(path, pos, radius, height, mat, collision=True):
        cyl = UsdGeom.Cylinder.Define(stage, path)
        cyl.CreateRadiusAttr(radius)
        cyl.CreateHeightAttr(height)
        cyl.CreateAxisAttr("Z")
        cyl.AddTranslateOp().Set(Gf.Vec3d(*pos))
        finish(cyl.GetPrim(), mat, collision)
        return cyl

    def sphere(path, pos, scale, mat, collision=False):
        obj = UsdGeom.Sphere.Define(stage, path)
        obj.CreateRadiusAttr(1)
        obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
        obj.AddScaleOp().Set(Gf.Vec3f(*scale))
        finish(obj.GetPrim(), mat, collision)
        return obj

    def rod(path, start, end, radius, mat, collision=False):
        a, b = Gf.Vec3d(*start), Gf.Vec3d(*end)
        direction = b - a
        obj = UsdGeom.Cylinder.Define(stage, path)
        obj.CreateRadiusAttr(radius)
        obj.CreateHeightAttr(direction.GetLength())
        obj.CreateAxisAttr("Z")
        obj.AddTranslateOp().Set((a + b) / 2)
        rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), direction.GetNormalized())
        obj.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rotation.GetQuat())
        finish(obj.GetPrim(), mat, collision)
        return obj

    def capsule(path, start, end, radius, mat):
        """Static visual limb; source receiver collision geometry is retained."""
        a, b = Gf.Vec3d(*start), Gf.Vec3d(*end)
        direction = b-a
        obj = UsdGeom.Capsule.Define(stage, path)
        obj.CreateRadiusAttr(radius)
        obj.CreateHeightAttr(max(.001,direction.GetLength()-2*radius))
        obj.CreateAxisAttr("Z")
        obj.AddTranslateOp().Set((a+b)/2)
        obj.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Rotation(Gf.Vec3d(0,0,1),direction.GetNormalized()).GetQuat())
        finish(obj.GetPrim(), mat)
        obj.GetPrim().SetCustomDataByKey("visualHumanProxy", True)
        return obj

    def panel(path, center, width, height, mat, yaw=0):
        x, y, z = center
        obj = UsdGeom.Mesh.Define(stage, path)
        obj.CreatePointsAttr([Gf.Vec3f(-width/2,0,-height/2), Gf.Vec3f(width/2,0,-height/2),
                              Gf.Vec3f(width/2,0,height/2), Gf.Vec3f(-width/2,0,height/2)])
        obj.CreateFaceVertexCountsAttr([4])
        obj.CreateFaceVertexIndicesAttr([0,1,2,3])
        obj.CreateDoubleSidedAttr(True)
        obj.CreateSubdivisionSchemeAttr("none")
        UsdGeom.PrimvarsAPI(obj).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
            [Gf.Vec2f(0,0),Gf.Vec2f(1,0),Gf.Vec2f(1,1),Gf.Vec2f(0,1)])
        obj.AddTranslateOp().Set(Gf.Vec3d(x,y,z))
        if yaw:
            obj.AddRotateZOp().Set(yaw)
        finish(obj.GetPrim(), mat)
        return obj

    def light(path, pos, intensity, color, width=1, height=1, rotate=(-90,0,0)):
        obj = UsdLux.RectLight.Define(stage, path)
        obj.CreateIntensityAttr(intensity)
        obj.CreateColorAttr(Gf.Vec3f(*color))
        obj.CreateWidthAttr(width)
        obj.CreateHeightAttr(height)
        obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
        obj.AddRotateXYZOp().Set(Gf.Vec3f(*rotate))
        return obj

    def camera(path, pos, target, focal=26):
        cam = UsdGeom.Camera.Define(stage, path)
        look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*pos), Gf.Vec3d(*target), Gf.Vec3d(0,0,1)).GetInverse()
        cam.AddTransformOp().Set(look)
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(36)
        cam.CreateVerticalApertureAttr(20.25)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.02, 100))
        return cam

    # A visual-only studio plane keeps the cutaway legible. It sits below the
    # physical floor, outside the enclosed interaction volume, and never acts
    # as an alternative physics support for task objects or the robot.
    ground = box("/World/Presentation/StudioGround", (0,0,-.405), (140,140,.03), "StudioGround", False)
    ground.GetPrim().SetCustomDataByKey("presentationOnly", True)
    base = box("/World/Presentation/RoomBase", (0,0,-.25), (10.66,8.66,.27), "PresentationBase", False)
    base.GetPrim().SetCustomDataByKey("presentationOnly", True)
    # One solid support and a deliberately documented dollhouse cutaway.
    box("/World/Floor", (0,0,-.09), (10.4,8.4,.18), "OakFloor")
    box("/World/Architecture/NorthWall", (0,4.24,1.55), (10.55,.18,3.1), "Plaster")
    ceiling = box("/World/Architecture/Ceiling", (0,0,3.16), (10.4,8.4,.12), "Plaster")
    ceiling.CreateVisibilityAttr("invisible")
    ceiling.GetPrim().SetCustomDataByKey("viewPresentation", "Visible for interior/station/head views; hidden for cutaway Overview/TopDown. Collision remains enabled.")
    box("/World/Architecture/WestWallLower", (-5.24,0,.43), (.18,8.4,.86), "Plaster")
    box("/World/Architecture/WestWallUpper", (-5.24,0,2.88), (.18,8.4,.44), "Plaster")
    for i, y in enumerate((-4.12,-1.35,1.45,4.08)):
        box(f"/World/Architecture/WestPier{i}", (-5.24,y,1.72), (.18,.22,1.8), "Plaster")
    for i, y in enumerate((-2.75,.05,2.82)):
        view = panel(f"/World/Architecture/GardenView{i}", (-5.38,y,1.76), 2.52, 1.73, "Garden", yaw=90)
        # One continuous panorama across the full west wall, with the image
        # portions behind masonry omitted rather than restarting at each bay.
        u0,u1 = (y-1.26+4.1)/8.2, (y+1.26+4.1)/8.2
        UsdGeom.PrimvarsAPI(view).GetPrimvar("st").Set([
            Gf.Vec2f(u0,.31),Gf.Vec2f(u1,.31),Gf.Vec2f(u1,.72),Gf.Vec2f(u0,.72)])
        for k, yy in enumerate((y-1.28,y+1.28,y)):
            box(f"/World/Architecture/Window{i}FrameV{k}", (-5.12,yy,1.77), (.10,.052,1.86), "DeepGreen")
        for k, z in enumerate((.84,1.72,2.70)):
            box(f"/World/Architecture/Window{i}FrameH{k}", (-5.12,y,z), (.10,2.62,.052), "DeepGreen")
        box(f"/World/Architecture/Window{i}Sill", (-5.03,y,.83), (.40,2.68,.065), "Oak")
    for side, pos, size in (("South",(0,-4.24,1.55),(10.5,.18,3.1)), ("East",(5.24,0,1.55),(.18,8.4,3.1)),
                            ("WestWindow",(-5.26,0,1.55),(.08,8.4,3.1))):
        bound = box(f"/World/Architecture/{side}CollisionBoundary", pos, size, "Plaster")
        bound.CreateVisibilityAttr("invisible")
        bound.GetPrim().SetCustomDataByKey("cutawayCollisionOnly", True)
    box("/World/Architecture/SouthCutawayPlinth", (0,-4.18,.07), (10.4,.10,.14), "DeepGreen")
    box("/World/Architecture/EastCutawayPlinth", (5.18,0,.07), (.10,8.4,.14), "DeepGreen")
    box("/World/Architecture/NorthSkirting", (0,4.12,.10), (10.35,.045,.20), "DeepGreen")
    box("/World/Architecture/WestSkirting", (-5.12,0,.10), (.045,8.35,.20), "DeepGreen")
    box("/World/Architecture/NorthCrown", (0,4.11,3.02), (10.35,.16,.16), "Oak")
    box("/World/Architecture/WestCrown", (-5.10,0,3.02), (.16,8.35,.16), "Oak")

    # Native station geometry remains physically intact in an isolated namespace.
    stations = {item["id"]: item for item in manifest["stations"]}
    for item in manifest["stations"]:
        root = UsdGeom.Xform.Define(stage, item["prim_path"])
        root.GetPrim().GetReferences().AddReference(relative(ROOT / item["source_scene"]), "/World")
        root.ClearXformOpOrder()
        root.AddTranslateOp().Set(Gf.Vec3d(*item["translation_m"]))
        if item.get("yaw_degrees"):
            root.AddRotateZOp().Set(item["yaw_degrees"])
        root.GetPrim().SetCustomDataByKey("nativeTaskId", item["task_id"])
        root.GetPrim().SetCustomDataByKey("stationId", item["id"])
        for child in root.GetPrim().GetChildren():
            if child.GetName() not in item["retained_children"]:
                stage.OverridePrim(child.GetPath()).SetActive(False)
        cfg = json.loads((ROOT / "tasks" / item["folder"] / "config/task.json").read_text())
        offset = item["translation_m"]
        pos = [cfg["preview_camera"]["position"][i] + offset[i] for i in range(3)]
        target = [cfg["preview_camera"]["target"][i] + offset[i] for i in range(3)]
        camera(item["camera_path"], pos, target, cfg["preview_camera"].get("focal_length_mm", 26))

    # Refinish native surfaces only; collision geometry and support heights stay native.
    refinishes = {
        "Coffee": [("Station/Top","Cream")],
        "Tea": [("Counter/Top","Cream")],
        "Glasses": [("Staging/Top","Cream")],
        "Tray": [("ServingTable/Top","Cream")],
        "Handover": [("HandoverTable/Top","Cream")],
        "Dining": [("DiningTable/Top","Cream")],
    }
    for root_name, paths in refinishes.items():
        for suffix, mat in paths:
            prim = stage.GetPrimAtPath(f"/World/Stations/{root_name}/{suffix}")
            if prim:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[mat])

    # Cabinet inserts fit strictly inside the native corner legs and below the
    # original tabletop. The task's supporting collision surfaces stay intact.
    for name, width, depth, top, cy in (
        ("coffee", 1.06, .43, .70, 0),
        ("tea", .76, .25, .82, .075),
        ("glasses", 1.08, .64, .64, .08),
        ("tray", 1.20, .69, .62, .10),
        ("handover", .89, .20, .66, -.15),
    ):
        sx, sy, _ = stations[name]["translation_m"]
        height = top - .08
        center = (sx, sy+cy, .08+height/2)
        prefix = "/World/Furnishings/" + name.title() + "Cabinet"
        box(prefix+"/Body", center, (width,depth,height), "Sage")
        box(prefix+"/Plinth", (sx,sy+cy,.055), (width-.06,depth-.04,.11), "DeepGreen")
        # Vertical oak detailing follows the same palette as the backbar.
        count = max(8, round(width/.075))
        for i in range(count):
            x = sx-width/2+.04+i*(width-.08)/(count-1)
            box(prefix+f"/Flute{i}", (x,sy+cy-depth/2-.007,center[2]), (.025,.014,height-.07), "Oak", False)
        rod(prefix+"/Handle", (sx-.075,sy+cy-depth/2-.034,top-.105),
            (sx+.075,sy+cy-depth/2-.034,top-.105), .009,"Brass")

    # Refine the original stylized recipient visually. All original receiver
    # collision shapes, palm geometry, marker positions and native scoring
    # remain intact; this is a static visual proxy, not a simulated human hand.
    receiver = stations["handover"]["prim_path"]+"/Receiver"
    for name in ("Torso", "Head", "LeftForearm", "RightForearm"):
        UsdGeom.Imageable(stage.GetPrimAtPath(receiver+"/"+name)).CreateVisibilityAttr("invisible")
    guest = "/World/Decor/Guest"
    gx,gy,_ = stations["handover"]["translation_m"]
    gy += .86
    sphere(guest+"/Torso", (gx,gy,1.125), (.21,.113,.30), "GuestShirt")
    sphere(guest+"/Hips", (gx,gy,.825), (.18,.12,.12), "GuestTrousers")
    cylinder(guest+"/Neck", (gx,gy,1.434), .056,.11,"GuestSkin",False)
    sphere(guest+"/Head", (gx,gy,1.583), (.116,.107,.14), "GuestSkin")
    sphere(guest+"/Hair", (gx,gy+.016,1.665), (.116,.104,.071), "GuestHair")
    sphere(guest+"/Nose", (gx,gy-.109,1.572), (.017,.024,.024),"GuestSkin")
    for sign in (-1,1):
        sphere(guest+f"/Eye{sign+1}", (gx+sign*.039,gy-.096,1.610), (.013,.008,.009),"Charcoal")
        sphere(guest+f"/Ear{sign+1}", (gx+sign*.114,gy,1.577), (.019,.024,.038),"GuestSkin")
        shoulder = (gx+sign*.185,gy,1.317)
        elbow = (gx+sign*.43,gy-.04,.82)
        wrist = (gx+sign*.43,.38+stations["handover"]["translation_m"][1],.84)
        capsule(guest+f"/Sleeve{sign+1}", shoulder, elbow, .073,"GuestShirt")
        capsule(guest+f"/Forearm{sign+1}", elbow, wrist, .047,"GuestSkin")
        capsule(guest+f"/Thigh{sign+1}", (gx+sign*.09,gy,.82), (gx+sign*.10,gy,.43),.078,"GuestTrousers")
        capsule(guest+f"/Calf{sign+1}", (gx+sign*.10,gy,.46), (gx+sign*.10,gy-.018,.09),.060,"GuestTrousers")
        sphere(guest+f"/Shoe{sign+1}", (gx+sign*.10,gy-.062,.060),(.073,.15,.056),"Charcoal")
    for i in range(4):
        sphere(guest+f"/Button{i}", (gx,gy-.111,1.29-i*.085),(.008,.005,.008),"Cream")

    # Continuous café backbar is behind all source supports (front edge y=3.42).
    box("/World/Furnishings/BackbarPlinth", (0,3.82,.055), (9.55,.62,.11), "DeepGreen")
    box("/World/Furnishings/BackbarBody", (0,3.80,.48), (9.55,.70,.76), "DeepGreen")
    box("/World/Furnishings/BackbarStone", (0,3.78,.90), (9.65,.72,.055), "Stone")
    for i in range(16):
        x = -4.47 + i * .596
        box(f"/World/Furnishings/BackbarDoor{i}", (x,3.43,.48), (.575,.035,.73), "Sage")
        box(f"/World/Furnishings/BackbarDoorInset{i}", (x,3.408,.48), (.465,.012,.61), "Oak", False)
        rod(f"/World/Furnishings/BackbarHandle{i}", (x+.21,3.37,.45), (x+.21,3.37,.64), .009, "Brass")
    # Tile backsplash with fine joints, rather than a single flat colored wall.
    for row in range(5):
        for col in range(32):
            x = -4.65 + col * .298
            box(f"/World/Decor/Tile{row}_{col}", (x,4.128,1.045+row*.155), (.29,.018,.145), "Tile", False)
    for i, (x, width) in enumerate(((-3.5,2.1),(-.1,2.6),(3.4,1.9))):
        box(f"/World/Furnishings/WallShelf{i}", (x,3.96,2.17), (width,.29,.045), "Oak")
        for j, xx in enumerate((x-width*.38,x+width*.38)):
            rod(f"/World/Decor/ShelfBracket{i}_{j}", (xx,4.10,1.96), (xx,3.84,2.15), .012, "Brass")
    box("/World/Decor/CafeSignFrame", (-.4,4.05,2.71), (2.02,.06,.76), "Brass", False)
    panel("/World/Decor/CafeSign", (-.4,4.012,2.71), 1.96, .70, "cafe_sign")
    box("/World/Decor/MenuFrame", (3.82,3.96,1.66), (1.07,.09,1.49), "Oak", False)
    panel("/World/Decor/Menu", (3.82,3.90,1.66), 1.0, 1.42, "menu")
    for name in ("coffee", "tea", "glasses"):
        x = stations[name]["translation_m"][0]
        panel(f"/World/Decor/{name}Plaque", (x,3.402,1.20), 1.08, .27, name+"_sign")
        box(f"/World/Decor/{name}PlaqueBacking", (x,3.42,1.20), (1.1,.035,.29), "Brass", False)
        rod(f"/World/Decor/{name}PlaqueStem", (x,3.45,.93), (x,3.45,1.15), .012, "Brass")

    def plant(name, pos, scale=1):
        x,y,z = pos
        cylinder(name+"/Pot", (x,y,z+.13*scale), .14*scale, .26*scale, "Terracotta")
        cylinder(name+"/Lip", (x,y,z+.25*scale), .153*scale, .035*scale, "Terracotta")
        cylinder(name+"/Soil", (x,y,z+.256*scale), .13*scale, .01*scale, "Soil", False)
        for i in range(9):
            angle = i * 2.39996
            height = (.47+.09*(i%3))*scale
            dx,dy = math.cos(angle)*.20*scale, math.sin(angle)*.20*scale
            rod(name+f"/Stem{i}", (x,y,z+.25*scale), (x+dx,y+dy,z+height), .006*scale, "Leaf")
            leaf = sphere(name+f"/Leaf{i}", (x+dx*1.12,y+dy*1.12,z+height), (.075*scale,.17*scale,.020*scale), "LeafLight" if i%3 else "Leaf")
            leaf.AddRotateXYZOp().Set(Gf.Vec3f(25+(i%3)*12,15,math.degrees(angle)))

    plant("/World/Decor/TallPlant", (-4.55,-.65,0), 1.7)
    plant("/World/Decor/EntryPlant", (4.45,2.85,0), 1.65)
    plant("/World/Decor/ShelfPlant", (-4.1,3.92,2.195), .53)
    plant("/World/Decor/CounterPlant", (2.95,3.73,.93), .55)
    for i in range(7):
        x = -2.4 + i*.21
        cylinder(f"/World/Decor/ShelfCup{i}", (x,3.91,2.25), .048,.115,"Ceramic",False)
        cylinder(f"/World/Decor/ShelfCupRim{i}", (x,3.91,2.31), .049,.012,"Brass",False)
    for i, x in enumerate((.23,.50,.77,1.04)):
        box(f"/World/Decor/CoffeeBag{i}", (x,3.92,2.35), (.19,.12,.29), "Paper",False)
        box(f"/World/Decor/CoffeeBagLabel{i}", (x,3.85,2.34), (.12,.006,.12), "DeepGreen",False)
    # Non-task café furnishings stay well clear of every active approach position.
    def chair(name, pos, yaw=0):
        root = UsdGeom.Xform.Define(stage, name)
        root.AddTranslateOp().Set(Gf.Vec3d(*pos))
        root.AddRotateZOp().Set(yaw)
        box(name+"/Seat", (0,0,.46), (.43,.42,.075), "Upholstery")
        box(name+"/Back", (0,.18,.73), (.43,.065,.45), "Upholstery")
        for i,(x,y) in enumerate(((-.16,-.14),(.16,-.14),(-.16,.14),(.16,.14))):
            rod(name+f"/Leg{i}", (x*1.15,y*1.15,.025), (x,y,.43), .021, "Charcoal",True)
        for i,x in enumerate((-.17,.17)):
            rod(name+f"/BackRail{i}", (x,.15,.43), (x,.19,.87), .015,"Brass",True)
    chair("/World/Furnishings/DiningChairA", (2.43,-1.35,0), 0)
    chair("/World/Furnishings/DiningChairB", (3.38,-1.35,0), 0)
    # Lounge near the windows, separate from native dining placement geometry.
    cylinder("/World/Furnishings/LoungeTableTop", (-4.1,-2.80,.735), .46,.05,"Cream")
    cylinder("/World/Furnishings/LoungeTableBase", (-4.1,-2.80,.03), .28,.06,"Charcoal")
    cylinder("/World/Furnishings/LoungeTableStem", (-4.1,-2.80,.38), .045,.66,"Brass")
    chair("/World/Furnishings/LoungeChairA", (-4.12,-1.88,0), 0)
    chair("/World/Furnishings/LoungeChairB", (-3.25,-2.80,0), -90)
    plant("/World/Decor/LoungePlant", (-4.1,-2.80,.76), .30)
    # A small booking counter belongs to the room, not to a scored task.
    box("/World/Furnishings/HostPedestal", (.0,-3.37,.48), (.78,.48,.96), "Sage")
    box("/World/Furnishings/HostTop", (.0,-3.37,.985), (.86,.55,.055), "Stone")
    box("/World/Decor/GuestBook", (-.18,-3.4,1.035), (.24,.30,.04), "DeepGreen", False, yaw=-12)
    cylinder("/World/Decor/HostVase", (.22,-3.30,1.095), .055,.19,"Ceramic",False)
    rod("/World/Decor/HostFlower", (.22,-3.30,1.17), (.24,-3.31,1.39), .004,"Leaf")
    sphere("/World/Decor/HostFlowerHead", (.24,-3.31,1.40), (.07,.05,.03),"Cream")
    for name in ("tray", "handover"):
        x,y,_ = stations[name]["translation_m"]
        width = .95 if name == "tray" else .86
        panel(f"/World/Decor/{name}Plaque", (x,y-.277,.48), width, .24, name+"_sign")

    def pendant(name, pos, radius=.30):
        x,y,z = pos
        rod(name+"/Cord", (x,y,3.09), (x,y,z+.10), .008,"Charcoal")
        cylinder(name+"/Cap", (x,y,z+.10), .06,.15,"Brass",False)
        shade = UsdGeom.Cone.Define(stage, name+"/Shade")
        shade.CreateRadiusAttr(radius)
        shade.CreateHeightAttr(.22)
        shade.AddTranslateOp().Set(Gf.Vec3d(x,y,z))
        finish(shade.GetPrim(), "DeepGreen")
        cylinder(name+"/Lip", (x,y,z-.10), radius,.021,"Brass",False)
        cylinder(name+"/Diffuser", (x,y,z-.116), radius*.88,.012,"Glow",False)
        light(name+"/Light", (x,y,z-.15), 260, (1,.80,.56), radius*1.6,radius*1.6, rotate=(0,0,0))
    pendant("/World/Lights/PendantCoffee", (-3.4,2.2,2.40), .25)
    pendant("/World/Lights/PendantTea", (-1.35,2.2,2.40), .25)
    pendant("/World/Lights/PendantGlasses", (1.3,2.1,2.40), .25)
    pendant("/World/Lights/PendantIsland", (-2.7,0,2.54), .33)
    pendant("/World/Lights/PendantPickup", (1,0,2.62), .30)
    pendant("/World/Lights/PendantDining", (2.9,-2.3,2.50), .36)
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Ambient")
    dome.CreateIntensityAttr(520)
    dome.CreateTextureFileAttr(Sdf.AssetPath(relative(TEXTURES / "residential_garden_4k.hdr")))
    dome.CreateTextureFormatAttr("latlong")
    dome.GetPrim().CreateAttribute("primvars:invisibleToPrimaryRays", Sdf.ValueTypeNames.Bool).Set(True)
    dome.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    light("/World/Lights/WindowSoftbox", (-4.96,-.2,2.0), 650,(.90,.95,1),6.4,1.5,rotate=(0,-90,0))
    light("/World/Lights/CeilingSoftbox", (0,.2,3.08), 550,(1,.94,.84),7.8,5.6,rotate=(0,0,0))
    light("/World/Lights/FrontFill", (3,-3.7,2.8), 480,(1,.97,.92),4.2,2.2,rotate=(40,0,0))
    camera("/World/Cameras/Overview", (8.6,-10.65,8.4), (-.1,.35,.35), 28)
    camera("/World/Cameras/Interior", (4.65,-3.68,2.15), (-1.8,1.65,1.18), 23)
    camera("/World/Cameras/Backbar", (2.6,-1.50,2.0), (-1.55,2.75,1.18), 26)
    camera("/World/Cameras/TopDown", (0,0,12), (0,.001,0), 30)

    coffee = stations[manifest["default_station"]]
    source_g1 = ROOT / "tasks" / coffee["folder"] / "scenes" / (coffee["folder"]+"_g1.usda")
    robot = UsdGeom.Xform.Define(stage, manifest["robot_prim"])
    robot.GetPrim().GetReferences().AddReference(relative(source_g1), "/World/Robot")
    cfg = json.loads((ROOT / "tasks" / coffee["folder"] / "config/task.json").read_text())
    pos = [a+b for a,b in zip(cfg["robot_mount"]["position"],coffee["translation_m"])]
    q = cfg["robot_mount"]["orientation_wxyz"]
    matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(q[0],Gf.Vec3d(*q[1:])))
    matrix.SetTranslateOnly(Gf.Vec3d(*pos))
    robot.ClearXformOpOrder()
    transform = robot.GetPrim().GetAttribute("xformOp:transform")
    transform.Set(matrix)
    robot.SetXformOpOrder([UsdGeom.XformOp(transform)])
    anchor = UsdPhysics.FixedJoint(stage.GetPrimAtPath(manifest["robot_prim"]+"/TaskBaseAnchor"))
    anchor.GetLocalPos0Attr().Set(Gf.Vec3f(*pos))
    anchor.GetLocalRot0Attr().Set(Gf.Quatf(q[0],Gf.Vec3f(*q[1:])))
    robot.GetPrim().SetCustomDataByKey("defaultStation", coffee["id"])
    if stage.GetCompositionErrors():
        raise RuntimeError("USD composition errors: " + str(stage.GetCompositionErrors()))
    stage.GetRootLayer().Save()
    print(f"Built {stage_path.relative_to(ROOT)}: {len(manifest['stations'])} stations, one G1, native source packages unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signage-only", action="store_true")
    args = parser.parse_args()
    if args.signage_only:
        signage()
    else:
        build()
