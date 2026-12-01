"""Author visual room scenery for task packages (hand-written designs, or one derived per package).

The context layer contains no physics schemas, task objects or camera overrides.
It is composed by each native task scene, so previews and policy observations
see the same room. Native collisions, joints and task state remain unchanged.
"""
from __future__ import annotations

import argparse
import json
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


# Rooms derived for packages without a hand-written design: the theme follows the package
# name, the rear wall sits behind everything the native scene authors, and the native lights
# are kept as they are (``lights`` False) so exposure does not change.
THEMES = {
    "home_kitchen": {"accent": (.36, .45, .40), "floor": "wood", "trim": (.83, .78, .68)},
    "home_living": {"accent": (.42, .40, .34), "floor": "wood", "trim": (.80, .72, .58)},
    "home_bedroom": {"accent": (.38, .41, .50), "floor": "wood", "trim": (.82, .76, .66)},
    "home_utility": {"accent": (.34, .44, .47), "floor": "stone", "trim": (.78, .80, .78)},
    "home_office": {"accent": (.31, .38, .45), "floor": "wood", "trim": (.78, .70, .54)},
    "tool_workshop": {"accent": (.26, .35, .39), "floor": "stone", "trim": (.79, .57, .25)},
}
KEYWORDS = (
    ("tool_workshop", ("cnc", "tool", "wrench", "masonry", "hardhat", "part_", "marking", "workstation",
                       "pegboard", "ergonomic", "painter", "inspection", "lift_table", "transfer",
                       "transport", "cup_grasp", "auxiliary")),
    ("home_kitchen", ("kitchen", "coffee", "dining", "breakfast", "beverage", "fridge", "dish", "cutting",
                      "pantry", "tea", "lunch", "stove", "mug", "serving", "jar", "wine", "table_clearing",
                      "glass", "bottle", "cabinet")),
    ("home_bedroom", ("bed", "lamp", "curtain", "blind", "mirror", "medication", "scent", "travel")),
    ("home_utility", ("laundry", "bathroom", "cleaning", "waste", "shoe", "entryway", "hallway", "door",
                      "pet", "supply", "container", "airer", "key")),
    ("home_office", ("desk", "monitor", "laptop", "tablet", "phone", "charging", "mail", "book", "drawer",
                     "document", "photography", "speaker", "magazine")),
)


def derived_room(package):
    """Room design for a package that has no entry in ``ROOMS``."""
    name = package.name
    theme = next((theme for theme, words in KEYWORDS if any(word in name for word in words)), "home_living")
    stage = Usd.Stage.Open(str(package / "scenes" / (name + ".usda")))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    rear, boxes, slab, colour = 0.0, [], None, None
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not prim.IsA(UsdGeom.Gprim) or path.startswith(("/World/Robot", CONTEXT_PATH)):
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        size = box.GetSize()
        if box.IsEmpty() or ((size[0] > 3.5 or size[1] > 3.5) and size[2] < .3):
            continue  # the floor slab is not part of the workspace; a native wall is
        rear = max(rear, box.GetMax()[1])
        boxes.append(box)
        if prim.IsA(UsdGeom.Cube) and size[2] >= 1.8 and size[1] <= .2 and size[0] >= 1.2:
            if slab is None or box.GetMax()[1] > slab.GetMax()[1]:
                slab = box
                colour = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
    task_id = (stage.GetRootLayer().customLayerData or {}).get("task_id", 0)
    if slab is not None and slab.GetMax()[1] >= rear - .3:
        # The task brings its own back wall: a slab standing free in front of the room wall reads as a
        # stage flat. The room wall goes 4 mm behind the slab's face, so the slab is part of it, and
        # room decor keeps clear of whatever the task has against that wall.
        back = round(slab.GetMin()[1] + .004, 3)
        occupied = [(b.GetMin()[0], b.GetMax()[0], b.GetMin()[2], b.GetMax()[2]) for b in boxes
                    if b.GetMax()[1] > back - .75 and b is not slab and b.GetSize()[2] > .02]
        wall = tuple(round(float(v), 3) for v in colour[0]) if colour else None  # one wall, one colour
        return dict(THEMES[theme], id=task_id, theme=theme, back_y=back, lights=False, occupied=occupied, wall=wall)
    # 0.75 m clears the 0.45 m deep cabinets that stand against the rear wall.
    return dict(THEMES[theme], id=task_id, theme=theme, back_y=round(max(rear + .75, 1.2), 3), lights=False)


# Things that stand on the shelves and cabinet tops of a room, by theme: (model, longest side in m).
# An empty shelf unit reads as a staged set; these are visual only, like the rest of the layer.
PROPS = {
    "common": [("book_encyclopedia_set_01", .30), ("book_single_02", .24), ("ceramic_vase_01", .28),
               ("alarm_clock_01", .13), ("wicker_basket_02", .30),
               ("cardboard_box_01", .34), ("standing_picture_frame_01", .24), ("planter_pot_clay", .22)],
    "living": [("mantel_clock_01", .30)],
    "kitchen": [("jug_01", .24), ("pot_enamel_01", .28), ("wooden_bowl_02", .24), ("vintage_electric_kettle", .26),
                ("long_life_food", .30), ("brass_goblets", .26), ("metal_jug", .30), ("plastic_thermos", .30)],
    "workshop": [("metal_toolbox", .45), ("Drill_01", .28), ("plastic_crate_01", .40), ("lubricant_spray", .20),
                 ("spray_paint_bottles", .22), ("cleaner_tin_01", .18), ("plastic_bottle_gallon", .30),
                 ("measuring_tape_01", .10), ("cardboard_box_01", .34)],
    "utility": [("bleach_bottle", .30), ("all_purpose_cleaner", .30), ("wicker_basket_01", .34),
                ("plastic_container", .40), ("medical_box", .34), ("drain_cleaner", .28)],
    "office": [("binder_notebook", .30), ("office_notepads", .30), ("classic_laptop", .34),
               ("desk_lamp_arm_01", .40)],
}
MODEL_SOURCES = (ROOT / "home_backgrounds" / "models", Path("/tmp/prb-models"))


def _prop_pool(theme):
    if "workshop" in theme or "lab" in theme:
        return PROPS["workshop"]
    extra = {"home_kitchen": "kitchen", "home_utility": "utility", "home_office": "office",
             "home_living": "living", "home_bedroom": "living",
             "document_studio": "office", "meeting_room": "office", "presentation_workspace": "office"}.get(theme)
    return PROPS["common"] + (PROPS[extra] if extra else [])


def _library_model(model):
    """Path of a library model, copied into the library from the export folder on first use; None if absent."""
    target = MODEL_SOURCES[0] / model
    if not target.exists() and (MODEL_SOURCES[1] / model / (model + ".usdc")).exists():
        import shutil
        shutil.copytree(MODEL_SOURCES[1] / model, target, ignore=shutil.ignore_patterns("*.png", "*.json"))
    asset = target / (model + ".usdc")
    return asset if asset.exists() else None


_GEOMETRY = {}


def _model_geometry(model):
    """(bounds, levels) of a library model: levels are the wide upward faces things can stand on,
    as (z, x0, x1, y0, y1, clearance to the next level), in the model's own frame."""
    if model in _GEOMETRY:
        return _GEOMETRY[model]
    import numpy as np
    stage = Usd.Stage.Open(str(_library_model(model)))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    box, slabs = Gf.Range3d(), {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        box.UnionWith(cache.ComputeWorldBound(prim).ComputeAlignedRange())
        mesh = UsdGeom.Mesh(prim)
        matrix = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        points = np.array(mesh.GetPointsAttr().Get(), dtype=float) @ matrix[:3, :3] + matrix[3, :3]
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        a, b, c = (points[indices[starts + k]] for k in range(3))
        normal = np.cross(b - a, c - a)
        area = np.linalg.norm(normal, axis=1) / 2
        up = np.abs(normal[:, 2]) > .95 * np.maximum(2 * area, 1e-12)
        for z, weight, corners in zip(a[up, 2], area[up], np.stack([a, b, c], 1)[up]):
            slab = slabs.setdefault(round(float(z) / .02), [0., [], [], 0.])
            slab[0] += weight
            slab[3] += weight * float(z)
            slab[1].extend(corners[:, 0])
            slab[2].extend(corners[:, 1])
    size = box.GetSize()
    wide = sorted((total / area, min(xs), max(xs), min(ys), max(ys)) for area, xs, ys, total in slabs.values()
                  if area > .12 * size[0] * size[1] and total / area > box.GetMin()[2] + .08 * size[2])
    levels = []
    for index, level in enumerate(wide):
        above = wide[index + 1][0] if index + 1 < len(wide) else level[0] + .6
        if above - level[0] > .14 and (not levels or level[0] - levels[-1][0] > .1):
            levels.append(level + (above - level[0],))
    _GEOMETRY[model] = (box, levels)
    return _GEOMETRY[model]


class ContextRoom:
    """Small, texture-light room whose decor stays outside the task workspace."""

    def __init__(self, package_root):
        self.package = Path(package_root).resolve()
        self.config = ROOMS.get(self.package.name) or derived_room(self.package)
        self.output = self.package / "scenes/context_room.usda"
        self.cabinets = []
        self.placed_props = set()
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
        self.material("Plaster", self.config.get("wall") or (.83, .82, .76), roughness=.94)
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
        # Each face gets its own four points: with shared corners a renderer that smooths by default
        # shades the box as a rounded tube.
        faces = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
        return self.mesh(name, [points[i] for face in faces for i in face],
                         [tuple(range(4 * k, 4 * k + 4)) for k in range(6)], material)

    def shell(self):
        back = self.config["back_y"]
        # A non-colliding finish sits above the original physical floor. Walls
        # are behind all native fixtures; the foreground remains open to camera.
        self.mesh("Room/FloorFinish", [(-4,-5.5,.003),(4,-5.5,.003),(4,back,.003),(-4,back,.003)],
                  [(0,1,2,3)], "Floor", [(0,0),(4,0),(4,4),(0,4)])
        self.box("Room/RearWall", (0,back+.025,1.65), (8,.05,3.3), "Plaster")
        self.box("Room/LeftWall", (-3.45,(back-5.5)/2,1.65), (.05,back+5.5,3.3), "Plaster")
        self.box("Room/RightWall", (3.7,(back-5.5)/2,1.65), (.05,back+5.5,3.3), "Plaster")
        self.strip("Room/RearBaseboard", back-.012, .065, .025, .13, "Ivory")
        self.strip("Room/AccentBand", back-.034, .38, .018, .47, "Accent")
        self.strip("Room/Cornice", back-.025, 3.08, .045, .09, "Ivory")
        # Vertical acoustic strips provide visible room scale without looking
        # like task controls or a second functional board.
        for index in range(9 if self.free(-2.95, -2.05, .7, 2.6) else 0):
            self.box(f"Room/AcousticSlat{index}", (-2.9+index*.095,back-.047,1.67),
                     (.035,.032,1.82), "Oak")
        if self.free(1.8, 3.0, 1.3, 2.6):
            self.box("Room/FrostedWindowFrame", (2.40,back-.060,1.97), (1.12,.07,1.15), "Ivory")
            self.box("Room/FrostedWindow", (2.40,back-.101,1.97), (.99,.012,1.02), "FrostedGlass")
            for x in (2.23,2.57):
                self.box("Room/WindowMullion"+str(x).replace('.','_'), (x,back-.113,1.97), (.018,.016,1.02), "Ivory")

    def strip(self, name, y, z, depth, height, material):
        """A band along the rear wall, left out wherever the task has something against the wall at
        that height, so it never runs through a task fixture."""
        cuts = sorted((b0 - .02, b1 + .02) for b0, b1, t0, t1 in self.config.get("occupied", ())
                      if t0 < z + height / 2 and t1 > z - height / 2)
        start, index = -3.45, 0
        for low, high in cuts + [(3.45, 3.45)]:
            if low - start > .05:
                self.box(f"{name}{index or ''}", ((start + low) / 2, y, z), (low - start, depth, height), material)
                index += 1
            start = max(start, high)

    def model(self, name, model, x, height, dress=False):
        """A library model standing on the floor against the rear wall, scaled uniformly to
        ``height`` so its proportions stay its own. Returns its width."""
        asset = ROOT / "home_backgrounds" / "models" / model / (model + ".usdc")
        source = Usd.Stage.Open(str(asset))
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        box = Gf.Range3d()
        for prim in source.Traverse():
            if prim.IsA(UsdGeom.Gprim):
                box.UnionWith(cache.ComputeWorldBound(prim).ComputeAlignedRange())
        scale = height / box.GetSize()[2]
        low, high = box.GetMin(), box.GetMax()
        prim = UsdGeom.Xform.Define(self.stage, CONTEXT_PATH + "/" + name)
        prim.GetPrim().GetReferences().AddReference(f"../../../home_backgrounds/models/{model}/{model}.usdc")
        prim.AddTranslateOp().Set(Gf.Vec3d(x - scale * (low[0] + high[0]) / 2,
                                           self.config["back_y"] - .03 - scale * high[1], -scale * low[2]))
        prim.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
        if dress:
            origin = prim.GetOrderedXformOps()[0].Get()
            self.dress(name, model, origin, scale)
        return scale * box.GetSize()[0]

    def dress(self, name, model, origin, scale):
        """Stand a few theme props on each level of a placed shelf unit or cabinet."""
        import random
        plan = self.package / "config" / "visual_models.json"
        used = {entry.get("model") for entry in json.loads(plan.read_text()).values()} if plan.exists() else set()
        pool = [(prop, side) for prop, side in _prop_pool(self.config["theme"])
                if prop not in used and _library_model(prop)]
        rng = random.Random(f"{self.config['id']}:{name}")
        for index, (z, x0, x1, y0, y1, clearance) in enumerate(_model_geometry(model)[1]):
            if origin[2] + scale * z > 1.9 or not pool:
                continue
            width, depth, room = scale * (x1 - x0), scale * (y1 - y0), scale * clearance
            slots = max(1, min(3, int(width / .28)))
            level_used = set()
            for slot in rng.sample(range(slots), k=max(1, slots - rng.randint(0, 1))):
                candidates = [p for p in pool if p[0] not in self.placed_props and p[0] not in level_used]
                if not candidates:
                    candidates = [p for p in pool if p[0] not in level_used] or pool
                prop, side = rng.choice(candidates)
                self.placed_props.add(prop)
                level_used.add(prop)
                box = _model_geometry(prop)[0]
                size = box.GetSize()
                factor = min(side / max(size), .85 * room / size[2], .9 * depth / size[1], .9 * width / slots / size[0])
                centre = box.GetMidpoint()
                item = UsdGeom.Xform.Define(self.stage, f"{CONTEXT_PATH}/{name}Props/L{index}S{slot}")
                item.GetPrim().GetReferences().AddReference(f"../../../home_backgrounds/models/{prop}/{prop}.usdc")
                item.AddTranslateOp().Set(Gf.Vec3d(
                    origin[0] + scale * (x0 + (slot + .5) * (x1 - x0) / slots) - factor * centre[0],
                    origin[1] + scale * (y0 + y1) / 2 - factor * centre[1],
                    origin[2] + scale * z - factor * box.GetMin()[2]))
                item.AddScaleOp().Set(Gf.Vec3f(factor, factor, factor))

    def free(self, x0, x1, z0=0., z1=3.):
        """False where the task itself has something against the rear wall in that span."""
        return not any(x0 < b1 + .12 and x1 > b0 - .12 and z0 < t1 and z1 > t0
                       for b0, b1, t0, t1 in self.config.get("occupied", ()))

    def cabinet(self, name, x, width=.72, height=1.12, finish="Oak", drawers=False):
        if not self.free(x - .6, x + .6, 0, height + .5):
            return
        self.cabinets.append(x)
        self.model(name, "drawer_cabinet", x, height + .12, dress=True)

    def shelf(self, name, x, papers=False):
        if any(abs(x - other) < 1.0 for other in self.cabinets):
            return  # the designs that hang a shelf over a cabinet keep the cabinet alone
        if not self.free(x - .6, x + .6, 0, 2.0):
            return
        workshop = "workshop" in self.config["theme"] or "lab" in self.config["theme"]
        self.model(name, "steel_frame_shelves_01" if workshop else "wooden_display_shelves_01", x,
                   1.9 if workshop else 1.56, dress=True)

    def plant(self, name, x):
        if not self.free(x - .35, x + .35, 0, 1.3):
            return
        self.model(name, "potted_plant_01", x, 1.2)

    def geometric_art(self, name, x, material="Trim"):
        back = self.config["back_y"]
        if not self.free(x - .45, x + .45, 1.55, 2.4):
            return
        if _library_model("fancy_picture_frame_01"):  # a framed painting, hung at eye height
            box = _model_geometry("fancy_picture_frame_01")[0]
            scale, centre = .78 / box.GetSize()[0], box.GetMidpoint()
            prim = UsdGeom.Xform.Define(self.stage, CONTEXT_PATH + "/" + name)
            prim.GetPrim().GetReferences().AddReference(
                "../../../home_backgrounds/models/fancy_picture_frame_01/fancy_picture_frame_01.usdc")
            prim.AddTranslateOp().Set(Gf.Vec3d(x - scale * centre[0], back - .03 - scale * box.GetMax()[1],
                                               1.95 - scale * centre[2]))
            prim.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
            return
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
            if theme == "machining_workshop":
                self.box("Workshop/WallRail", (.69,self.config['back_y']-.05,1.77), (.92,.035,.055), "Steel")
                for index in range(5):
                    self.box(f"Workshop/PanelSlat{index}", (.35+index*.17,self.config['back_y']-.045,2.18), (.085,.025,.49), "Accent")
        elif theme == "inspection_lab":
            self.cabinet("Lab/SampleArchive", -1.82, .84, 1.02, "Ivory", drawers=True)
            self.cabinet("Lab/CleanStorage", 1.84, .78, 1.26, "Ivory")
            self.shelf("Lab/ArchiveShelves", -1.83, papers=False)
        elif theme == "print_workshop":
            self.cabinet("Print/PaperCabinet", -1.69, .95, .99, drawers=True)
            self.shelf("Print/PaperStock", 1.55, papers=True)
            self.plant("Print/Plant", -2.65)
        elif theme in ("home_kitchen", "home_utility"):
            self.cabinet("Home/Sideboard", -1.88, 1.0, .9, drawers=True)
            self.cabinet("Home/TallCabinet", 1.82, .78, 1.3, "Ivory")
            if theme != "home_kitchen" and not any(w in self.package.name for w in ("bathroom", "laundry", "cleaning", "waste", "supply", "container")):
                self.plant("Home/Plant", -2.7)
        elif theme in ("home_living", "home_bedroom", "home_office"):
            self.cabinet("Home/Sideboard", -1.9, 1.0, .86)
            self.shelf("Home/Bookshelf", 1.62, papers=theme == "home_office")
            self.geometric_art("Home/Art", -.32, "Blue" if theme == "home_bedroom" else "Trim")
            self.plant("Home/Plant", -2.72)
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
        if self.config.get("lights", True):
            self.lights()
        self.stage.GetRootLayer().Export(str(self.output))
        return self.output


def ensure_task_context(package_root):
    """Regenerate context and attach it to the native base scene idempotently."""
    package = Path(package_root).resolve()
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
    parser.add_argument("--task", action="append",
                        help="Package name; one without a hand-written design gets a derived room. "
                             "Default: the seven hand-written packages")
    args = parser.parse_args()
    for name in args.task or ROOMS:
        print(ensure_task_context(ROOT / "tasks" / name))


if __name__ == "__main__":
    main()
