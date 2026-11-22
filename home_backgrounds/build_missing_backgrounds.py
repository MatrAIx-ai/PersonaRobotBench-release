"""Build contextual environments for tasks beyond the original 32 furnished sets.

Run with a Python interpreter that has OpenUSD available.  The generated layers
only add visual geometry, material bindings, lights and overview camera framing.
They preserve the original task scenes, including every physical wall and floor.
Every existing goal layout is included, rather than assuming two personas.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from build_home_rooms import HomeRoom
from home_backgrounds.task_scope import BACKGROUND_EXCLUSIONS, BACKGROUND_TASKS
from home_backgrounds.source_shells import SOURCE_REAR_WALLS, SOURCE_ROOM_WALLS

TASKS = [(number, alias, folder) for number, alias, folder in BACKGROUND_TASKS
         if number > 12 and not 46 <= number <= 65]
SKIP = {"Looks", "Lights", "Cameras", "PhysicsScene", "Floor", "GroundPlane",
        "Materials"}
THEMES = {
    "book_organization": "study", "table_tennis": "sport",
    "container_stacking": "kitchen", "drawer_organizer": "office",
    "breakfast_preparation": "kitchen", "beverage_selection": "dining",
    "product_photography": "studio", "xylophone_performance": "music",
    "walking_companion": "corridor", "tree_drawing": "studio",
    "vacuum_cleaning": "living", "serving_tray_loading": "dining",
    "object_inspection": "laboratory", "part_retrieval": "workshop",
    "fan_adjustment": "living", "modular_disassembly": "workshop",
    "object_search": "office", "greeting": "entry",
    "part_measurement": "laboratory", "vegetable_cooking": "kitchen",
    "door_assistance": "entry", "tool_handover": "workshop",
    "ergonomic_part_delivery": "workshop", "workstation_cleanup": "workshop",
    "cnc_unloading": "workshop", "fridge_organization": "kitchen",
    "workout_setup": "sport", "car_key_placement": "entry",
    "bed_arrangement": "bedroom", "window_blind": "living",
    "tool_pegboard_setup": "workshop", "tabletop_transfer": "laboratory",
    "transport_orientation": "laboratory", "lifted_transfer": "laboratory",
    "cup_grasp": "laboratory",
    "marking_tool_preparation": "workshop", "hardhat_selection": "workshop",
    "auxiliary_table": "workshop", "wrench_orientation": "workshop",
    "fastener_sorting": "workshop", "mirror_adjustment": "bedroom",
    "curtain_positioning": "living", "pet_feeding_setup": "living",
    "laundry_airer_setup": "laundry", "serving_cart_setup": "dining",
    "monitor_adjustment": "office", "microphone_positioning": "music",
    "document_camera_setup": "office", "presentation_kit_preparation": "office",
    "bench_vise_setup": "workshop", "drill_press_setup": "workshop",
    "inspection_turntable_setup": "laboratory", "socket_set_preparation": "workshop",
    "jar_sorting": "kitchen", "waste_sorting": "kitchen",
    "laundry_sorting": "laundry", "child_pet_safety": "kitchen",
    "monitor_height": "office", "lunch_packing": "kitchen",
    "dish_separation": "kitchen", "cutting_station": "kitchen",
    "pantry_loading": "kitchen", "tea_service": "dining",
    "scent_shelf": "bathroom", "figurine_display": "living",
    "table_clearing": "dining", "carrying_trips": "dining",
    "approach_side": "office", "cabinet_closing": "kitchen",
    "hallway_pickup": "entry", "stove_setup": "kitchen",
    "mug_storage": "kitchen",
}


def values(bounds):
    return [list(map(float, bounds.GetMin())), list(map(float, bounds.GetMax()))]


def source_scenes(folder):
    scenes = ROOT / "tasks" / folder / "scenes"
    return {"initial": scenes / f"{folder}_g1.usda",
            **{path.stem.removeprefix("goal_"): path
               for path in sorted(scenes.glob("goal_*.usda"))}}


def inspect_scenes(folder):
    """Union all layouts; separate existing room shell from action geometry."""
    action, full, robot = Gf.Range3d(), Gf.Range3d(), Gf.Range3d()
    original_walls = {}
    sources = {}
    for layout, path in source_scenes(folder).items():
        stage = Usd.Stage.Open(str(path))
        if not stage or stage.GetCompositionErrors():
            raise RuntimeError(f"Cannot compose {path}")
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                                  [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        for prim in stage.GetPrimAtPath("/World").GetChildren():
            if prim.GetName() in SKIP:
                continue
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if bounds.IsEmpty():
                continue
            full.UnionWith(bounds)
            if prim.GetName() == "Robot":
                robot.UnionWith(bounds)
            elif prim.GetName() == "Background":
                for wall in Usd.PrimRange(prim):
                    if wall.IsA(UsdGeom.Gprim):
                        original_walls[str(wall.GetPath())] = values(
                            cache.ComputeWorldBound(wall).ComputeAlignedRange())
            elif folder in SOURCE_ROOM_WALLS:
                for child in Usd.PrimRange(prim):
                    if not child.IsA(UsdGeom.Gprim):
                        continue
                    bounds = cache.ComputeWorldBound(child).ComputeAlignedRange()
                    if str(child.GetPath()) in SOURCE_ROOM_WALLS[folder]:
                        original_walls[str(child.GetPath())] = values(bounds)
                    else:
                        action.UnionWith(bounds)
            else:
                action.UnionWith(bounds)
        sources[layout] = {"path": str(path.relative_to(ROOT)),
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if action.IsEmpty() or robot.IsEmpty():
        raise RuntimeError(f"Missing task or robot geometry: {folder}")
    return {"action": values(action), "all": values(full), "robot": values(robot),
            "original_walls": original_walls, "sources": sources}


class ContextRoom(HomeRoom):
    """Share the original visual palette, with clearance-aware room dimensions."""

    def __init__(self, number, folder):
        self.task, self.number, self.theme = folder, number, THEMES[folder]
        self.info = inspect_scenes(folder)
        self.low, self.high = self.info["action"]
        robot_low, robot_high = self.info["robot"]
        self.min_x = min(self.low[0], robot_low[0])
        self.max_x = max(self.high[0], robot_high[0])
        self.wall_bounds = [bounds for path, bounds in self.info["original_walls"].items()
                            if path in SOURCE_REAR_WALLS.get(folder, self.info["original_walls"])]
        self.back_y = (min(bounds[0][1] for bounds in self.wall_bounds)
                       if self.wall_bounds else max(self.high[1], robot_high[1]) + .85)
        if folder == "carrying_trips":
            # The dining table extends behind the counter's short wall. Add a
            # full room wall behind both, preserving the counter wall in place.
            self.back_y = max(self.high[1], *(bounds[1][1] for bounds in self.wall_bounds)) + .25
        self.left = min(self.min_x - 1.32, -2.55)
        self.right = max(self.max_x + 1.32, 2.55)
        if folder == "approach_side":
            # Its two original physical walls stay visible. View their open
            # side, with the camera inside the larger visual office shell.
            self.right = max(self.right, 6.5)
        self.front = min(self.low[1], robot_low[1]) - 3.4
        self.height = max(2.75, self.high[2] + .3)
        self.window_side = ("left" if self.theme in {"sport", "workshop", "laboratory", "living", "bedroom"}
                            else "right") if not self.wall_bounds else None
        self.output = HERE / f"{folder}_home.usda"
        self.stage = Usd.Stage.CreateNew(str(self.output))
        self.stage.GetRootLayer().subLayerPaths = [f"../tasks/{folder}/scenes/{folder}_g1.usda"]
        self.stage.SetDefaultPrim(self.stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(self.stage, "Z")
        UsdGeom.SetStageMetersPerUnit(self.stage, 1)
        UsdGeom.Xform.Define(self.stage, "/World/HomeSet")
        UsdGeom.Xform.Define(self.stage, "/World/HomeLooks")
        self.setup_materials()
        if self.theme == "bathroom":
            self.floor_mat = self.marble
        if self.theme in {"workshop", "laboratory"}:
            self.floor_mat = self.textured("ConcreteFloor", "concrete_floor_painted.jpg", rough=.8)
            texture=UsdShade.Shader(self.stage.GetPrimAtPath("/World/HomeLooks/ConcreteFloor/Texture"))
            if self.theme=="laboratory":
                scale,bias=.10,(.58,.60,.61)
            else:
                scale,bias=.30,(.28,.30,.31)
            texture.CreateInput("scale",Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(scale,scale,scale,1))
            texture.CreateInput("bias",Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*bias,0))
        self.steel = self.solid("PowderCoatedSteel", (.24, .28, .31), .43, .25)
        self.fabric = self.solid("LinenFabric", (.60, .65, .62), .95)
        self.paper = self.solid("Paper", (.92, .91, .85), .85)
        self.light_panel = self.solid("LightPanel", (.96, .94, .86), .5)
        if self.theme == "corridor":
            self.corridor()
        else:
            self.room_shell()
            self.furnish()
        self.lights()
        self.camera()
        self.stage.GetRootLayer().customLayerData = {
            "purpose": "Visual-only contextual background; original task physics preserved.",
            "task_id": number,
            "environment_theme": self.theme,
            "generated_by": "home_backgrounds/build_missing_backgrounds.py",
            "floor_finish": "Visual mesh at z=0.003; original floor supports physics.",
            "original_walls": "Retained; only visible material bindings may be refinished.",
            "all_layout_clearance": "Decor placed outside union of task action bounds.",
        }
        self.save(self.stage)
        self.layout_paths = self.layouts()

    @staticmethod
    def save(stage):
        if stage.GetCompositionErrors():
            raise RuntimeError(stage.GetCompositionErrors())
        path = Path(stage.GetRootLayer().realPath)
        stage.GetRootLayer().Save()
        path.write_text(path.read_text().rstrip() + "\n")

    def box(self, name, xyz, size, material):
        """Bevel small furniture edges and author metre-scaled UVs explicitly."""
        half = [value / 2 for value in size]
        bevel = min(.008, min(size) * .12)
        corners = list(itertools.product((-1, 1), repeat=3))

        def corner(sign, axis):
            return [sign[i] * (half[i] if i == axis else half[i] - bevel)
                    for i in range(3)]

        faces = []
        for axis in range(3):
            others = [i for i in range(3) if i != axis]
            for sign in (-1, 1):
                points = []
                for first, second in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    signs = [0, 0, 0]
                    signs[axis], signs[others[0]], signs[others[1]] = sign, first, second
                    points.append(corner(signs, axis))
                faces.append(points)
        for first, second in itertools.combinations(range(3), 2):
            remaining = 3 - first - second
            for a, b in itertools.product((-1, 1), repeat=2):
                signs = [0, 0, 0]
                signs[first], signs[second] = a, b
                signs[remaining] = -1
                p0, p1 = corner(signs, first), corner(signs, second)
                signs[remaining] = 1
                faces.append([p0, p1, corner(signs, second), corner(signs, first)])
        for signs in corners:
            faces.append([corner(signs, axis) for axis in range(3)])
        points, counts, indices, uv = [], [], [], []
        for face in faces:
            normal = Gf.Cross(Gf.Vec3d(*face[1]) - Gf.Vec3d(*face[0]),
                              Gf.Vec3d(*face[2]) - Gf.Vec3d(*face[0]))
            center = sum((Gf.Vec3d(*p) for p in face), Gf.Vec3d(0)) / len(face)
            if Gf.Dot(normal, center) < 0:
                face.reverse()
            axis = max(range(3), key=lambda i: abs(normal[i]))
            axes = [i for i in range(3) if i != axis]
            counts.append(len(face))
            for point in face:
                indices.append(len(points))
                points.append(Gf.Vec3f(*point))
                uv.append(Gf.Vec2f(point[axes[0]], point[axes[1]]))
        mesh = UsdGeom.Mesh.Define(self.stage, "/World/HomeSet/" + name)
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray,
            UsdGeom.Tokens.faceVarying).Set(uv)
        self.bind(mesh.GetPrim(), material)
        return mesh

    def floor(self):
        # A single UV-mapped finish leaves the floor collision geometry untouched.
        material = self.floor_mat
        left,right,front=self.left-8,self.right+8,min(self.front,-12)
        self.quad("OakFloor", [(left,front,.003),(right,front,.003),
                              (right,self.back_y+.3,.003),(left,self.back_y+.3,.003)],
                  [(0,0),((right-left)/1.65,0),
                   ((right-left)/1.65,(self.back_y-front+.3)/1.65),
                   (0,(self.back_y-front+.3)/1.65)], material)

    def room_shell(self):
        y, h = self.back_y, max(8., self.height)
        self.floor()
        for path in self.info["original_walls"]:
            self.bind(self.stage.GetPrimAtPath(path), self.wall)
        if self.task == "carrying_trips":
            self.vertical("RearRoomWall", self.left, self.right, y, 0, h, self.wall)
        elif self.wall_bounds:
            left = min(bounds[0][0] for bounds in self.wall_bounds)
            right = max(bounds[1][0] for bounds in self.wall_bounds)
            top = max(bounds[1][2] for bounds in self.wall_bounds)
            self.vertical("RearWallLeftExtension", self.left, left-.0025, y, 0, h, self.wall)
            self.vertical("RearWallRightExtension", right+.0025, self.right, y, 0, h, self.wall)
            if h > top+.012:
                self.vertical("RearWallUpperExtension", left, right, y, top+.0025, h, self.wall)
            # Backing closes narrow expansion joints without touching a physical wall.
            rear=max(bounds[1][1] for bounds in self.wall_bounds)+.012
            self.vertical("RearWallJointBacking",self.left,self.right,rear,0,h,self.wall)
        else:
            if self.window_side=="left":
                w0,w1=max(self.min_x-1.14,self.left+.1),self.min_x-.16
            else:
                w0,w1=self.max_x+.16,min(self.max_x+1.14,self.right-.1)
            self.vertical("RearWallLeft", self.left, w0, y, 0, h, self.wall)
            self.vertical("RearWallRight", w1, self.right, y, 0, h, self.wall)
            self.vertical("RearWallBelowWindow", w0, w1, y, 0, 1.30, self.wall)
            self.vertical("RearWallAboveWindow", w0, w1, y, 2.35, h, self.wall)
            # Oversize the outdoor image behind the opening: an oblique camera
            # must not see the unrelated lighting HDRI along a window edge.
            view=self.vertical("GardenThroughWindow",w0-.30,w1+.30,y+.12,1.0,2.65,self.garden)
            UsdGeom.PrimvarsAPI(view).GetPrimvar("st").Set(
                [Gf.Vec2f(.31,.27),Gf.Vec2f(.57,.27),Gf.Vec2f(.57,.70),Gf.Vec2f(.31,.70)])
            for label, x in (("Left", w0), ("Right", w1), ("Mullion", (w0+w1)/2)):
                self.box("Window"+label, (x, y-.035, 1.825), (.035, .065, 1.09), self.ivory)
            for label, z in (("Bottom", 1.3), ("Top", 2.35)):
                self.box("Window"+label, ((w0+w1)/2, y-.035, z), (w1-w0+.06, .065, .04), self.ivory)
            self.box("WindowSill", ((w0+w1)/2, y-.08, 1.28), (w1-w0+.15, .20, .04), self.wood)
        # The overview camera is inside this room. Long side walls and floor
        # coverage prevent the lighting HDRI from appearing around a cutaway set.
        side_front = min(-12., self.front)
        self.quad("LeftWall", [(self.left, side_front, 0), (self.left, y, 0),
                               (self.left, y, h), (self.left, side_front, h)],
                  [(0,0), (y-side_front,0), (y-side_front,h), (0,h)], self.wall)
        self.quad("RightWall",[(self.right,y,0),(self.right,side_front,0),
                               (self.right,side_front,h),(self.right,y,h)],
                  [(0,0),(y-side_front,0),(y-side_front,h),(0,h)],self.wall)
        if self.task in SOURCE_ROOM_WALLS:
            # Source counters/vanities meet their walls; do not push a trim
            # strip through their rear feet or cabinet backs.
            for name,start,end in (("Left",self.left,self.min_x-.012),
                                   ("Right",self.max_x+.012,self.right)):
                self.box("RearBaseboard"+name, ((start+end)/2,y-.032,.065),
                         (end-start,.05,.12),self.ivory)
        else:
            self.box("RearBaseboard", ((self.left+self.right)/2, y-.032, .065),
                     (self.right-self.left, .05, .12), self.ivory)
        self.box("LeftBaseboard", (self.left+.028, (side_front+y)/2, .065),
                 (.045, y-side_front, .12), self.ivory)
        self.box("RightBaseboard", (self.right-.028, (side_front+y)/2, .065),
                 (.045,y-side_front,.12),self.ivory)
        self.box("RearCornice", ((self.left+self.right)/2, y-.043, h-.065),
                 (self.right-self.left, .075, .065), self.ivory)

    def cabinet(self, prefix, x, y, width=.84, height=.9, workshop=False):
        body = self.steel if workshop else self.wood
        front = self.blue if workshop else self.sage
        self.box(prefix+"Body", (x,y,height/2+.055), (width,.48,height-.11), body)
        self.box(prefix+"Top", (x,y,height+.015), (width+.045,.53,.045),
                 self.wood if workshop else self.marble)
        for i, z in enumerate((height*.32, height*.67)):
            self.box(prefix+f"Drawer{i}", (x,y-.253,z), (width-.05,.035,height*.29), front)
            self.box(prefix+f"Pull{i}", (x,y-.29,z+.035), (width*.31,.028,.025),
                     self.steel if workshop else self.brass)
        for i, side in enumerate((-.36,.36)):
            self.box(prefix+f"Foot{i}", (x+width*side,y,.045), (.055,.39,.09), self.ink)
        return height+.04

    def bookcase(self, prefix, x, y, width=.68):
        self.box(prefix+"Back", (x,y+.21,1.0), (width,.035,1.96), self.wood)
        for label, offset in (("Left", -width/2+.018), ("Right", width/2-.018)):
            self.box(prefix+label, (x+offset,y,1.0), (.036,.46,2.0), self.wood)
        for i,z in enumerate((.06,.49,.94,1.39,1.96)):
            self.box(prefix+f"Shelf{i}", (x,y,z), (width,.47,.035), self.wood)
            if i == 4:
                continue
            for j in range(4):
                bx = x-width*.35+j*width*.19
                height = (.24,.30,.27,.32)[(i+j)%4]
                material = (self.blue,self.clay,self.sage,self.cream)[(i+j)%4]
                self.box(prefix+f"Book{i}_{j}", (bx,y-.085,z+.022+height/2),
                         (.074,.24,height), material)
                self.box(prefix+f"BookSpine{i}_{j}", (bx,y-.210,z+height*.75),
                         (.045,.012,.026), self.ivory)

    def sofa(self, prefix, x, y, width=.94):
        self.box(prefix+"Base", (x,y,.265), (width,.64,.33), self.wood)
        self.box(prefix+"Seat", (x,y-.04,.475), (width-.1,.54,.14), self.fabric)
        self.box(prefix+"Back", (x,y+.235,.68), (width,.18,.62), self.fabric)
        for i, side in enumerate((-1,1)):
            self.box(prefix+f"Arm{i}", (x+side*(width/2-.06),y,.54), (.12,.67,.35), self.fabric)
            self.box(prefix+f"Foot{i}", (x+side*(width/2-.13),y,.065), (.065,.48,.13), self.wood)
        self.box(prefix+"Cushion", (x+.14,y+.10,.68), (.28,.16,.25), self.cream)

    def task_panel(self, prefix, x, y, z, workshop=False):
        self.picture(prefix, x, y, z, .63, .56, self.blue if workshop else self.sage)
        if workshop:
            for i in range(5):
                self.box(prefix+f"DiagramLine{i}", (x-.16+i*.08,y-.047,z),
                         (.006,.004,.30-.035*i), self.ivory)

    def furnish(self):
        # Every furniture module remains completely outside the task/robot X union.
        left_x, right_x = self.min_x-.66, self.max_x+.64
        y = self.back_y-.39
        theme = self.theme
        if theme in {"study", "office", "studio", "music"}:
            self.bookcase("Storage", left_x, y, .76)
            self.cabinet("Sideboard", right_x, y, .80, .79)
            self.plant("SideboardPlant", right_x+.16,y,.99,.8)
            self.task_panel("WallPrint", left_x,self.back_y-.04,2.31)
            if theme in {"studio", "music"} and self.window_side!="right":
                # Absorber frames with visible slats distinguish creative spaces.
                for i in range(5):
                    self.box(f"AcousticSlat{i}", (right_x-.26+i*.13,self.back_y-.09,1.90),
                             (.068,.065,.64), self.wood)
            elif self.window_side!="right":
                self.task_panel("OfficeBoard", right_x,self.back_y-.04,1.87)
        elif theme in {"workshop", "laboratory"}:
            self.cabinet("ToolStorage", left_x,y,.83,.92,True)
            self.cabinet("SupplyStorage", right_x,y,.80,.92,True)
            if self.window_side!="left":
                self.task_panel("TechnicalDrawing",left_x,self.back_y-.04,1.80,True)
            # Open supply shelving and small closed bins, away from all task items.
            for i,z in enumerate((1.30,1.68,2.07)):
                self.box(f"SupplyShelf{i}",(right_x,y+.05,z),(.79,.35,.035),self.steel)
                for j in range(3):
                    self.box(f"SupplyBin{i}_{j}",(right_x-.23+j*.23,y-.025,z+.105),
                             (.19,.23,.17),(self.blue,self.ivory,self.sage)[(i+j)%3])
                    self.box(f"SupplyLabel{i}_{j}",(right_x-.23+j*.23,y-.147,z+.115),
                             (.115,.008,.045),self.paper)
            if theme == "laboratory":
                self.box("LabSplashPanel",(left_x,self.back_y-.036,1.24),(.86,.035,.33),self.ivory)
                for i in range(3):
                    self.cylinder(f"LabSupplyJar{i}",(left_x-.24+i*.24,y,1.06),.055,.19,self.ivory)
                    self.cylinder(f"LabSupplyLid{i}",(left_x-.24+i*.24,y,1.165),.057,.024,self.blue)
        elif theme in {"kitchen", "dining"}:
            self.cabinet("KitchenBase",left_x,y,.86,.91)
            self.box("KitchenUpperBody",(left_x,y+.10,1.91),(.87,.30,.69),self.wood)
            for i in (-1,1):
                x=left_x+i*.215
                self.box(f"KitchenUpperDoor{i+1}",(x,y-.065,1.91),(.407,.036,.65),self.sage)
                self.box(f"KitchenUpperPull{i+1}",(x-i*.145,y-.098,1.84),(.017,.031,.14),self.brass)
            self.cabinet("DiningSideboard",right_x,y,.81,.88)
            for i in range(3):
                self.cylinder(f"StorageCanister{i}",(right_x-.23+i*.23,y,1.03),.068,.23,self.ivory)
                self.cylinder(f"StorageCanisterLid{i}",(right_x-.23+i*.23,y,1.16),.071,.026,self.wood)
            self.plant("KitchenPlant",left_x+.19,y,1.09,.6)
            if self.window_side!="right":
                self.task_panel("DiningPrint",right_x,self.back_y-.04,1.89)
        elif theme == "laundry":
            self.cabinet("LaundryCabinet",right_x,y,.80,.9)
            if self.task == "laundry_sorting":
                # The source already has a washer; add storage alongside it.
                self.cabinet("LaundryStorage",left_x,y,.80,.9)
                for i,z in enumerate((1.32,1.72)):
                    self.box(f"LinenShelf{i}",(left_x,y+.045,z),(.80,.37,.035),self.wood)
                    for j in range(3):
                        self.box(f"LinenStack{i}_{j}",(left_x,y,z+.052+j*.06),(.53,.31,.056),
                                 (self.ivory,self.sage,self.cream)[j])
            else:
                self.box("LaundryAppliance",(left_x,y,.475),(.80,.58,.91),self.ivory)
                self.cylinder("WasherDoorRim",(left_x,y-.312,.43),.225,.042,self.steel,90)
                self.cylinder("WasherDoorGlass",(left_x,y-.340,.43),.18,.04,self.blue,90)
                self.box("WasherControls",(left_x,y-.316,.82),(.67,.034,.105),self.cream)
            for i in range(3):
                self.box(f"FoldedTowel{i}",(right_x,y,.96+i*.052),(.51,.35,.048),
                         (self.ivory,self.sage,self.cream)[i])
            if self.window_side!="right":
                self.task_panel("LaundryPrint",right_x,self.back_y-.04,1.89)
        elif theme == "bathroom":
            # The original vanity, basin and operable mirror cabinet remain
            # the task focus; add matching towel and linen storage beside it.
            self.cabinet("BathroomStorage",left_x,y,.78,.86)
            self.cabinet("LinenCabinet",right_x,y,.78,.86)
            self.plant("BathroomPlant",left_x+.15,y,1.06,.65)
            for i,z in enumerate((1.28,1.70)):
                self.box(f"BathroomShelf{i}",(right_x,y+.04,z),(.79,.35,.035),self.wood)
                for j in range(3):
                    self.box(f"BathroomTowel{i}_{j}",(right_x,y-.01,z+.045+j*.052),(.48,.29,.048),
                             (self.ivory,self.sage,self.cream)[j])
            self.task_panel("BathroomPrint",left_x,self.back_y-.04,1.88)
        elif theme == "bedroom":
            self.cabinet("Dresser",left_x,y,.85,.84)
            self.plant("BedroomPlant",left_x+.16,y,1.04,.65)
            if self.window_side!="left":
                self.task_panel("BedroomPrint",left_x,self.back_y-.04,1.80)
            self.box("WardrobeBody",(right_x,y,1.10),(.86,.51,2.20),self.wood)
            for i in (-1,1):
                self.box(f"WardrobeDoor{i+1}",(right_x+i*.212,y-.274,1.12),(.40,.035,2.10),self.ivory)
                self.box(f"WardrobePull{i+1}",(right_x+i*.052,y-.310,1.12),(.02,.033,.25),self.brass)
        elif theme == "entry":
            self.cabinet("EntryShoeCabinet",left_x,y,.82,.77)
            self.box("CoatRail",(left_x,self.back_y-.061,1.82),(.77,.055,.12),self.wood)
            for i in range(4):
                self.sphere(f"CoatHook{i}",(left_x-.27+i*.18,self.back_y-.114,1.80),(.021,.037,.022),self.brass)
            self.cabinet("EntryConsole",right_x,y,.79,.89)
            if self.window_side!="right":
                self.task_panel("EntryPrint",right_x,self.back_y-.04,1.80)
            self.plant("EntryPlant",right_x+.18,y,1.10,.7)
        elif theme == "sport":
            self.box("SportsBenchSeat",(left_x,y,.48),(.88,.47,.065),self.wood)
            for i in (-1,1):
                self.box(f"SportsBenchLeg{i+1}",(left_x+i*.30,y,.24),(.065,.39,.48),self.steel)
            self.box("EquipmentRackBack",(right_x,y+.20,1.09),(.83,.05,1.72),self.wood)
            for i,z in enumerate((.33,.71,1.09,1.47,1.84)):
                self.box(f"EquipmentRackShelf{i}",(right_x,y,z),(.84,.47,.035),self.steel)
            for i in range(3):
                self.cylinder(f"RolledMat{i}",(right_x-.24+i*.24,y,.95),.075,.40,
                              (self.sage,self.blue,self.clay)[i])
            if self.window_side!="left":
                self.task_panel("SportsPrint",left_x,self.back_y-.04,1.84)
        else:
            self.sofa("ReadingChair",left_x,y-.045,.91)
            if self.window_side!="left" and self.task!="window_blind":
                self.task_panel("LivingPrint",left_x,self.back_y-.04,1.85)
            self.bookcase("LivingShelf",right_x,y,.73)
            if self.task == "pet_feeding_setup":
                self.box("PetBedFrame",(left_x,y-.77,.105),(.82,.57,.18),self.wood)
                self.box("PetBedCushion",(left_x,y-.77,.22),(.74,.49,.10),self.fabric)
        # The wall hardware is separate from fixtures that a task may manipulate.
        if self.min_x-self.left > 1.1:
            self.box("WallSwitch",(left_x-.28,self.back_y-.032,1.23),(.072,.020,.105),self.ivory)

    def corridor(self):
        """Decorate the existing corridor without replacing its physical walls."""
        self.left,self.right,self.back_y,self.front,self.height=-1.6,1.6,4.35,-5.3,2.4
        self.floor()
        for wall in ("CorridorWall0","CorridorWall1","MeetingRoomBack"):
            self.bind(self.stage.GetPrimAtPath("/World/"+wall),self.wall)
        self.vertical("CorridorBackFinish",-1.60,1.60,4.35,0,8,self.wall)
        for side in (-1,1):
            self.quad(f"CorridorSideFinish{side+1}",
                      [(side*1.603,-12,0),(side*1.603,4.35,0),
                       (side*1.603,4.35,8),(side*1.603,-12,8)],
                      [(0,0),(16.35,0),(16.35,8),(0,8)],self.wall)
            x=side*1.585
            for segment,(start,end) in enumerate(((-2.18,2.925),(3.075,4.345))):
                self.box(f"CorridorBaseboard{side+1}_{segment}",(x,(start+end)/2,.069),
                         (.035,end-start,.13),self.ivory)
            self.box(f"CorridorDadoRail{side+1}",(x,1.0825,.93),(.034,6.525,.045),self.wood)
            for i,y in enumerate((-.95,.60,2.12,3.69)):
                self.box(f"CorridorFrame{side+1}_{i}",(side*1.568,y,1.73),(.035,.58,.52),self.wood)
                self.box(f"CorridorArt{side+1}_{i}",(side*1.544,y,1.73),(.01,.51,.45),
                         (self.sage,self.blue,self.clay,self.cream)[i])
        self.box("MeetingRoomBaseboard",(0,4.33,.065),(3.12,.04,.12),self.ivory)
        self.picture("MeetingRoomPrint",0,4.32,1.76,.87,.64,self.blue)

    def lights(self):
        # Existing light transforms and physics remain untouched; adjust light output only.
        ambient=UsdLux.DomeLight.Define(self.stage,"/World/Lights/Ambient")
        ambient.CreateIntensityAttr().Set(340)
        ambient.CreateTextureFileAttr().Set(Sdf.AssetPath("textures/hd/residential_garden_4k.hdr"))
        for name,position,intensity,size,color in (
            ("SoftInteriorFill",(0,min(-1.9,self.low[1]-.65),self.height-.3),1700,(3.6,2.2),(1,.96,.91)),
            ("WindowLight",(self.right-.5,self.back_y-.15,self.height-.4),1150,(1.35,1.25),(.92,.96,1))):
            light=UsdLux.RectLight.Define(self.stage,"/World/HomeSet/"+name)
            light.CreateIntensityAttr(intensity)
            light.CreateWidthAttr(size[0]);light.CreateHeightAttr(size[1])
            light.CreateColorAttr(Gf.Vec3f(*color))
            eye=Gf.Vec3d(*position)
            target=Gf.Vec3d((self.min_x+self.max_x)/2,(self.low[1]+self.high[1])/2,.6)
            light.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye,target,Gf.Vec3d(0,0,1)).GetInverse())

    def camera(self):
        robot_low,robot_high=self.info["robot"]
        # Framing uses all task/persona geometry; a common camera aids comparison.
        lo=Gf.Vec3d(min(self.min_x-.38,-1.22),min(self.low[1],robot_low[1])-.18,0)
        hi=Gf.Vec3d(max(self.max_x+.38,1.22),max(self.high[1],robot_high[1],self.back_y-.30),max(self.high[2]+.12,2.05))
        if self.theme=="corridor":
            lo=Gf.Vec3d(-1.6,-1.28,0);hi=Gf.Vec3d(1.6,4.35,2.4)
            eye=Gf.Vec3d(0,-3.8,2.25)
            target=Gf.Vec3d(0,1.5,1.0)
            direction=(eye-target).GetNormalized()
        else:
            direction=(Gf.Vec3d(1.,-.08,.30) if self.task=="approach_side"
                       else Gf.Vec3d(.31,-.92,.24)).GetNormalized()
            target=(lo+hi)/2
        forward=-direction
        right=Gf.Cross(forward,Gf.Vec3d(0,0,1)).GetNormalized()
        up=Gf.Cross(right,forward).GetNormalized()
        focal,aperture_x,aperture_y=(18. if self.theme=="corridor" else 24.),36.,20.25
        tan_x,tan_y=aperture_x/(2*focal),aperture_y/(2*focal)
        distance=0.
        for xyz in itertools.product(*[(lo[i],hi[i]) for i in range(3)]):
            delta=Gf.Vec3d(*xyz)-target
            offset=Gf.Dot(delta,forward)
            distance=max(distance,abs(Gf.Dot(delta,right))/(tan_x*.91)-offset,
                         abs(Gf.Dot(delta,up))/(tan_y*.88)-offset)
        if self.theme!="corridor":
            eye=target+direction*distance
        camera=UsdGeom.Camera.Define(self.stage,"/World/Cameras/Overview")
        camera.CreateFocalLengthAttr(focal)
        camera.CreateHorizontalApertureAttr(aperture_x)
        camera.CreateVerticalApertureAttr(aperture_y)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.05,200))
        transform=Gf.Matrix4d().SetLookAt(eye,target,Gf.Vec3d(0,0,1)).GetInverse()
        xform=UsdGeom.Xformable(camera)
        xform.ClearXformOpOrder()
        existing=camera.GetPrim().GetAttribute("xformOp:transform")
        if existing:
            existing.Set(transform)
            xform.SetXformOpOrder([UsdGeom.XformOp(existing)])
        else:
            xform.AddTransformOp().Set(transform)
        self.camera_data={"eye":list(eye),"target":list(target),"focal_length_mm":focal,
                          "aperture_mm":[aperture_x,aperture_y],"framing_bounds":[list(lo),list(hi)]}

    def layouts(self):
        outputs={}
        for layout,path in source_scenes(self.task).items():
            output=HERE/f"{self.task}_home_{layout}.usda"
            self.stage.GetRootLayer().Export(str(output))
            layer=Sdf.Layer.FindOrOpen(str(output))
            layer.subLayerPaths=["../"+str(path.relative_to(ROOT))]
            layer.Save()
            stage=Usd.Stage.Open(layer)
            self.save(stage)
            outputs[layout]=str(output.relative_to(ROOT))
        return outputs

    def manifest_record(self):
        return {"task_id":self.number,"folder":self.task,"theme":self.theme,
                "template":str(self.output.relative_to(ROOT)),"layouts":self.layout_paths,
                "source_geometry":self.info,"camera":self.camera_data,
                "visual_only":True,"original_visibility_overrides":[],
                "original_material_overrides":list(self.info["original_walls"])
                    +(["/World/CorridorWall0","/World/CorridorWall1","/World/MeetingRoomBack"]
                      if self.theme=="corridor" else []),
                "floor_finish_prims":["/World/HomeSet/OakFloor"],
                "physics_execution_validated":False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="*",help="Optional task numbers, aliases or folders.")
    args=parser.parse_args()
    selected=set(args.tasks)
    known={str(value) for item in TASKS for value in item}
    if selected-known:
        parser.error("Not a missing-background task: "+", ".join(sorted(selected-known)))
    manifest_path=HERE/"missing_backgrounds_manifest.json"
    manifest=json.loads(manifest_path.read_text()) if selected and manifest_path.exists() else {"schema_version":1,"tasks":[]}
    current_folders={folder for _,_,folder in TASKS}
    records={record["folder"]:record for record in manifest["tasks"]
             if record["folder"] in current_folders}
    for number,alias,folder in TASKS:
        if selected and not selected.intersection({str(number),alias,folder}):
            continue
        room=ContextRoom(number,folder)
        records[folder]=room.manifest_record()
        print("BUILT",number,folder,room.theme,"layouts",','.join(room.layout_paths),flush=True)
    manifest.update({"generator":"home_backgrounds/build_missing_backgrounds.py",
                     "purpose":"Additive visual environments; no task geometry or physics edits.",
                     "background_exclusions":BACKGROUND_EXCLUSIONS,
                     "tasks":sorted(records.values(),key=lambda row:row["task_id"])})
    manifest_path.write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    main()
