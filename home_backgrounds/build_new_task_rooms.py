"""Visual-only furnished home views for tasks 46-65.

Each task scene already carries its own functional furniture (and sometimes a wall). This layer adds the
warm off-white room shell, wood floor finish, window, daylight and room-type decoration from
build_home_rooms.py, hides the scene's own flat wall where the shell replaces it, and writes the
initial / A / B stages with an overview camera. Nothing here has colliders.
"""
import json
import sys
from pathlib import Path
from pxr import Gf, Sdf, Usd, UsdGeom
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
from build_home_rooms import HomeRoom
from scripts.task_registry import NEW_TASKS

# back wall y, decoration set, scene wall prims to hide
ROOMS = {
    "wine_bottle": (0.95, "dining", []), "toy_cleanup": (0.95, "kids", []), "plant_placement": (0.72, "living", ["/World/Window/Wall"]),
    "phone_placement": (0.95, "study", []), "lamp_dimmer": (0.95, "study", []), "knife_storage": (0.34, "kitchen", []),
    "drawer_selection": (0.95, "study", []), "tablet_stand": (0.95, "study", []), "speaker_facing": (0.64, "study", ["/World/Shelf/Wall"]),
    "magazine_placement": (0.95, "living", []), "laptop_lid": (0.95, "study", []), "plant_arrangement": (0.72, "living", ["/World/Window/Wall"]),
    "bathroom_counter": (0.30, "bath", ["/World/Vanity/Wall"]), "mail_sorting": (0.55, "entry", ["/World/ConsoleTable/Wall"]),
    "bottle_storage": (0.42, "dining", ["/World/Sideboard/Wall"]), "charging_station": (0.95, "study", []),
    "entryway_tidy": (0.64, "entry", ["/World/ConsoleTable/Wall"]), "dish_putaway": (0.58, "kitchen", ["/World/Counter/Wall"]),
    "cleaning_supplies": (0.35, "kitchen", ["/World/Counter/Wall"]), "reading_corner": (1.0, "living", []),
}


class NewTaskRoom(HomeRoom):
    def __init__(self, task, back_y, decor, hidden):
        self.decor, self.hidden = decor, hidden
        super().__init__(task, back_y)

    def room_shell(self):
        super().room_shell()
        if self.task in {"toy_cleanup", "entryway_tidy"}:
            # These overviews expose the right side of the room. Complete
            # that side so the lighting HDRI cannot appear beyond a cutaway.
            y = self.back_y
            self.quad("RightWall", [(2.55,y,0),(2.55,-3,0),
                                    (2.55,-3,2.72),(2.55,y,2.72)],
                      [(0,0),(y+3,0),(y+3,2.72),(0,2.72)],self.wall)
            self.box("RightBaseboard", (2.5225,(y-3)/2,.07),
                     (.05,y+3,.14),self.ivory)
        # The imported counter collision hulls extend slightly behind the visible
        # cabinet. A realistic 16 mm trim clears them, unlike the old 72 mm trim.
        if self.task in {"knife_storage", "bathroom_counter", "bottle_storage",
                         "dish_putaway", "cleaning_supplies"}:
            baseboard = self.stage.GetPrimAtPath("/World/HomeSet/RearBaseboard")
            baseboard.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0, self.back_y-.008, .07))
            baseboard.GetAttribute("xformOp:scale").Set(Gf.Vec3f(5.1, .016, .14))

    def furnish(self):
        y = self.back_y
        for path in self.hidden:
            over = self.stage.OverridePrim(path)
            UsdGeom.Imageable(over).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        if self.decor == "study":
            self.box("Bookcase", (-2.18, y-.35, 1.01), (.54, .57, 2.02), self.wood)
            for i, z in enumerate((.45, .94, 1.43, 1.89)):
                self.box(f"BookcaseShelf{i}", (-2.18, y-.66, z), (.51, .04, .04), self.ivory)
                for j, x in enumerate((-2.34, -2.22, -2.10)):
                    self.box(f"Book{i}_{j}", (x, y-.50, z+.12), (.07, .16, .20), [self.blue, self.sage, self.clay][(i+j) % 3])
            self.picture("Print", -1.3, y-.045, 1.84, .64, .56, self.blue)
            self.plant("Plant", 2.22, y-.31, .15, 1.1)
        elif self.decor == "living" or self.decor == "kids":
            sofa_x = -1.79 if self.task == "reading_corner" else -1.75
            self.box("SofaSeat", (sofa_x, y-.48, .36), (1.30, .59, .33), self.blue)
            self.box("SofaBack", (sofa_x, y-.18, .64), (1.30, .20, .85), self.blue)
            for i, x in enumerate((-2.22, -1.28)):
                self.box(f"SofaArm{i}", (x+sofa_x+1.75, y-.48, .47), (.22, .64, .54), self.blue)
            self.box("SofaThrow", (sofa_x-.10, y-.80, .57), (.44, .07, .055), self.cream)
            self.picture("Print", -1.75, y-.045, 1.75, .70, .50, self.sage if self.decor == "living" else self.clay)
            self.cylinder("FloorLampPole", (2.23, y-.46, .8), .015, 1.6, self.brass)
            self.cylinder("FloorLampShade", (2.23, y-.46, 1.61), .20, .25, self.cream)
            self.plant("Plant", 2.29, y-.02, .17, .93)
            if self.decor == "kids":
                for i, (x, c) in enumerate(((-2.2, self.clay), (-2.0, self.sage), (-1.8, self.blue))):
                    self.box(f"ToyBlock{i}", (x, y-1.1, .05), (.1, .1, .1), c)
        elif self.decor == "dining":
            self.box("Hutch", (-1.95, y-.28, 1.0), (1.0, .45, 2.0), self.wood)
            for i, z in enumerate((1.25, 1.6)):
                self.box(f"HutchShelf{i}", (-1.95, y-.40, z), (.94, .30, .035), self.ivory)
                for j, x in enumerate((-2.25, -1.95, -1.65)):
                    self.cylinder(f"Glass{i}_{j}", (x, y-.42, z+.07), .035, .11, self.ivory)
            self.picture("Print", -0.9, y-.045, 1.84, .60, .48, self.clay)
            self.plant("Plant", 2.22, y-.31, .15, 1.0)
        elif self.decor == "kitchen":
            self.box("KitchenUpper", (-1.95, y-.25, 1.88), (1.2, .42, .72), self.sage_dark)
            for i, x in enumerate((-2.25, -1.65)):
                self.box(f"KitchenDoor{i}", (x, y-.48, 1.88), (.56, .035, .68), self.sage)
                self.box(f"KitchenPull{i}", (x+.2, y-.51, 1.82), (.016, .035, .13), self.brass)
            self.box("KitchenBase", (-1.95, y-.32, .45), (1.2, .60, .88), self.sage)
            self.box("KitchenBaseTop", (-1.95, y-.32, .90), (1.26, .65, .045), self.marble)
            self.plant("Plant", 2.27, y-.28, .13, .85)
        elif self.decor == "bath":
            self.box("TowelRail", (-1.6, y-.06, 1.1), (.6, .03, .03), self.brass)
            self.box("Towel", (-1.6, y-.10, .85), (.5, .05, .5), self.cream)
            self.box("Cabinet", (-2.1, y-.25, .45), (.5, .45, .9), self.ivory)
            # Keep wall art above the towel rail, clear of the garden window.
            self.picture("Print", -1.6, y-.045, 1.84, .5, .4, self.blue)
            self.plant("Plant", 2.22, y-.31, .15, .8)
        elif self.decor == "entry":
            for i, x in enumerate((-1.5, -1.7, -1.9)):
                self.box(f"CoatHook{i}", (x, y-.04, 1.55), (.04, .06, .04), self.brass)
            self.box("CoatRail", (-1.7, y-.02, 1.6), (.6, .03, .06), self.wood)
            self.box("ShoeCabinet", (-2.05, y-.22, .35), (.9, .38, .7), self.ivory)
            self.picture("Print", -0.9, y-.045, 1.84, .60, .48, self.sage)
            self.plant("Plant", 2.22, y-.31, .15, 1.0)


def layouts(task):
    cfg = json.loads((ROOT / "tasks"/task/"config/task.json").read_text())["preview_camera"]
    eye = [v*1.45 for v in cfg["position"]]; eye[2] = cfg["position"][2]*1.25+0.2
    eye[0] = max(-2.2, min(2.2, eye[0])); eye[1] = max(-2.9, eye[1])   # stay inside the room shell
    target = list(cfg["target"])
    template = HERE/f"{task}_home.usda"
    layer = Sdf.Layer.FindOrOpen(str(template))
    for layout in ("initial", "A", "B"):
        target_file = HERE/f"{task}_home_{layout}.usda"
        layer.Export(str(target_file))
        out = Sdf.Layer.FindOrOpen(str(target_file))
        out.subLayerPaths = [f"../tasks/{task}/scenes/" + (f"{task}_g1.usda" if layout == "initial" else f"goal_{layout}.usda")]
        out.Save()
        stage = Usd.Stage.Open(str(target_file))
        if not stage or stage.GetCompositionErrors():
            raise RuntimeError((task, layout, stage.GetCompositionErrors() if stage else "failed"))
        stage.SetEditTarget(stage.GetRootLayer())
        camera = UsdGeom.Camera(stage.GetPrimAtPath("/World/Cameras/Overview"))
        camera.CreateFocalLengthAttr().Set(float(cfg.get("focal_length_mm", 24)))
        camera.CreateHorizontalApertureAttr().Set(15.0 * 16.0 / 9.0)
        camera.CreateVerticalApertureAttr().Set(15.0)
        transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
        camera.GetPrim().GetAttribute("xformOp:transform").Set(transform)
        stage.GetRootLayer().Save()
        target_file.write_text(target_file.read_text().rstrip()+"\n")
        print("READY", task, layout, flush=True)


if __name__ == "__main__":
    only = set(sys.argv[1:])
    for _, _, task in NEW_TASKS:
        if task not in ROOMS:
            continue
        if only and task not in only:
            continue
        back_y, decor, hidden = ROOMS[task]
        NewTaskRoom(task, back_y, decor, hidden)
        layouts(task)
