"""Entryway along one wall, left to right: wall cubby, upper shelf, umbrella stand, console table, bench; a side
wall closes it right of the bench. Cubby and shelf hang at counter height and nothing hangs over the bench.
The umbrella stand stands out from the wall in front of the shelf, a slim stand set into the floor so its rim
is 0.45 m high, on a drip tray. The full-size umbrella stands on a boot tray in front of the console table,
hook toward the table top, with a clip on the right of its crook; the hat lies on the table and the handbag
stands on a low shoe cabinet between the table and the umbrella stand."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from pxr import Gf, UsdGeom
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
UMBRELLA_LENGTH = 0.80
UMBRELLA_MESH_HEIGHT = 0.1569
STAND_SCALE = 0.60
CUBBY_SCALE = 1.15
CUBBY_DEPTH_SCALE = 1.2


class EntrywayBuilder(Builder):
    def apply_realism(self):
        super().apply_realism()
        model = UsdGeom.Xform(self.stage.GetPrimAtPath("/World/Objects/Umbrella/Model"))
        if model:
            model.GetOrderedXformOps()[0].Set(Gf.Vec3d(0, 0, -UMBRELLA_LENGTH))
            model.AddScaleOp().Set(Gf.Vec3f(1.5, 2.5, UMBRELLA_LENGTH/UMBRELLA_MESH_HEIGHT))
        stand = UsdGeom.Xform(self.stage.GetPrimAtPath("/World/UmbrellaStand/Model"))
        if stand:
            stand.AddScaleOp().Set(Gf.Vec3f(STAND_SCALE, STAND_SCALE, 1.0))
        cubby = UsdGeom.Xform(self.stage.GetPrimAtPath("/World/Cubby/Model"))
        if cubby:
            cubby.AddScaleOp().Set(Gf.Vec3f(CUBBY_SCALE, CUBBY_DEPTH_SCALE, CUBBY_SCALE))


builder = EntrywayBuilder(HERE)

def scene(b):
    cfg = b.config
    b.table("/World/ConsoleTable", (0, 0, 0), 1.0, 0.4, 0.78, "darkwood", "darkwood")
    b.cube("/World/ConsoleTable/Wall", (-0.285, 0.285, 1.2), (4.63, 0.06, 2.4), "cream", True)
    b.cube("/World/SideWall", (2.01, -0.0675, 1.2), (0.06, 0.765, 2.4), "cream", True)
    b.xform("/World/UmbrellaStand", (-0.95, -0.762, -0.253))
    b.cylinder("/World/UmbrellaStand/Floor", (0, 0, 0.095), 0.08*STAND_SCALE, 0.01, "metal", True)
    b.ring("/World/UmbrellaStand", (0, 0, 0.40), 0.07*STAND_SCALE, 0.60, "metal", 20, 0.008)
    b.cylinder("/World/UmbrellaStand/Base", (0, 0, 0.045), 0.10*STAND_SCALE, 0.09, "metal", True)
    b.cube("/World/DripTray", (-0.875, -0.762, 0.015), (0.49, 0.34, 0.03), "darkwood", True)
    b.xform("/World/UmbrellaTray", (0.25, -0.3375, 0))
    b.cube("/World/UmbrellaTray/Base", (0, 0, 0.02), (0.50, 0.255, 0.04), "darkwood", True)
    b.cube("/World/UmbrellaTray/Clip", (0.068, 0.1164, 0.78), (0.012, 0.0298, 0.07), "darkwood", True)
    b.xform("/World/ShoeCabinet", (-0.80, 0.075, 0))
    b.cube("/World/ShoeCabinet/Body", (0, 0, 0.31), (0.30, 0.35, 0.62), "wood", True)
    b.xform("/World/Bench", (1.165, -0.15, 0))
    b.cube("/World/Bench/Seat", (0, 0, 0.48), (0.9, 0.35, 0.04), "wood", True)
    for i, (x, y) in enumerate(((-0.4, -0.13), (0.4, -0.13), (-0.4, 0.13), (0.4, 0.13))):
        b.cube(f"/World/Bench/Leg{i}", (x, y, 0.23), (0.04, 0.04, 0.46), "darkwood", True)
    b.xform("/World/Cubby", (-2.29, 0.015, -0.372))
    k = CUBBY_SCALE
    d = CUBBY_DEPTH_SCALE
    b.cube("/World/Cubby/Bottom", (0, 0, 0.99+0.01*k), (0.46*k, 0.38*d, 0.02), "wood", True)
    b.cube("/World/Cubby/Top", (0, 0, 0.99+0.43*k), (0.46*k, 0.38*d, 0.02), "wood", True)
    for i, x in enumerate((-0.225, 0.225)):
        b.cube(f"/World/Cubby/Side{i}", (x*k, 0, 0.99+0.22*k), (0.01, 0.38*d, 0.42*k), "wood", True)
    b.cube("/World/Cubby/Back", (0, 0.185*d, 0.99+0.22*k), (0.46*k, 0.01, 0.42*k), "wood", True)
    b.xform("/World/UpperShelf", (-1.506, -0.375, -0.435))
    b.cube("/World/UpperShelf/Board", (0, 0.45, 1.235), (1.0, 0.32, 0.03), "wood", True)
    for i, x in enumerate((-0.42, 0.42)):
        b.cube(f"/World/UpperShelf/Bracket{i}", (x, 0.52, 1.15), (0.04, 0.12, 0.14), "metal", True)
    for name, obj in cfg["objects"].items():
        p = obj["prim_path"]
        b.rigid(p, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        if obj["shape"] == "umbrella":
            b.cylinder(p+"/Canopy", (0, 0, -0.32), 0.02, 0.60, "blue", True)
            b.cylinder(p+"/Shaft", (0, 0, -0.70), 0.006, 0.16, "silver", True)
            b.cylinder(p+"/Tip", (0, 0, -0.01), 0.006, 0.02, "silver", False)
            b.cube(p+"/Handle", (0.02, 0, -0.785), (0.05, 0.016, 0.03), "darkwood", True)
        elif obj["shape"] == "hat":
            b.cylinder(p+"/Brim", (0, 0, -0.04), 0.12, 0.01, "brown", True)
            b.cylinder(p+"/Crown", (0, 0, 0.005), 0.08, 0.08, "brown", True)
            b.cylinder(p+"/Band", (0, 0, -0.03), 0.0905, 0.015, "black", False)
        elif obj["shape"] == "handbag":
            b.cube(p+"/Body", (0, 0, 0), (0.30, 0.12, 0.22), "red", True)
            b.cube(p+"/Flap", (0, -0.0605, 0.05), (0.30, 0.001, 0.10), "brown", False)
            b.cube(p+"/Clasp", (0, -0.062, 0.01), (0.03, 0.002, 0.02), "silver", False)
            for i, x in enumerate((-0.08, 0.08)):
                b.cube(p+f"/HandlePost{i}", (x, 0, 0.14), (0.012, 0.012, 0.06), "brown", False)
            b.cube(p+"/HandleTop", (0, 0, 0.175), (0.18, 0.012, 0.012), "brown", False)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
