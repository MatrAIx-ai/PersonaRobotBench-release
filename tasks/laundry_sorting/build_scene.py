"""Laundry table with three wash baskets (the right one lidded) and six folded garments."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from pxr import Gf, UsdGeom
from scripts.task_kit_scene import Builder, PALETTE
PALETTE.setdefault("navy", (0.05, 0.08, 0.20))

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

BASKET_Y = -0.09
BASKET_FLOOR_Z = 0.788
BASKET_SIZE = (0.32, 0.26, 0.20)
BASKET_WALL = 0.008
BASKET_FRONT_H = 0.05
BASKETS = (("BasketLeft", -0.36, "grey"), ("BasketMiddle", 0.0, "wood"), ("BasketRight", 0.36, "metal"))
SEAM = {"white": "grey", "black": "grey", "red": "brown", "cream": "grey", "navy": "grey", "teal": "darkgreen"}

def basket(b, path, x, color):
    b.xform(path)
    b.box_open_top(path+"/Box", (x, BASKET_Y, BASKET_FLOOR_Z), BASKET_SIZE, BASKET_WALL, color, True)
    w, d, h = BASKET_SIZE
    # Scoop front: the robot loads the basket from the front, so that wall is low.
    front = UsdGeom.Xformable(b.stage.GetPrimAtPath(path+"/Box/Front"))
    for op in front.GetOrderedXformOps():
        if op.GetOpName() == "xformOp:translate":
            op.Set(Gf.Vec3d(x, BASKET_Y-d/2+BASKET_WALL/2, BASKET_FLOOR_Z+BASKET_FRONT_H/2))
        elif op.GetOpName() == "xformOp:scale":
            op.Set(Gf.Vec3f(w-2*BASKET_WALL, BASKET_WALL, BASKET_FRONT_H))
    rim_z = BASKET_FLOOR_Z+h-0.006
    front_rim_z = BASKET_FLOOR_Z+BASKET_FRONT_H-0.006
    for key, (lx, ly, sx, sy, lz) in (("LipLeft", (x-w/2+0.004, BASKET_Y, 0.014, d+0.006, rim_z)), ("LipRight", (x+w/2-0.004, BASKET_Y, 0.014, d+0.006, rim_z)),
                                      ("LipFront", (x, BASKET_Y-d/2+0.004, w-0.016, 0.014, front_rim_z)), ("LipBack", (x, BASKET_Y+d/2-0.004, w+0.006, 0.014, rim_z))):
        b.cube(path+"/"+key, (lx, ly, lz), (sx, sy, 0.012), color, False)

def garment(b, path, size, color):
    b.cube(path+"/Body", (0, 0, 0), size, color, True)
    b.cube(path+"/Seam", (0, 0, size[2]/2+0.0001), (0.004, size[1]*0.9, 0.0004), SEAM[color], False)

def scene(b):
    cfg = b.config
    b.table("/World/LaundryTable", (-0.08, 0.05, 0), 2.76, 0.64, 0.78, "white", "metal")
    b.xform("/World/LaundryRoom")
    b.cube("/World/LaundryRoom/BackWall", (0, 0.46, 1.2), (4.0, 0.06, 2.4), "cream", True)
    b.cube("/World/LaundryRoom/Washer", (1.68, 0.10, 0.425), (0.60, 0.60, 0.85), "white", True)
    b.cylinder("/World/LaundryRoom/WasherDoor", (1.68, -0.21, 0.47), 0.20, 0.02, "metal", False, "Y")
    b.cylinder("/World/LaundryRoom/WasherGlass", (1.68, -0.222, 0.47), 0.15, 0.004, "glass", False, "Y")
    b.cube("/World/LaundryRoom/WasherPanel", (1.68, -0.205, 0.79), (0.56, 0.01, 0.06), "grey", False)
    for name, x, color in BASKETS:
        basket(b, "/World/"+name, x, color)
    lid = b.fixture_link("hamper_lid")
    p = str(lid.GetPath())
    b.cube(p+"/Panel", (0, -0.1375, 0.006), (0.34, 0.275, 0.012), "silver", True)
    b.cube(p+"/Handle", (0, -0.135, 0.022), (0.08, 0.025, 0.02), "black", True)
    b.cube(p+"/HandleUnder", (0, -0.135, -0.010), (0.08, 0.025, 0.02), "black", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        garment(b, q, obj["size"], obj["color"])

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
