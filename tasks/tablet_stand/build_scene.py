"""Desk with an open tablet stand cradle on the right; one tablet starts flat at the front-left of the desk."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def chair(b, path, center=(0, 0.65, 0)):
    """A compact chair placed behind the desk, outside the robot approach lane."""
    x, y, _ = center
    b.cube(path+"/Seat", (x, y, 0.46), (0.46, 0.46, 0.06), "wood", True)
    b.cube(path+"/Back", (x, y+0.19, 0.78), (0.46, 0.06, 0.62), "wood", True)
    for i, (dx, dy) in enumerate(((-0.18, -0.16), (0.18, -0.16), (-0.18, 0.16), (0.18, 0.16))):
        b.cube(path+f"/Leg{i}", (x+dx, y+dy, 0.22), (0.045, 0.045, 0.44), "metal", True)

def tablet(b, path):
    b.cube(path+"/Body", (0, 0, 0), (0.17, 0.25, 0.008), "black", True)
    b.cube(path+"/Screen", (0, 0, 0.0043), (0.158, 0.236, 0.0006), "blue", False)
    b.cube(path+"/BackLogo", (0, 0.02, -0.0043), (0.02, 0.024, 0.0006), "silver", False)

def scene(b):
    cfg = b.config
    b.table("/World/Desk", (0, 0, 0), 1.2, 0.6, 0.78, "wood", "metal")
    chair(b, "/World/Chair")
    # The open cradle supports the tilted tablet while leaving the carrying palm room.
    b.xform("/World/TabletStand", (0.30, -0.04, 0))
    b.cube("/World/TabletStand/Base", (0, 0.02, 0.785), (0.16, 0.16, 0.01), "metal", True)
    b.cube("/World/TabletStand/Riser", (0.0008, 0.01, 0.808), (0.12, 0.07, 0.036), "metal", True)
    b.cube("/World/TabletStand/FrontLip", (0.0008, -0.0195, 0.8335), (0.04, 0.015, 0.015), "metal", True)
    b.cube("/World/TabletStand/BackWall", (0.0008, 0.089, 0.845), (0.12, 0.012, 0.11), "metal", True)
    obj = cfg["objects"]["tablet"]
    b.rigid(obj["prim_path"], obj["initial_position"], obj["mass"])
    tablet(b, obj["prim_path"])

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
