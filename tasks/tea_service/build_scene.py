"""Counter with a tea tray at the front and a tea set on the back shelf."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

COUNTER_FRONT, COUNTER_BACK = -0.23, 0.32
COUNTER_TOP = 0.76
CY = (COUNTER_FRONT + COUNTER_BACK) / 2

def local(x, y, z):
    return (x, y - CY, z)

def handle(b, path, x_surface, height, reach, bar, depth, color):
    b.cube(path+"/Bar", (x_surface+reach-bar/2, 0, 0), (bar, depth, height), color, False)
    for key, z in (("Top", height/2-bar/2), ("Bottom", -height/2+bar/2)):
        b.cube(path+"/"+key, (x_surface+reach/2-0.002, 0, z), (reach+0.004, depth, bar), color, False)

def decorate(b, q, shape, r, h, color):
    if shape == "teapot":
        b.cylinder(q+"/Spout", (-r-0.010, 0, -0.005), 0.012, 0.05, color, False, axis="X")
        handle(b, q+"/Handle", r, 0.07, 0.029, 0.010, 0.014, color)
        b.cylinder(q+"/Lid", (0, 0, h/2-0.002), 0.045, 0.006, "cream", False)
    elif shape == "mug":
        handle(b, q+"/Handle", r, 0.056, 0.0225, 0.009, 0.012, color)
    elif shape == "milk_jug":
        b.cube(q+"/Spout", (-r-0.004, 0, h/2-0.007), (0.022, 0.024, 0.016), color, False)
        handle(b, q+"/Handle", r, 0.046, 0.019, 0.008, 0.010, color)
    elif shape == "sugar_bowl":
        b.cylinder(q+"/Lid", (0, 0, h/2-0.002), r+0.002, 0.006, "cream", False)

def scene(b):
    cfg = b.config
    b.table("/World/Counter", (0, CY, 0), 1.20, COUNTER_BACK-COUNTER_FRONT, COUNTER_TOP, "grey", "metal")
    b.cube("/World/Counter/BackShelf", local(0, 0.215, 0.79), (1.14, 0.21, 0.06), "wood", True)
    b.cube("/World/Counter/TeaTray", local(0, -0.055, 0.765), (0.46, 0.33, 0.01), "darkwood", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"])
        sx, sy, sz = obj["size"]
        b.cylinder(q+"/Body", (0, 0, 0), sx/2, sz, obj["color"], True)
        decorate(b, q, obj["shape"], sx/2, sz, obj["color"])

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
