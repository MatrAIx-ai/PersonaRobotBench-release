"""Kitchen counter with an upper cabinet, a counter drawer and a basket; five household items to put away."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def scene(b):
    cfg = b.config
    b.xform("/World/Counter")
    c = "/World/Counter"
    b.cube(c+"/Top", (0.525, 0.10, 0.8475), (3.15, 0.6, 0.025), "grey", True)
    b.cube(c+"/Wall", (0.525, 0.43, 1.2), (3.65, 0.06, 2.4), "cream", True)
    b.cube(c+"/SideWall", (-1.235, -0.32, 1.2), (0.03, 1.56, 2.4), "cream", True)
    b.cube(c+"/FrontLeft", (0.0575, -0.11, 0.4175), (2.215, 0.02, 0.835), "white", True)
    b.cube(c+"/FrontRightLower", (1.46, -0.19, 0.3475), (0.59, 0.02, 0.695), "white", True)
    b.cube(c+"/FrontRightSide", (1.9275, -0.19, 0.4175), (0.345, 0.02, 0.835), "white", True)
    for i, x in enumerate((-1.04, 2.09)):
        b.cube(c+f"/End{i}", (x, 0.10, 0.4175), (0.02, 0.6, 0.835), "white", True)
    b.cube(c+"/Back", (0.525, 0.39, 0.4175), (3.15, 0.02, 0.835), "white", True)
    b.xform("/World/UpperCabinet")
    u = "/World/UpperCabinet"
    b.cube(u+"/Back", (-0.77, 0.395, 1.205), (0.56, 0.01, 0.69), "white", True)
    b.cube(u+"/Bottom", (-0.77, 0.145, 0.87), (0.56, 0.51, 0.02), "white", True)
    b.cube(u+"/Top", (-0.77, 0.145, 1.535), (0.56, 0.51, 0.03), "white", True)
    for i, x in enumerate((-1.045, -0.495)):
        b.cube(u+f"/Side{i}", (x, 0.145, 1.205), (0.01, 0.51, 0.69), "white", True)
    door = b.fixture_link("cabinet_door")
    d = str(door.GetPath())
    b.cube(d+"/Panel", (0.28, -0.0075, 0), (0.56, 0.015, 0.675), "cream", True)
    b.cube(d+"/Handle", (0.635, -0.019, 0.3185), (0.19, 0.032, 0.03), "silver", True)
    b.cube(d+"/Grip", (0.72, -0.062, 0.3185), (0.02, 0.118, 0.03), "silver", True)
    b.xform("/World/CounterDrawer")
    r = "/World/CounterDrawer"
    for i, x in enumerate((1.18, 1.74)):
        b.cube(r+f"/Side{i}", (x, 0.01, 0.765), (0.01, 0.38, 0.14), "white", True)
    b.cube(r+"/Runner", (1.46, 0.01, 0.69), (0.55, 0.38, 0.01), "white", True)
    b.cube(r+"/Back", (1.46, 0.19, 0.765), (0.56, 0.01, 0.14), "white", True)
    link = b.fixture_link("drawer")
    p = str(link.GetPath())
    b.box_open_top(p+"/Box", (0, 0, 0), (0.54, 0.36, 0.1), 0.012, "wood", True)
    b.cube(p+"/Front", (0, -0.19, 0.049), (0.59, 0.02, 0.122), "cream", True)
    b.cube(p+"/Handle", (0, -0.215, 0.07), (0.12, 0.03, 0.02), "silver", True)
    b.xform("/World/PetStation")
    b.cube("/World/PetStation/Platform", (1.46, -0.34, 0.05), (0.59, 0.28, 0.1), "wood", True)
    for i, x in enumerate((1.31, 1.61)):
        b.cylinder(f"/World/PetStation/Bowl{i}", (x, -0.34, 0.125), 0.075, 0.05, "metal", False)
    b.xform("/World/PetBed")
    b.cube("/World/PetBed/Base", (-1.0, -0.435, 0.06), (0.40, 0.53, 0.12), "grey", True)
    b.xform("/World/Basket")
    b.box_open_top("/World/Basket/Box", (0.95, 0.01, 0.872), (0.28, 0.42, 0.035), 0.012, "wood", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        shape = obj["shape"]
        if shape == "pill_bottle":
            b.cylinder(q+"/Body", (0, 0, -0.006), 0.035, 0.058, "orange", True)
            b.cylinder(q+"/Cap", (0, 0, 0.029), 0.035, 0.012, "white", True)
        elif shape == "spray_bottle":
            b.cube(q+"/Body", (0, 0, -0.03), (0.07, 0.07, 0.14), "blue", True)
            b.cylinder(q+"/Head", (0, 0, 0.07), 0.02, 0.06, "white", True)
            b.cube(q+"/Trigger", (0, -0.025, 0.06), (0.012, 0.02, 0.04), "white", False)
        elif shape == "knife":
            b.cube(q+"/Handle", (0, -0.08, 0), (0.03, 0.14, 0.03), "black", True)
            b.cube(q+"/Bolster", (0, -0.005, -0.003), (0.028, 0.01, 0.024), "metal", True)
            b.cube(q+"/Blade", (0, 0.075, -0.013), (0.028, 0.15, 0.004), "silver", True)
        elif shape == "bag":
            b.cube(q+"/Body", (0, 0, 0), (0.20, 0.14, 0.09), "terracotta", True)
            b.cube(q+"/Label", (-0.02, 0, 0.045), (0.10, 0.09, 0.0004), "cream", False)
        elif shape == "bar":
            b.cube(q+"/Body", (0, 0, -0.00025), (0.14, 0.07, 0.0495), "brown", True)
            b.cube(q+"/Band", (0, 0, 0.0248), (0.05, 0.07, 0.0005), "red", False)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
