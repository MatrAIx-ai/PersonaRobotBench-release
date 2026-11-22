"""Low play table with a lidded toy bin on a cabinet (left) and a low shelf (right); ball, toy car and block."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def scene(b):
    cfg = b.config
    b.table("/World/PlayTable", (0, 0.01, 0), 0.7, 0.5, 0.60, "cream", "wood")
    b.cube("/World/PlayTable/Mat", (0, 0.0, 0.598), (0.66, 0.46, 0.014), "cream", True)
    # Toy bin: cabinet plinth, open-top box (floor at z=0.45, rim at 0.70), inner liner pad, and hinged lid.
    b.xform("/World/ToyBin")
    b.cube("/World/ToyBin/Cabinet", (-0.57, -0.19, 0.215), (0.38, 0.32, 0.43), "wood", True)
    b.box_open_top("/World/ToyBin/Box", (-0.57, -0.19, 0.45), (0.36, 0.28, 0.25), 0.012, "teal", True)
    b.cube("/World/ToyBin/Pad", (-0.57, -0.19, 0.5475), (0.26, 0.16, 0.095), "teal", True)
    lid = b.fixture_link("bin_lid")
    path = str(lid.GetPath())
    b.cube(path+"/Panel", (0, -0.15, 0.0075), (0.38, 0.30, 0.015), "blue", True)
    b.cube(path+"/Handle", (0, -0.28, 0.0225), (0.10, 0.03, 0.015), "yellow", True)
    # Low shelf on the right.
    b.xform("/World/LowShelf", (0.58, -0.19, 0))
    b.cube("/World/LowShelf/Board", (0, 0, 0.535), (0.38, 0.28, 0.03), "wood", True)
    for i, x in enumerate((-0.175, 0.175)):
        b.cube(f"/World/LowShelf/Side{i}", (x, 0, 0.26), (0.03, 0.28, 0.52), "wood", True)
    b.cube("/World/LowShelf/Back", (0, 0.13, 0.26), (0.38, 0.02, 0.52), "wood", True)
    for name, obj in cfg["objects"].items():
        p = obj["prim_path"]
        b.rigid(p, obj["initial_position"], obj["mass"])
        if obj["shape"] == "ball":
            b.sphere(p+"/Ball", (0, 0, 0), (0.10, 0.10, 0.10), "red", True)
            b.sphere(p+"/Stripe", (0, 0, 0), (0.1004, 0.1004, 0.02), "white", False)
        elif obj["shape"] == "toy_car":
            b.cube(p+"/Body", (0, 0, 0), (0.07, 0.12, 0.04), "yellow", True)
            b.cube(p+"/Cabin", (0, -0.01, 0.03), (0.05, 0.05, 0.03), "blue", True)
            for i, (x, y) in enumerate(((-0.035, -0.04), (0.035, -0.04), (-0.035, 0.04), (0.035, 0.04))):
                b.cylinder(p+f"/Wheel{i}", (x, y, -0.02), 0.015, 0.012, "black", True, "X")
        elif obj["shape"] == "block":
            b.cube(p+"/Cube", (0, 0, 0), (0.08, 0.08, 0.08), "green", True)
            b.cube(p+"/Letter", (0, -0.0401, 0), (0.04, 0.0005, 0.04), "white", False)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
