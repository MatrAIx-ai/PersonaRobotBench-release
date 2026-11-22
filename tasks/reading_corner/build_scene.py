"""Reading corner: armchair (left), coffee table (front), side table with a drawer and a dimmable lamp (right); book and glasses case."""
from pathlib import Path
import math
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def scene(b):
    cfg = b.config
    b.table("/World/CoffeeTable", (0, -0.10, 0), 0.8, 0.5, 0.70, "darkwood", "metal")
    # Armchair on the left; the inner armrest top (z=0.62) is a support surface.
    b.xform("/World/Armchair", (-0.65, 0.15, 0))
    b.cube("/World/Armchair/Seat", (0, 0, 0.23), (0.6, 0.6, 0.46), "blue", True)
    b.cube("/World/Armchair/Back", (0, 0.30, 0.65), (0.6, 0.12, 0.5), "blue", True)
    for i, x in enumerate((-0.38, 0.28)):
        b.cube(f"/World/Armchair/Arm{i}", (x, -0.02, 0.31), (0.16, 0.56, 0.62), "teal", True)
    # Side table with a drawer (prismatic, starts open) and the reading lamp on its back corner.
    b.xform("/World/SideTable")
    s = "/World/SideTable"
    b.cube(s+"/Top", (0.45, 0.10, 0.635), (0.5, 0.4, 0.03), "wood", True)
    for i, x in enumerate((0.22, 0.68)):
        b.cube(s+f"/Side{i}", (x, 0.10, 0.31), (0.02, 0.4, 0.62), "wood", True)
    b.cube(s+"/Back", (0.45, 0.29, 0.31), (0.46, 0.02, 0.62), "wood", True)
    b.cube(s+"/Bottom", (0.45, 0.10, 0.485), (0.46, 0.40, 0.03), "wood", True)
    b.cube(s+"/LowerShelf", (0.45, 0.10, 0.10), (0.46, 0.38, 0.02), "wood", True)
    link = b.fixture_link("side_drawer")
    p = str(link.GetPath())
    b.box_open_top(p+"/Box", (0, 0, 0), (0.42, 0.34, 0.09), 0.012, "wood", True)
    b.cube(p+"/Front", (0, -0.18, 0.05), (0.46, 0.02, 0.12), "darkwood", True)
    b.cube(p+"/Handle", (0, -0.205, 0.05), (0.10, 0.03, 0.02), "metal", True)
    b.xform("/World/ReadingLamp")
    l = "/World/ReadingLamp"
    b.cylinder(l+"/Base", (0.60, 0.25, 0.665), 0.07, 0.03, "metal", True)
    b.cube(l+"/KnobHousing", (0.60, 0.15, 0.67), (0.06, 0.05, 0.04), "metal", True)
    b.cylinder(l+"/Stem", (0.60, 0.25, 0.95), 0.012, 0.54, "silver", True)
    b.cone(l+"/Shade", (0.60, 0.25, 1.26), 0.12, 0.16, "cream", True)
    b.cylinder(l+"/Bulb", (0.60, 0.25, 1.19), 0.03, 0.02, "yellow", False)
    knob = b.fixture_link("dimmer_knob")
    k = str(knob.GetPath())
    b.cylinder(k+"/Dial", (0, 0, 0.022), 0.0175, 0.016, "black", True)
    b.cube(k+"/Ridge", (0, 0, 0.036), (0.034, 0.008, 0.012), "black", True)
    b.cube(k+"/Pointer", (0.012, 0, 0.0305), (0.008, 0.0025, 0.002), "white", False)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"])
        if obj["shape"] == "book":
            b.cube(q+"/Pages", (0.005, 0, 0), (0.13, 0.205, 0.026), "white", True)
            b.cube(q+"/Cover", (0, 0, 0.0135), (0.14, 0.21, 0.003), "red", True)
            b.cube(q+"/BackCover", (0, 0, -0.0135), (0.14, 0.21, 0.003), "red", True)
            b.cube(q+"/Spine", (-0.0685, 0, 0), (0.003, 0.21, 0.03), "red", True)
            b.cube(q+"/Title", (0, 0.04, 0.0151), (0.08, 0.02, 0.0004), "yellow", False)
        elif obj["shape"] == "glasses_case":
            b.cube(q+"/Shell", (0, 0, 0), (0.065, 0.16, 0.04), "black", True)
            b.cube(q+"/Seam", (0, 0, 0.004), (0.0655, 0.1605, 0.001), "grey", False)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
