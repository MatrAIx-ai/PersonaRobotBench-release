"""Kitchen counter with three lidded bins (green, blue, grey) and five items to throw away."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

BIN_Y, BIN_SIZE, WALL = 0.17, (0.32, 0.26, 0.20), 0.012
FRONT_LIP = 0.06
FLOOR_Z = 0.78+WALL
BINS = (("LeftBin", -0.38, "green", "darkgreen", "left_lid"),
        ("MiddleBin", 0.0, "blue", "blue", "middle_lid"),
        ("RightBin", 0.38, "grey", "black", "right_lid"))

def scene(b):
    cfg = b.config
    b.table("/World/Counter", (0, 0.10, 0), 1.3, 0.6, 0.78, "white", "metal")
    b.cube("/World/Counter/Front", (0, -0.29, 0.365), (1.3, 0.02, 0.73), "white", True)
    b.cube("/World/Counter/Wall", (0, 0.38, 1.2), (2.6, 0.06, 2.4), "cream", True)
    for name, x, body, lid_color, fixture in BINS:
        b.xform("/World/"+name)
        w, d, h = BIN_SIZE
        box = f"/World/{name}/Box"
        b.cube(box+"/Bottom", (x, BIN_Y, FLOOR_Z-WALL/2), (w, d, WALL), body, True)
        for key, wx in (("Left", x-w/2+WALL/2), ("Right", x+w/2-WALL/2)):
            b.cube(box+"/"+key, (wx, BIN_Y, FLOOR_Z+h/2), (WALL, d, h), body, True)
        b.cube(box+"/Front", (x, BIN_Y-d/2+WALL/2, FLOOR_Z+FRONT_LIP/2), (w-2*WALL, WALL, FRONT_LIP), body, True)
        b.cube(box+"/Back", (x, BIN_Y+d/2-WALL/2, FLOOR_Z+h/2), (w-2*WALL, WALL, h), body, True)
        lid = b.fixture_link(fixture)
        path = str(lid.GetPath())
        b.cube(path+"/Panel", (0, -0.135, 0.0075), (0.33, 0.27, 0.015), lid_color, True)
        b.cube(path+"/Handle", (0, -0.12, 0.0075), (0.10, 0.025, 0.08), "silver", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"])
        if obj["shape"] == "bottle":
            b.cylinder(q+"/Body", (0, 0, -0.03), 0.03, 0.12, "glass", True)
            b.cylinder(q+"/Neck", (0, 0, 0.055), 0.014, 0.05, "glass", True)
            b.cylinder(q+"/Cap", (0, 0, 0.085), 0.016, 0.01, "metal", True)
        elif obj["shape"] == "can":
            b.cylinder(q+"/Body", (0, 0, 0), 0.033, 0.12, "red", True)
            b.cylinder(q+"/Top", (0, 0, 0.0586), 0.033, 0.003, "silver", False)
            b.cylinder(q+"/Band", (0, 0, 0.0), 0.0331, 0.03, "white", False)
        elif obj["shape"] == "flat_box":
            b.cube(q+"/Paper", (0, 0, 0), (0.16, 0.12, 0.03), "white", True)
            b.cube(q+"/Headline", (0, 0.038, 0.0148), (0.13, 0.02, 0.0006), "black", False)
            b.cube(q+"/Text", (0, -0.018, 0.0148), (0.13, 0.07, 0.0006), "grey", False)
        elif obj["shape"] == "peel":
            b.cube(q+"/Peel", (0, 0, 0), (0.10, 0.05, 0.03), "yellow", True)
            for i, x in enumerate((-0.0545, 0.0545)):
                b.cube(q+f"/Tip{i}", (x, 0, 0), (0.011, 0.048, 0.028), "brown", True)
        elif obj["shape"] == "box":
            b.cube(q+"/Box", (0, 0, 0), (0.15, 0.15, 0.07), "cream", True)
            b.cube(q+"/Stain", (0.025, -0.015, 0.03485), (0.06, 0.05, 0.0005), "brown", False)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
