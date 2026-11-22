"""Kitchen counter with a two-compartment upper cabinet (one door each) and four plates."""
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
    b.cube(c+"/Top", (0, 0.1025, 0.7875), (1.3, 0.595, 0.025), "grey", True)
    b.cube(c+"/Front", (0, -0.175, 0.3875), (1.26, 0.02, 0.775), "white", True)
    for i, x in enumerate((-0.64, 0.64)):
        b.cube(c+f"/End{i}", (x, 0.1025, 0.3875), (0.02, 0.595, 0.775), "white", True)
    b.cube(c+"/Back", (0, 0.39, 0.3875), (1.26, 0.02, 0.775), "white", True)
    b.cube(c+"/Wall", (0, 0.43, 1.2), (2.6, 0.06, 2.4), "cream", True)
    b.xform("/World/UpperCabinet")
    u = "/World/UpperCabinet"
    b.cube(u+"/Floor", (0, 0.235, 0.955), (0.74, 0.33, 0.02), "white", True)
    b.cube(u+"/Top", (0, 0.235, 1.435), (0.74, 0.33, 0.02), "white", True)
    for i, x in enumerate((-0.36, 0.36)):
        b.cube(u+f"/Side{i}", (x, 0.235, 1.195), (0.02, 0.33, 0.46), "white", True)
    b.cube(u+"/Divider", (0, 0.26, 1.195), (0.02, 0.24, 0.46), "white", True)
    b.cube(u+"/Back", (0, 0.39, 1.195), (0.70, 0.02, 0.46), "white", True)
    for i, x in enumerate((-0.23, -0.13, 0.13, 0.23)):
        b.cube(u+f"/Rail{i}", (x, 0.235, 0.975), (0.02, 0.26, 0.02), "wood", True)
    for name, sign in (("left_door", 1), ("right_door", -1)):
        link = b.fixture_link(name)
        # Overlay doors: the panel hangs 2 cm proud of the hinge plane, so a closed door clears the plate rims.
        d = str(link.GetPath())
        b.cube(d+"/Panel", (sign*0.1775, -0.0275, 0), (0.355, 0.015, 0.48), "cream", True)
        b.cube(d+"/Handle", (sign*0.335, -0.045, -0.135), (0.02, 0.02, 0.10), "silver", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        b.cylinder(q+"/Body", (0, 0, -0.00025), 0.11, 0.0115, obj["color"], True)
        b.cylinder(q+"/Centre", (0, 0, 0.00575), 0.08, 0.0005, "white", False)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
