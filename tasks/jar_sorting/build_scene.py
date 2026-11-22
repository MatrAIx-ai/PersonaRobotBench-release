"""Counter with two open trays (left, right) and four storage jars: red and green, round and square."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def scene(b):
    cfg = b.config
    b.table("/World/Counter", (0, 0.10, 0), 1.3, 0.6, 0.78, "white", "metal")
    for name, x in (("LeftTray", -0.30), ("RightTray", 0.30)):
        b.xform("/World/"+name)
        b.box_open_top("/World/"+name+"/Box", (x, 0.22, 0.792), (0.34, 0.26, 0.05), 0.012, "wood", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"])
        if obj["shape"] == "round_jar":
            b.cylinder(q+"/Body", (0, 0, 0), 0.035, 0.10, obj["color"], True)
            b.cylinder(q+"/Lid", (0, 0, 0.044), 0.0355, 0.012, "silver", False)
        else:
            b.cube(q+"/Body", (0, 0, 0), (0.07, 0.07, 0.10), obj["color"], True)
            b.cube(q+"/Lid", (0, 0, 0.044), (0.071, 0.071, 0.012), "silver", False)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
