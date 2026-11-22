"""Desk with a monitor and a monitor riser."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def scene(b):
    cfg = b.config
    b.table("/World/Desk", (0, 0.10, 0), 1.2, 0.6, 0.75, "white", "metal")
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        if obj["shape"] == "riser":
            b.cube(q+"/Top", (0, 0, 0.04), (0.40, 0.22, 0.02), obj["color"], True)
            for i, x in enumerate((-0.185, 0.185)):
                b.cube(q+f"/Leg{i}", (x, 0, -0.01), (0.03, 0.22, 0.08), obj["color"], True)
        else:
            b.cube(q+"/Housing", (0, 0.002, 0), (0.45, 0.046, 0.28), obj["color"], True)
            b.cube(q+"/Screen", (0, -0.023, 0.008), (0.43, 0.004, 0.25), "black", True)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
