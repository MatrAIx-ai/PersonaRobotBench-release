"""Kitchen counter with a cutting board, a chef's knife, a prep bowl and a folded towel."""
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
    b.cube(c+"/Top", (0, 0.06, 0.88), (1.40, 0.52, 0.04), "grey", True)
    for i, (x, y) in enumerate(((-0.50, 0.0), (0.50, 0.0), (-0.50, 0.28), (0.50, 0.28))):
        b.cube(c+f"/Leg{i}", (x, y, 0.43), (0.05, 0.05, 0.86), "metal", True)
    b.cube(c+"/Shelf", (0, 0.14, 0.17), (1.04, 0.33, 0.02), "metal", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        shape = obj["shape"]
        if shape == "board":
            b.cube(q+"/Body", (0, 0, 0), (0.35, 0.25, 0.02), "wood", True)
        elif shape == "knife":
            b.cube(q+"/Handle", (0, -0.08, 0), (0.03, 0.14, 0.015), "black", True)
            b.cube(q+"/Bolster", (0, -0.005, 0), (0.028, 0.01, 0.012), "metal", True)
            b.cube(q+"/Blade", (0, 0.075, -0.0045), (0.028, 0.15, 0.004), "silver", True)
        elif shape == "bowl":
            b.cylinder(q+"/Foot", (0, 0, -0.032), 0.06, 0.006, "white", True)
            b.cylinder(q+"/Floor", (0, 0, -0.026), 0.085, 0.006, "white", True)
            b.xform(q+"/Wall")
            b.ring(q+"/Wall", (0, 0, 0.003), 0.085, 0.064, "white", segments=24, thickness=0.01)
        elif shape == "towel":
            b.cube(q+"/Body", (0, 0, -0.0005), (0.20, 0.15, 0.009), "blue", True)
            for i, y in enumerate((-0.045, 0.045)):
                b.cube(q+f"/Stripe{i}", (0, y, 0.0045), (0.20, 0.012, 0.001), "white", True)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
