"""Kitchen counter with a four-burner cooktop; an empty stock pot (two side handles) and an empty saucepan (one long handle)."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)


def scene(b):
    cfg = b.config
    # Counter (top 0.90 m), x -0.8..0.8, y -0.31..0.31, against the wall.
    b.xform("/World/Counter")
    b.cube("/World/Counter/Body", (0, 0, 0.44), (1.6, 0.62, 0.88), "white", True)
    b.cube("/World/Counter/Top", (0, 0, 0.89), (1.62, 0.64, 0.02), "grey", True)
    b.cube("/World/Counter/Wall", (0, 0.35, 1.2), (2.2, 0.06, 2.4), "cream", True)
    b.cube("/World/Counter/Knobs", (0, -0.317, 0.84), (0.4, 0.006, 0.05), "black", False)
    # Glass cooktop (top 0.905 m) with four burners: front y = -0.19, back y = 0.04, x = -0.18 / 0.18.
    b.xform("/World/Cooktop")
    b.cube("/World/Cooktop/Glass", (0, -0.045, 0.9025), (0.68, 0.49, 0.005), "black", True)
    for key, region in cfg["regions"].items():
        if key.startswith("burner_"):
            x, y = region["center_xy"]
            name = "".join(part.title() for part in key.split("_")[1:])
            b.cylinder(f"/World/Cooktop/{name}Outer", (x, y, 0.9052), 0.10, 0.0004, "grey", False)
            b.cylinder(f"/World/Cooktop/{name}Inner", (x, y, 0.9054), 0.06, 0.0004, "red", False)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        if obj["shape"] == "stock_pot":
            b.cylinder(q+"/Bottom", (0, 0, -0.075), 0.11, 0.01, "silver", True)
            b.ring(q, (0, 0, 0.005), 0.11, 0.15, "silver", 28, 0.006)
            for i, x in enumerate((-0.13, 0.13)):
                b.cube(q+f"/Handle{i}", (x, 0, 0.06), (0.04, 0.06, 0.015), "black", True)
        else:
            b.cylinder(q+"/Bottom", (0, 0, -0.04), 0.08, 0.01, "silver", True)
            b.ring(q, (0, 0, 0.005), 0.08, 0.08, "silver", 24, 0.006)
            b.cube(q+"/Handle", (0.173, 0, 0.03), (0.18, 0.025, 0.02), "black", True)


def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)


if __name__ == "__main__":
    builder.build(scene)
