"""Kitchen counter with three mugs of different heights and an open shelf stand beside it (top shelf 1.00 m, nothing above)."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

COLOURS = {"tall_mug": "teal", "medium_mug": "orange", "short_mug": "purple"}


def scene(b):
    cfg = b.config
    # Counter support surface at 0.90 m, x -0.96..0.06, y -0.26..0.36.
    b.xform("/World/Counter")
    # A 36 cm front overhang leaves clearance for a folded hand during transfer.
    b.cube("/World/Counter/Body", (-0.45, 0.225, 0.44), (1.0, 0.25, 0.88), "white", True)
    b.cube("/World/Counter/Top", (-0.45, 0.05, 0.89), (1.02, 0.62, 0.02), "grey", True)
    b.cube("/World/Wall", (0, 0.40, 1.2), (2.4, 0.06, 2.4), "cream", True)
    # Open shelf stand, x 0.2..0.9, y -0.03..0.33, top board surface at 1.00 m.
    s = "/World/ShelfStand"
    b.xform(s)
    for i, x in enumerate((0.21, 0.89)):
        b.cube(s+f"/Side{i}", (x, 0.15, 0.495), (0.02, 0.36, 0.99), "wood", True)
    b.cube(s+"/Back", (0.55, 0.325, 0.495), (0.66, 0.01, 0.99), "wood", True)
    for i, z in enumerate((0.10, 0.55)):
        b.cube(s+f"/Shelf{i}", (0.55, 0.15, z), (0.66, 0.34, 0.02), "wood", True)
    b.cube(s+"/Top", (0.55, 0.15, 0.99), (0.70, 0.36, 0.02), "wood", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        r, h = obj["radius"], obj["height"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        b.cylinder(q+"/Bottom", (0, 0, -h / 2 + 0.004), r, 0.008, COLOURS[name], True)
        b.ring(q, (0, 0, 0.004), r, h - 0.008, COLOURS[name], 20, 0.005)
        b.cube(q+"/Handle", (r + 0.015, 0, 0), (0.03, 0.012, round(h * 0.55, 4)), COLOURS[name], True)


def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)


if __name__ == "__main__":
    builder.build(scene)
