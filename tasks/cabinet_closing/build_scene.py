"""Kitchen counter with a countertop cabinet (hinged door, open at the start) and a cereal box."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)


def scene(b):
    cfg = b.config
    # Counter (top 0.90 m), x -0.7..0.7, y -0.25..0.35, with a wall behind it.
    b.xform("/World/Counter")
    b.cube("/World/Counter/Body", (0, 0.05, 0.44), (1.4, 0.6, 0.88), "white", True)
    b.cube("/World/Counter/Top", (0, 0.05, 0.89), (1.42, 0.62, 0.02), "darkwood", True)
    b.cube("/World/Counter/Wall", (0, 0.38, 1.2), (1.8, 0.06, 2.4), "cream", True)
    # Countertop cabinet on the left: outer x -0.55..-0.05, y -0.05..0.25; shelf (floor) at 0.95 m, 0.55 m tall inside.
    c = "/World/Cabinet"
    b.xform(c)
    b.cube(c+"/Base", (-0.30, 0.10, 0.925), (0.5, 0.30, 0.05), "white", True)
    b.cube(c+"/Top", (-0.30, 0.10, 1.515), (0.5, 0.30, 0.03), "white", True)
    b.cube(c+"/Back", (-0.30, 0.245, 1.225), (0.5, 0.01, 0.55), "white", True)
    for i, x in enumerate((-0.544, -0.056)):
        b.cube(c+f"/Side{i}", (x, 0.10, 1.225), (0.012, 0.30, 0.55), "white", True)
    door = b.fixture_link("cabinet_door")
    d = str(door.GetPath())
    b.cube(d+"/Panel", (0.25, -0.0075, 0), (0.5, 0.015, 0.55), "teal", True)
    b.cube(d+"/Handle", (0.45, -0.03, 0), (0.02, 0.025, 0.12), "silver", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        b.cube(q+"/Box", (0, 0, 0), tuple(obj["size"]), "yellow", True)
        b.cube(q+"/Label", (0, -0.0355, 0.03), (0.13, 0.001, 0.12), "red", False)


def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)


if __name__ == "__main__":
    builder.build(scene)
