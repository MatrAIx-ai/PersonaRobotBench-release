"""Dining table after dinner beside a kitchen counter with a flat dish tray; plate with leftovers, steak knife, glass, fork."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)


def scene(b):
    cfg = b.config
    # Dining table (top 0.75 m), x -0.8..0.1, y -0.3..0.4.
    b.table("/World/DiningTable", (-0.35, 0.05, 0), 0.9, 0.7, 0.75, "wood", "darkwood")
    b.cube("/World/Placemat", (-0.35, -0.05, 0.7505), (0.42, 0.30, 0.001), "cream", False)
    # Kitchen counter (top 0.90 m), x 0.45..1.25, y -0.2..0.4, with a wall behind it.
    b.xform("/World/Counter")
    b.cube("/World/Counter/Body", (0.85, 0.10, 0.44), (0.8, 0.6, 0.88), "white", True)
    b.cube("/World/Counter/Top", (0.85, 0.10, 0.89), (0.82, 0.62, 0.02), "grey", True)
    b.cube("/World/Counter/Wall", (0.85, 0.44, 1.2), (1.0, 0.06, 2.4), "cream", True)
    # Large flat dish tray, interior x 0.58..1.12, y -0.16..0.20, floor top at 0.908 m.
    b.xform("/World/Counter/DishTray")
    b.box_open_top("/World/Counter/DishTray/Box", (0.85, 0.02, 0.908), (0.56, 0.38, 0.025), 0.01, "teal", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        if obj["shape"] == "plate":
            b.cylinder(q+"/Disc", (0, 0, 0), 0.12, 0.02, "white", True)
            b.cylinder(q+"/Rim", (0, 0, 0.0101), 0.105, 0.0005, "blue", False)
            b.cylinder(q+"/Leftovers", (0.03, 0.02, 0.025), 0.05, 0.03, "orange", True)
            b.cylinder(q+"/Greens", (-0.045, -0.03, 0.017), 0.03, 0.014, "green", True)
        elif obj["shape"] == "knife":
            b.cube(q+"/Blade", (0.055, 0, -0.004), (0.13, 0.02, 0.004), "silver", True)
            b.cube(q+"/Handle", (-0.065, 0, 0), (0.10, 0.022, 0.016), "black", True)
        elif obj["shape"] == "glass":
            b.cylinder(q+"/Bottom", (0, 0, -0.055), 0.033, 0.01, "glass", True)
            b.ring(q, (0, 0, 0.005), 0.033, 0.11, "glass", 20, 0.005)
        elif obj["shape"] == "fork":
            b.cube(q+"/Handle", (-0.04, 0, 0), (0.12, 0.016, 0.008), "silver", True)
            b.cube(q+"/Head", (0.045, 0, 0), (0.05, 0.026, 0.006), "silver", True)
            for i, y in enumerate((-0.009, -0.003, 0.003, 0.009)):
                b.cube(q+f"/Tine{i}", (0.0775, y, 0), (0.015, 0.003, 0.004), "silver", False)


def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)


if __name__ == "__main__":
    builder.build(scene)
