"""Shared hallway dresser with one open-top basket per roommate (left A, middle B, right C) and six belongings."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

BASKETS = {"Left": (-0.42, "blue"), "Middle": (0.0, "green"), "Right": (0.42, "terracotta")}


def scene(b):
    cfg = b.config
    # Dresser (top 0.85 m), x -0.65..0.65, y -0.125..0.325, against the wall.
    b.xform("/World/Dresser")
    b.cube("/World/Dresser/Body", (0, 0.10, 0.415), (1.3, 0.45, 0.83), "darkwood", True)
    b.cube("/World/Dresser/Top", (0, 0.10, 0.84), (1.32, 0.47, 0.02), "wood", True)
    for i, z in enumerate((0.20, 0.45, 0.68)):
        b.cube(f"/World/Dresser/Drawer{i}", (0, -0.126, z), (1.2, 0.004, 0.2), "wood", False)
        b.cube(f"/World/Dresser/Knob{i}", (0, -0.135, z), (0.08, 0.015, 0.02), "silver", False)
    b.cube("/World/Wall", (0, 0.36, 1.2), (2.4, 0.06, 2.4), "cream", True)
    b.cube("/World/Mirror", (0, 0.328, 1.45), (0.7, 0.004, 0.6), "glass", False)
    # Open-top baskets on the back half of the dresser; floor top at 0.858 m, rims 3 cm high: the G1 wrist
    # follows the hand over the rim down to a key fob lying on the basket floor.
    for key, (x, colour) in BASKETS.items():
        b.xform(f"/World/Baskets/{key}")
        b.box_open_top(f"/World/Baskets/{key}/Box", (x, 0.20, 0.858), (0.34, 0.22, 0.03), 0.008, colour, True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        sx, sy, sz = obj["size"]
        if obj["shape"] == "fob":
            b.cube(q+"/Body", (0.008, 0, 0), (0.054, sy, sz), "black", True)
            b.cylinder(q+"/Ring", (-0.026, 0, 0), 0.009, 0.006, "silver", True)
        elif obj["shape"] == "earbuds":
            b.cube(q+"/Body", (0, 0, 0), (sx, sy, sz), "white", True)
        elif obj["shape"] == "cap":
            b.cylinder(q+"/Crown", (0, 0, 0.0), 0.075, 0.08, "red", True)
            b.cube(q+"/Brim", (0.0775, 0, -0.037), (0.075, 0.13, 0.006), "red", True)
            b.cylinder(q+"/Button", (0, 0, 0.041), 0.012, 0.002, "white", False)
        elif obj["shape"] == "book":
            b.cube(q+"/Pages", (0.002, 0, 0), (sx - 0.004, sy - 0.004, sz - 0.004), "cream", True)
            b.cube(q+"/Cover", (0, 0, sz / 2 - 0.001), (sx, sy, 0.002), "purple", False)
            b.cube(q+"/Back", (0, 0, -sz / 2 + 0.001), (sx, sy, 0.002), "purple", False)
            b.cube(q+"/Spine", (-sx / 2 + 0.001, 0, 0), (0.002, sy, sz), "purple", False)
        else:
            b.cube(q+"/Body", (0, 0, 0), (sx, sy, sz), "black" if obj["shape"] == "case_dark" else "yellow", True)


def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)


if __name__ == "__main__":
    builder.build(scene)
