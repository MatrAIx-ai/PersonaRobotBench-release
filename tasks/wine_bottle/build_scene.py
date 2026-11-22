"""Sideboard with a two-slot wine rack (left) and a raised shelf (right); one corked wine bottle."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def wine_bottle(b, path, color="darkgreen"):
    b.cylinder(path+"/Body", (0, 0, -0.035), 0.0375, 0.24, color, True)
    b.cylinder(path+"/Shoulder", (0, 0, 0.085), 0.025, 0.012, color, False)
    b.cylinder(path+"/Neck", (0, 0, 0.12), 0.015, 0.07, color, True)
    b.cylinder(path+"/Foil", (0, 0, 0.145), 0.016, 0.02, "red", False)
    b.cube(path+"/Label", (0, -0.0376, -0.04), (0.055, 0.002, 0.09), "cream", False)

def scene(b):
    cfg = b.config
    # Sideboard: the common initial support.
    b.table("/World/Sideboard", (0, 0.10, 0), 1.3, 0.5, 0.78, "darkwood", "darkwood")
    # Wine rack on the left: plinth plus two U-shaped cradles whose floors sit at z=0.93.
    b.xform("/World/WineRack", (-0.375, 0.11, 0))
    b.cube("/World/WineRack/Plinth", (0, 0, 0.855), (0.30, 0.38, 0.15), "wood", True)
    for i, x in enumerate((-0.08, 0.08)):
        b.cube(f"/World/WineRack/SlotFloor{i}", (x, 0, 0.9225), (0.12, 0.36, 0.015), "wood", True)
        for j, dx in enumerate((-0.0625, 0.0625)):
            b.cube(f"/World/WineRack/SlotRail{i}_{j}", (x+dx, 0, 0.95), (0.015, 0.36, 0.04), "wood", True)
    # Raised shelf on the right with two brackets.
    b.xform("/World/Shelf", (0.40, 0.11, 0))
    b.cube("/World/Shelf/Board", (0, 0, 0.915), (0.48, 0.26, 0.03), "wood", True)
    for i, x in enumerate((-0.19, 0.19)):
        b.cube(f"/World/Shelf/Bracket{i}", (x, 0.03, 0.84), (0.04, 0.18, 0.12), "metal", True)
    obj = cfg["objects"]["wine_bottle"]
    b.rigid(obj["prim_path"], obj["initial_position"], obj["mass"])
    wine_bottle(b, obj["prim_path"])

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
