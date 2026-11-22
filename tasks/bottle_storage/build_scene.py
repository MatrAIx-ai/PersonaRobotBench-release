"""Sideboard with an open two-slot wine rack (left) and two staggered wall shelves (right); wine, olive oil and soda bottles."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def wine_bottle(b, path):
    b.cylinder(path+"/Body", (0, 0, -0.035), 0.0375, 0.24, "darkgreen", True)
    b.cylinder(path+"/Shoulder", (0, 0, 0.085), 0.025, 0.012, "darkgreen", False)
    b.cylinder(path+"/Neck", (0, 0, 0.12), 0.015, 0.07, "darkgreen", True)
    b.cylinder(path+"/Foil", (0, 0, 0.145), 0.016, 0.02, "red", False)
    b.cube(path+"/Label", (0, -0.0376, -0.04), (0.055, 0.002, 0.09), "cream", False)

def square_bottle(b, path):
    b.cube(path+"/Body", (0, 0, -0.03), (0.06, 0.06, 0.20), "yellow", True)
    b.cylinder(path+"/Neck", (0, 0, 0.10), 0.012, 0.06, "yellow", True)
    b.cylinder(path+"/Cap", (0, 0, 0.125), 0.013, 0.01, "darkgreen", False)
    b.cube(path+"/Label", (0, -0.0301, -0.03), (0.045, 0.0005, 0.09), "darkgreen", False)

def soda_bottle(b, path):
    # Flush invisible analytical box pad at z=-0.115 corrects PhysX's 64-vertex hull tilt (+3.6 deg) on soda.usda without GJK cylinder bounce.
    base = b.cube(path+"/Base", (0, 0, -0.113), (0.038, 0.038, 0.004), "glass", True)
    base.CreatePurposeAttr("guide")
    base.CreateVisibilityAttr("invisible")
    b.cylinder(path+"/Body", (0, 0, -0.015), 0.033, 0.20, "glass", True)
    b.cylinder(path+"/Neck", (0, 0, 0.095), 0.014, 0.03, "glass", True)
    b.cylinder(path+"/Cap", (0, 0, 0.1125), 0.015, 0.005, "red", False)
    b.cube(path+"/Label", (0, -0.0331, -0.02), (0.05, 0.0005, 0.08), "red", False)

def scene(b):
    cfg = b.config
    b.table("/World/Sideboard", (0, 0.10, 0), 1.3, 0.5, 0.60, "darkwood", "darkwood")
    b.cube("/World/Sideboard/Wall", (0, 0.40, 1.2), (2.6, 0.06, 2.4), "cream", True)
    # Open two-slot wooden wine rack cradle aligned along X on the left; -X neck overhang keeps G1's left wrist in handshake zero pose.
    b.xform("/World/WineRack", (-0.45, 0.10, 0))
    b.cube("/World/WineRack/Plinth", (0, 0, 0.64), (0.22, 0.20, 0.08), "wood", True)
    b.cube("/World/WineRack/SlotFloor0", (0, -0.0475, 0.685), (0.22, 0.095, 0.01), "wood", True)
    b.cube("/World/WineRack/SlotFloor1", (0, 0.0475, 0.685), (0.22, 0.095, 0.01), "wood", True)
    b.cube("/World/WineRack/SlotRailFront", (0, -0.096, 0.699), (0.22, 0.008, 0.018), "wood", True)
    b.cube("/World/WineRack/SlotRailMid", (0, 0.0, 0.699), (0.22, 0.008, 0.018), "wood", True)
    b.cube("/World/WineRack/SlotRailBack", (0, 0.096, 0.699), (0.22, 0.008, 0.018), "wood", True)
    # Staggered wall shelves over the right half of the sideboard so both shelves have open vertical access.
    b.xform("/World/Shelves", (0.0, 0.0, 0.0))
    for key, cx, z in (("Lower", 0.14, 0.6835), ("Upper", 0.42, 0.7935)):
        b.cube(f"/World/Shelves/{key}Board", (cx, 0.113, z), (0.48, 0.174, 0.0114), "wood", True)
        for i, dx in enumerate((-0.18, 0.18)):
            b.cube(f"/World/Shelves/{key}Bracket{i}", (cx+dx, 0.155, z-0.04), (0.02, 0.10, 0.06), "metal", True)
    for name, obj in cfg["objects"].items():
        b.rigid(obj["prim_path"], obj["initial_position"], obj["mass"])
        {"wine_bottle": wine_bottle, "square_bottle": square_bottle, "soda_bottle": soda_bottle}[obj["shape"]](b, obj["prim_path"])

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
