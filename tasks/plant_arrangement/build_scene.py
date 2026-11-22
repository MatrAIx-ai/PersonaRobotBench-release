"""Table before a window with a long windowsill; plant stand and low stool to the right; cactus, fern, watering can."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def potted_plant(b, path):
    b.cylinder(path+"/Pot", (0, 0, -0.07), 0.08, 0.16, "terracotta", True)
    b.cylinder(path+"/Soil", (0, 0, 0.012), 0.075, 0.014, "brown", False)
    b.sphere(path+"/Foliage", (0, 0, 0.08), (0.22, 0.22, 0.16), "green", True)
    b.sphere(path+"/FoliageTop", (0.03, -0.02, 0.12), (0.12, 0.12, 0.08), "darkgreen", False)

def cactus(b, path):
    b.cylinder(path+"/Pot", (0, 0, -0.045), 0.06, 0.12, "white", True)
    b.cylinder(path+"/Soil", (0, 0, 0.016), 0.055, 0.008, "brown", False)
    b.cylinder(path+"/Body", (0, 0, 0.06), 0.035, 0.09, "darkgreen", True)
    b.cylinder(path+"/Arm", (0.045, 0, 0.055), 0.015, 0.05, "darkgreen", False)
    b.sphere(path+"/Flower", (0, 0, 0.105), (0.03, 0.03, 0.02), "pink", False)

def watering_can(b, path):
    b.cylinder(path+"/Body", (0, 0, -0.01), 0.06, 0.16, "teal", True)
    b.cylinder(path+"/Spout", (0.09, 0, 0.03), 0.012, 0.14, "teal", True, "X")
    b.cube(path+"/Handle", (-0.05, 0, 0.07), (0.05, 0.02, 0.04), "teal", True)
    b.cube(path+"/HandleTop", (-0.02, 0, 0.085), (0.11, 0.02, 0.01), "teal", False)

def scene(b):
    cfg = b.config
    b.table("/World/Table", (0, 0, 0), 1.0, 0.6, 0.78, "wood", "metal")
    b.xform("/World/Window")
    b.cube("/World/Window/Wall", (0, 0.70, 1.1), (2.6, 0.06, 2.2), "cream", True)
    b.cube("/World/Window/Sill", (0, 0.55, 0.935), (1.0, 0.22, 0.03), "white", True)
    for i, x in enumerate((-0.47, 0.47)):
        b.cube(f"/World/Window/SillSupport{i}", (x, 0.60, 0.87), (0.04, 0.12, 0.10), "white", True)
    b.cube("/World/Window/Pane", (0, 0.665, 1.55), (1.0, 0.01, 1.1), "glass", False)
    b.cube("/World/Window/FrameTop", (0, 0.66, 2.12), (1.06, 0.03, 0.04), "white", False)
    for i, x in enumerate((-0.52, 0.52)):
        b.cube(f"/World/Window/FrameSide{i}", (x, 0.66, 1.55), (0.04, 0.03, 1.18), "white", False)
    b.cube("/World/Window/Mullion", (0, 0.66, 1.55), (0.03, 0.025, 1.1), "white", False)
    b.xform("/World/PlantStand", (0.75, 0.0, 0))
    b.cube("/World/PlantStand/Top", (0, 0, 0.535), (0.40, 0.40, 0.03), "darkwood", True)
    for i, (x, y) in enumerate(((-0.17, -0.17), (0.17, -0.17), (-0.17, 0.17), (0.17, 0.17))):
        b.cube(f"/World/PlantStand/Leg{i}", (x, y, 0.26), (0.03, 0.03, 0.52), "darkwood", True)
    b.xform("/World/LowStool", (0.75, 0.45, 0))
    b.cube("/World/LowStool/Top", (0, 0, 0.435), (0.30, 0.30, 0.03), "darkwood", True)
    for i, (x, y) in enumerate(((-0.12, -0.12), (0.12, -0.12), (-0.12, 0.12), (0.12, 0.12))):
        b.cube(f"/World/LowStool/Leg{i}", (x, y, 0.21), (0.03, 0.03, 0.42), "darkwood", True)
    for name, obj in cfg["objects"].items():
        b.rigid(obj["prim_path"], obj["initial_position"], obj["mass"])
        {"cactus": cactus, "potted_plant": potted_plant, "watering_can": watering_can}[obj["shape"]](b, obj["prim_path"])

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
