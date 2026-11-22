"""Table in front of a window with a windowsill; a plant stand to the right; one potted plant."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def potted_plant(b, path):
    b.cylinder(path+"/Pot", (0, 0, -0.07), 0.08, 0.16, "terracotta", True)
    b.cylinder(path+"/Rim", (0, 0, 0.012), 0.085, 0.012, "terracotta", False)
    b.cylinder(path+"/Soil", (0, 0, 0.012), 0.075, 0.014, "brown", False)
    b.sphere(path+"/Foliage", (0, 0, 0.08), (0.22, 0.22, 0.16), "green", True)
    b.sphere(path+"/FoliageTop", (0.03, -0.02, 0.12), (0.12, 0.12, 0.08), "darkgreen", False)

def scene(b):
    cfg = b.config
    b.table("/World/Table", (0, 0, 0), 1.0, 0.6, 0.78, "wood", "metal")
    # Back wall with a window and a windowsill (surface z=0.95).
    b.xform("/World/Window")
    b.cube("/World/Window/Wall", (0, 0.70, 1.1), (2.2, 0.06, 2.2), "cream", True)
    b.cube("/World/Window/Sill", (0, 0.55, 0.935), (0.9, 0.22, 0.03), "white", True)
    for i, x in enumerate((-0.42, 0.42)):
        b.cube(f"/World/Window/SillSupport{i}", (x, 0.60, 0.87), (0.04, 0.12, 0.10), "white", True)
    b.cube("/World/Window/Pane", (0, 0.665, 1.55), (0.9, 0.01, 1.1), "glass", False)
    b.cube("/World/Window/FrameTop", (0, 0.66, 2.12), (0.96, 0.03, 0.04), "white", False)
    for i, x in enumerate((-0.47, 0.47)):
        b.cube(f"/World/Window/FrameSide{i}", (x, 0.66, 1.55), (0.04, 0.03, 1.18), "white", False)
    b.cube("/World/Window/Mullion", (0, 0.66, 1.55), (0.03, 0.025, 1.1), "white", False)
    # Plant stand on the right (surface z=0.55).
    b.xform("/World/PlantStand", (0.75, 0.0, 0))
    b.cube("/World/PlantStand/Top", (0, 0, 0.535), (0.35, 0.35, 0.03), "darkwood", True)
    for i, (x, y) in enumerate(((-0.14, -0.14), (0.14, -0.14), (-0.14, 0.14), (0.14, 0.14))):
        b.cube(f"/World/PlantStand/Leg{i}", (x, y, 0.26), (0.03, 0.03, 0.52), "darkwood", True)
    obj = cfg["objects"]["plant"]
    b.rigid(obj["prim_path"], obj["initial_position"], obj["mass"])
    potted_plant(b, obj["prim_path"])

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
