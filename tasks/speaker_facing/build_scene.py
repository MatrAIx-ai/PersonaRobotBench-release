"""Living-room wall shelf above a side table; a sofa (front-left) and a desk (front-right) are facing landmarks; one speaker."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def speaker(b, path):
    b.cube(path+"/Body", (0, 0, 0), (0.18, 0.09, 0.10), "black", True)
    b.cube(path+"/Grille", (0, 0.0455, 0), (0.17, 0.001, 0.09), "grey", False)
    b.cube(path+"/Logo", (0, 0.0462, -0.035), (0.03, 0.001, 0.008), "silver", False)
    for i, x in enumerate((-0.03, 0.0, 0.03)):
        b.cylinder(path+f"/Button{i}", (x, 0, 0.0505), 0.006, 0.001, "silver", False)

def scene(b):
    cfg = b.config
    b.table("/World/SideTable", (0, -1.35, 0), 0.8, 0.5, 0.78, "wood", "metal")
    b.xform("/World/Shelf")
    b.cube("/World/Shelf/Wall", (0, 0.62, 1.1), (3.0, 0.06, 2.2), "cream", True)
    b.cube("/World/Shelf/Board", (0, 0.45, 0.985), (1.0, 0.28, 0.03), "wood", True)
    for i, x in enumerate((-0.42, 0.42)):
        b.cube(f"/World/Shelf/Bracket{i}", (x, 0.52, 0.9), (0.04, 0.14, 0.14), "metal", True)
    b.cube("/World/Shelf/CentreMark", (0, 0.45, 1.0005), (0.004, 0.28, 0.001), "black", False)
    # Landmarks: sofa (front-left) and desk (front-right), visual only.
    b.xform("/World/Sofa", (-1.3, -0.6, 0))
    b.cube("/World/Sofa/Seat", (0, 0, 0.22), (0.9, 0.8, 0.44), "blue", False)
    b.cube("/World/Sofa/Back", (0, 0.33, 0.6), (0.9, 0.14, 0.4), "blue", False)
    for i, x in enumerate((-0.4, 0.4)):
        b.cube(f"/World/Sofa/Arm{i}", (x, 0, 0.3), (0.1, 0.8, 0.6), "teal", False)
    b.xform("/World/Desk", (1.3, -0.6, 0))
    b.cube("/World/Desk/Top", (0, 0, 0.755), (0.9, 0.5, 0.05), "darkwood", False)
    for i, (x, y) in enumerate(((-0.4, -0.2), (0.4, -0.2), (-0.4, 0.2), (0.4, 0.2))):
        b.cube(f"/World/Desk/Leg{i}", (x, y, 0.365), (0.05, 0.05, 0.73), "metal", False)
    b.cube("/World/Desk/Monitor", (0, 0.15, 0.98), (0.5, 0.03, 0.3), "black", False)
    obj = cfg["objects"]["speaker"]
    b.rigid(obj["prim_path"], obj["initial_position"], obj["mass"])
    speaker(b, obj["prim_path"])

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
