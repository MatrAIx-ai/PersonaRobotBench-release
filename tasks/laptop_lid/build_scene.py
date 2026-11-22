"""Desk with a laptop whose lid is a passive revolute joint; the laptop starts closed at the right end of the desk."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def chair(b, path, center=(0, 0.65, 0)):
    """A compact chair behind the desk, leaving the front approach clear."""
    x, y, _ = center
    b.cube(path+"/Seat", (x, y, 0.46), (0.46, 0.46, 0.06), "wood", True)
    b.cube(path+"/Back", (x, y+0.19, 0.78), (0.46, 0.06, 0.62), "wood", True)
    for i, (dx, dy) in enumerate(((-0.18, -0.16), (0.18, -0.16), (-0.18, 0.16), (0.18, 0.16))):
        b.cube(path+f"/Leg{i}", (x+dx, y+dy, 0.22), (0.045, 0.045, 0.44), "metal", True)

def scene(b):
    b.table("/World/Desk", (0, 0, 0), 1.2, 0.6, 0.78, "wood", "metal")
    chair(b, "/World/Chair")
    base, links = b.object_articulation("laptop")
    p = str(base.GetPath())
    b.cube(p+"/Base", (0, 0, 0), (0.32, 0.22, 0.012), "silver", True)
    b.cube(p+"/Keyboard", (0, 0.02, 0.0063), (0.26, 0.10, 0.0006), "black", False)
    b.cube(p+"/Trackpad", (0, -0.07, 0.0063), (0.09, 0.05, 0.0006), "grey", False)
    lid = str(links["lid"].GetPath())
    b.cube(lid+"/Panel", (0, -0.105, 0.003), (0.32, 0.21, 0.006), "silver", True)
    b.cube(lid+"/Screen", (0, -0.105, -0.0003), (0.30, 0.19, 0.0006), "blue", False)
    b.cube(lid+"/Logo", (0, -0.105, 0.0063), (0.03, 0.03, 0.0006), "white", False)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
