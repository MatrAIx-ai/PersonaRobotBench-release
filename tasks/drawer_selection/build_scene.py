"""A two-drawer cabinet in front of the robot; both drawers are passive prismatic joints that start closed."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def drawer_geometry(b, path):
    # Link origin = centre of the drawer floor's top face at the closed position.
    b.box_open_top(path+"/Box", (0, 0, 0), (0.44, 0.44, 0.20), 0.015, "wood", True)
    b.cube(path+"/Front", (0, -0.23, 0.11), (0.48, 0.02, 0.30), "cream", True)
    b.cube(path+"/Handle", (0, -0.255, 0.12), (0.12, 0.03, 0.02), "metal", True)
    for i, x in enumerate((-0.06, 0.06)):
        b.cube(path+f"/HandlePost{i}", (x, -0.247, 0.12), (0.012, 0.014, 0.012), "metal", True)

def scene(b):
    b.xform("/World/DrawerUnit")
    u = "/World/DrawerUnit"
    b.cube(u+"/Top", (0, 0.10, 0.77), (0.50, 0.50, 0.02), "wood", True)
    b.cube(u+"/Divider", (0, 0.12, 0.45), (0.46, 0.46, 0.02), "wood", True)
    b.cube(u+"/Bottom", (0, 0.10, 0.09), (0.50, 0.50, 0.02), "wood", True)
    for i, x in enumerate((-0.24, 0.24)):
        b.cube(u+f"/Side{i}", (x, 0.10, 0.39), (0.02, 0.50, 0.78), "wood", True)
    b.cube(u+"/Back", (0, 0.34, 0.39), (0.50, 0.02, 0.78), "wood", True)
    for i, x in enumerate((-0.22, 0.22)):
        b.cube(u+f"/Foot{i}", (x, 0.10, 0.04), (0.04, 0.46, 0.08), "metal", True)
    for name in ("top_drawer", "bottom_drawer"):
        link = b.fixture_link(name)
        drawer_geometry(b, str(link.GetPath()))

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
