"""Kitchen counter with an upper cabinet (hinged door), a counter drawer (prismatic) and a cup rack; plate, bowl, cup."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def scene(b):
    cfg = b.config
    b.table("/World/Counter", (0, 0, 0), 1.4, 0.6, 0.88, "white", "white")
    b.cube("/World/Counter/Wall", (0, 0.43, 1.2), (2.6, 0.06, 2.4), "cream", True)
    b.cube("/World/Counter/Front", (0, -0.11, 0.42), (1.4, 0.02, 0.84), "white", True)
    b.cube("/World/Counter/DryingMat", (-0.30, -0.17, 0.8815), (0.60, 0.24, 0.003), "grey", False)
    # Upper cabinet: body on the wall above the left half; shelf z=1.00; door hinged on the left edge (x=-0.72).
    b.xform("/World/UpperCabinet")
    c = "/World/UpperCabinet"
    b.cube(c+"/Back", (-0.42, 0.340, 1.23), (0.6, 0.02, 0.5), "white", True)
    b.cube(c+"/Bottom", (-0.42, 0.125, 0.99), (0.6, 0.45, 0.02), "white", True)
    b.cube(c+"/Top", (-0.42, 0.125, 1.47), (0.6, 0.45, 0.02), "white", True)
    for i, x in enumerate((-0.7125, -0.1275)):
        b.cube(c+f"/Side{i}", (x, 0.125, 1.23), (0.015, 0.45, 0.5), "white", True)
    door = b.fixture_link("cabinet_door")
    d = str(door.GetPath())
    b.cube(d+"/Panel", (0.30, -0.01, 0), (0.6, 0.02, 0.5), "cream", True)
    b.cube(d+"/Handle", (0.44, -0.04, -0.06), (0.025, 0.025, 0.14), "silver", True)
    # Shallow drawer under the counter on the center-right (starts open, floor z=0.765, rim z=0.805).
    b.xform("/World/CounterDrawer")
    r = "/World/CounterDrawer"
    for i, x in enumerate((0.006, 0.494)):
        b.cube(r+f"/Side{i}", (x, 0.03, 0.791), (0.012, 0.46, 0.088), "white", True)
    b.cube(r+"/Bottom", (0.25, 0.03, 0.741), (0.5, 0.46, 0.012), "white", True)
    b.cube(r+"/Back", (0.25, 0.254, 0.791), (0.476, 0.012, 0.088), "white", True)
    link = b.fixture_link("drawer")
    p = str(link.GetPath())
    b.box_open_top(p+"/Box", (0, 0, 0.014), (0.456, 0.42, 0.052), 0.01, "wood", True)
    b.cube(p+"/Front", (0, -0.206, 0.014), (0.456, 0.016, 0.052), "white", True)
    b.cube(p+"/Handle", (0, -0.227, 0.015), (0.14, 0.026, 0.024), "silver", True)
    # Cup rack: platform at z=0.93 on the right counter, clear of the open drawer.
    b.xform("/World/CupRack", (0.59, -0.12, 0))
    b.cube("/World/CupRack/Top", (0, 0, 0.92), (0.22, 0.22, 0.02), "wood", True)
    for i, (x, y) in enumerate(((-0.09, -0.09), (0.09, -0.09), (-0.09, 0.09), (0.09, 0.09))):
        b.cube(f"/World/CupRack/Leg{i}", (x, y, 0.895), (0.02, 0.02, 0.03), "wood", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"])
        if obj["shape"] == "plate":
            b.cylinder(q+"/Disc", (0, 0, 0), 0.12, 0.02, "white", True)
            b.cylinder(q+"/Ring", (0, 0, 0.0101), 0.09, 0.0005, "blue", False)
        elif obj["shape"] == "bowl":
            b.cylinder(q+"/Bottom", (0, 0, -0.03), 0.05, 0.01, "white", True)
            b.ring(q, (0, 0, 0.005), 0.075, 0.06, "white", 20, 0.006)
            b.cylinder(q+"/Rim", (0, 0, 0.035), 0.081, 0.004, "teal", False)
        elif obj["shape"] == "cup":
            b.cylinder(q+"/Bottom", (0, 0, -0.042), 0.038, 0.006, "white", True)
            b.ring(q, (0, 0, 0.003), 0.036, 0.084, "white", 20, 0.005)
            b.cube(q+"/Handle", (0.05, 0, 0), (0.025, 0.012, 0.05), "white", True)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
