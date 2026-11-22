"""Desk with a wireless charging pad, a watch dock and a sliding drawer (starts open); phone, earbuds case and watch."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def scene(b):
    cfg = b.config
    b.table("/World/Desk", (0, 0, 0), 1.2, 0.6, 0.78, "wood", "metal")
    b.xform("/World/ChargingPad", (0.06, -0.10, 0))
    b.cylinder("/World/ChargingPad/Disc", (0, 0, 0.785), 0.05, 0.01, "black", True)
    b.cylinder("/World/ChargingPad/Ring", (0, 0, 0.7905), 0.046, 0.001, "teal", False)
    b.cube("/World/ChargingPad/Cable", (0, 0.12, 0.7825), (0.006, 0.16, 0.005), "black", False)
    b.xform("/World/WatchDock", (0.36, -0.10, 0))
    b.cube("/World/WatchDock/Block", (0, 0, 0.805), (0.06, 0.06, 0.05), "white", True)
    b.cylinder("/World/WatchDock/Puck", (0, 0, 0.8325), 0.02, 0.005, "silver", False)
    b.cube("/World/WatchDock/Cable", (0, 0.10, 0.7825), (0.006, 0.14, 0.005), "white", False)
    # Drawer carcass under the desk top (left); the drawer itself is a prismatic link.
    b.xform("/World/DeskDrawer")
    d = "/World/DeskDrawer"
    for i, x in enumerate((-0.56, -0.14)):
        b.cube(d+f"/Side{i}", (x, 0.10, 0.655), (0.02, 0.44, 0.15), "wood", True)
    b.cube(d+"/Bottom", (-0.35, 0.10, 0.575), (0.44, 0.44, 0.02), "wood", True)
    b.cube(d+"/Back", (-0.35, 0.33, 0.655), (0.44, 0.02, 0.15), "wood", True)
    link = b.fixture_link("desk_drawer")
    p = str(link.GetPath())
    b.box_open_top(p+"/Box", (0, 0, 0), (0.36, 0.40, 0.10), 0.012, "wood", True)
    b.cube(p+"/Front", (0, -0.21, 0.055), (0.42, 0.02, 0.16), "cream", True)
    b.cube(p+"/Handle", (0, -0.235, 0.06), (0.12, 0.03, 0.02), "metal", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        if obj["shape"] == "phone":
            b.cube(q+"/Body", (0, 0, 0), (0.075, 0.155, 0.009), "black", True)
            b.cube(q+"/Screen", (0, 0, 0.0048), (0.068, 0.145, 0.0006), "blue", False)
            b.cube(q+"/CameraBump", (-0.022, 0.058, -0.0048), (0.022, 0.022, 0.0006), "grey", False)
        elif obj["shape"] == "earbuds_case":
            b.cube(q+"/Case", (0, 0, 0), (0.05, 0.06, 0.025), "white", True)
            b.cube(q+"/Seam", (0, 0, 0.003), (0.0505, 0.0605, 0.001), "grey", False)
            b.cylinder(q+"/Light", (0, -0.025, 0.004), 0.002, 0.0702, "green", False, "Y")
        elif obj["shape"] == "watch":
            b.cylinder(q+"/Case", (0, 0, 0), 0.0225, 0.012, "black", True)
            b.cylinder(q+"/Face", (0, 0, 0.0063), 0.019, 0.0006, "blue", False)
            for i, y in enumerate((-0.04, 0.04)):
                b.cube(q+f"/Strap{i}", (0, y, -0.003), (0.022, 0.04, 0.004), "black", False)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
