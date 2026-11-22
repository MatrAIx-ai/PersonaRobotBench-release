"""Kitchen sink counter with an under-sink cabinet (hinged door) and a portable caddy; spray bottle, brush, sponge."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def scene(b):
    cfg = b.config
    b.xform("/World/Counter")
    b.cube("/World/Counter/Top", (0, 0, 0.855), (1.4, 0.6, 0.05), "white", True)
    b.cube("/World/Counter/Wall", (0, 0.33, 1.2), (2.6, 0.06, 2.4), "cream", True)
    b.cylinder("/World/Counter/Tap", (0, 0.22, 0.95), 0.012, 0.14, "silver", True)
    b.cube("/World/Counter/BasinRim", (0, 0.02, 0.881), (0.36, 0.30, 0.002), "grey", False)
    for i, x in enumerate((-0.69, 0.69)):
        b.cube(f"/World/Counter/EndPanel{i}", (x, 0, 0.415), (0.02, 0.6, 0.83), "white", True)
    for i, x in enumerate((-0.47, 0.47)):
        b.cube(f"/World/Counter/SidePanel{i}", (x, -0.29, 0.415), (0.42, 0.02, 0.83), "white", True)
    # Under-sink cabinet: 0.45 wide opening, shelf at z=0.50, door hinged on the left edge.
    b.xform("/World/SinkCabinet")
    c = "/World/SinkCabinet"
    b.cube(c+"/Shelf", (0, 0, 0.485), (0.45, 0.56, 0.03), "white", True)
    b.cube(c+"/Floor", (0, 0, 0.05), (0.45, 0.56, 0.02), "white", True)
    b.cube(c+"/Back", (0, 0.29, 0.415), (0.45, 0.02, 0.83), "white", True)
    for i, x in enumerate((-0.235, 0.235)):
        b.cube(c+f"/Side{i}", (x, 0, 0.415), (0.02, 0.6, 0.83), "white", True)
    door = b.fixture_link("cabinet_door")
    d = str(door.GetPath())
    b.cube(d+"/Panel", (0.225, -0.0075, 0), (0.45, 0.015, 0.66), "cream", True)
    b.cube(d+"/Handle", (0.41, -0.025, 0.05), (0.02, 0.02, 0.12), "silver", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"])
        if obj["shape"] == "spray_bottle":
            b.cylinder(q+"/Body", (0, 0, -0.04), 0.035, 0.17, "blue", True)
            b.cube(q+"/Head", (0, -0.015, 0.09), (0.05, 0.07, 0.06), "white", True)
            b.cube(q+"/Nozzle", (0, -0.06, 0.10), (0.02, 0.03, 0.02), "white", True)
            b.cube(q+"/Trigger", (0, -0.045, 0.05), (0.015, 0.02, 0.05), "white", False)
        elif obj["shape"] == "brush":
            b.cube(q+"/Handle", (0, -0.065, 0.005), (0.03, 0.09, 0.025), "yellow", True)
            b.cube(q+"/Head", (0, 0.045, 0), (0.06, 0.13, 0.03), "yellow", True)
            b.cube(q+"/Bristles", (0, 0.045, -0.02), (0.055, 0.12, 0.01), "white", True)
        elif obj["shape"] == "sponge":
            b.cube(q+"/Body", (0, 0, -0.003), (0.10, 0.07, 0.024), "yellow", True)
            b.cube(q+"/Scrub", (0, 0, 0.012), (0.10, 0.07, 0.006), "green", True)
        elif obj["shape"] == "caddy":
            b.box_open_top(q+"/Box", (0, 0, -0.04), (0.32, 0.20, 0.09), 0.01, "grey", True)
            b.cube(q+"/HandleBar", (0, 0, 0.06), (0.02, 0.18, 0.015), "grey", False)
            for i, y in enumerate((-0.09, 0.09)):
                b.cube(q+f"/HandlePost{i}", (0, y, 0.025), (0.02, 0.012, 0.07), "grey", False)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
