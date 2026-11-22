"""Bathroom vanity with two toothbrush cups, a wall-mounted mirror cabinet with a hinged door; toothbrush, toothpaste, lotion."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def scene(b):
    cfg = b.config
    b.table("/World/Vanity", (0, 0, 0), 1.2, 0.5, 0.85, "white", "white")
    b.cube("/World/Vanity/Front", (0, -0.24, 0.41), (1.2, 0.02, 0.82), "cream", True)
    b.cylinder("/World/Vanity/BasinRim", (0, 0.05, 0.851), 0.17, 0.002, "grey", False)
    b.cylinder("/World/Vanity/Tap", (0, 0.20, 0.92), 0.012, 0.14, "silver", True)
    b.cube("/World/Vanity/Wall", (0, 0.28, 1.2), (2.4, 0.06, 2.4), "cream", True)
    for key, x in (("CupLeft", -0.35), ("CupRight", 0.35)):
        b.xform(f"/World/{key}", (x, 0.10, 0))
        b.cylinder(f"/World/{key}/Bottom", (0, 0, 0.855), 0.036, 0.01, "white", True)
        b.ring(f"/World/{key}", (0, 0, 0.905), 0.033, 0.09, "white", 20, 0.006)
    # Mirror cabinet: body on the wall, interior shelf at z=1.08, door hinged on the left edge.
    b.xform("/World/MirrorCabinet")
    c = "/World/MirrorCabinet"
    b.cube(c+"/Back", (0, 0.245, 1.30), (0.5, 0.01, 0.5), "white", True)
    b.cube(c+"/Bottom", (0, 0.18, 1.065), (0.5, 0.14, 0.03), "white", True)
    b.cube(c+"/Top", (0, 0.18, 1.535), (0.5, 0.14, 0.03), "white", True)
    for i, x in enumerate((-0.245, 0.245)):
        b.cube(c+f"/Side{i}", (x, 0.18, 1.30), (0.01, 0.14, 0.5), "white", True)
    door = b.fixture_link("cabinet_door")
    d = str(door.GetPath())
    b.cube(d+"/Panel", (0.25, -0.0075, 0), (0.5, 0.015, 0.5), "white", True)
    b.cube(d+"/Mirror", (0.25, -0.0155, 0), (0.46, 0.001, 0.46), "glass", False)
    b.cube(d+"/Knob", (0.46, -0.025, -0.05), (0.02, 0.02, 0.02), "silver", True)
    for name, obj in cfg["objects"].items():
        p = obj["prim_path"]
        b.rigid(p, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        if obj["shape"] == "toothbrush":
            b.cylinder(p+"/Handle", (0, 0, -0.02), 0.0075, 0.15, "blue", True)
            b.cube(p+"/Head", (0, 0, 0.075), (0.015, 0.012, 0.04), "blue", True)
            b.cube(p+"/Bristles", (0, -0.008, 0.075), (0.012, 0.004, 0.03), "white", False)
        elif obj["shape"] == "toothpaste":
            b.cube(p+"/Tube", (0, 0.02, 0), (0.04, 0.13, 0.035), "white", True)
            b.cylinder(p+"/Cap", (0, -0.065, 0), 0.012, 0.04, "red", True, "Y")
            b.cube(p+"/Stripe", (0, 0.02, 0.0178), (0.03, 0.10, 0.0005), "red", False)
        elif obj["shape"] == "lotion":
            b.cylinder(p+"/Bottle", (0, 0, -0.02), 0.03, 0.14, "cream", True)
            b.cylinder(p+"/Pump", (0, 0, 0.065), 0.01, 0.03, "silver", True)
            b.cube(p+"/Nozzle", (0.015, 0, 0.082), (0.03, 0.01, 0.008), "silver", False)
            b.cube(p+"/Label", (0, -0.0301, -0.02), (0.04, 0.0005, 0.07), "teal", False)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
