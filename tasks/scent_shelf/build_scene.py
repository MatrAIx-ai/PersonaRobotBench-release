"""Bathroom vanity with a mirror cabinet above it and four toiletry items."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

SHELF_Z = 1.03
CEILING_Z = 1.39
BODY_BOTTOM_Z = SHELF_Z - 0.03
BODY_TOP_Z = CEILING_Z + 0.03
BODY_MID_Z = (BODY_BOTTOM_Z + BODY_TOP_Z) / 2

def scene(b):
    cfg = b.config
    b.xform("/World/Vanity")
    v = "/World/Vanity"
    b.cube(v+"/Top", (0, 0, 0.8875), (1.2, 0.4, 0.025), "grey", True)
    b.cube(v+"/Front", (0, -0.19, 0.4375), (1.2, 0.02, 0.875), "wood", True)
    for i, x in enumerate((-0.59, 0.59)):
        b.cube(v+f"/End{i}", (x, 0.01, 0.4375), (0.02, 0.38, 0.875), "wood", True)
    b.cube(v+"/Back", (0, 0.19, 0.4375), (1.16, 0.02, 0.875), "wood", True)
    b.cube(v+"/Wall", (0, 0.23, 1.2), (2.4, 0.06, 2.4), "cream", True)
    b.cylinder(v+"/Basin", (-0.05, 0.03, 0.901), 0.11, 0.002, "white", False)
    b.cylinder(v+"/Drain", (-0.05, 0.03, 0.9025), 0.015, 0.002, "metal", False)
    b.cylinder(v+"/FaucetPost", (-0.05, 0.165, 0.935), 0.012, 0.07, "silver", True)
    b.cube(v+"/FaucetSpout", (-0.05, 0.125, 0.962), (0.018, 0.08, 0.016), "silver", True)
    b.xform("/World/MirrorCabinet")
    c = "/World/MirrorCabinet"
    height = BODY_TOP_Z - BODY_BOTTOM_Z
    inner = CEILING_Z - SHELF_Z
    b.cube(c+"/Back", (0, 0.18, BODY_MID_Z), (0.42, 0.04, height), "white", True)
    b.cube(c+"/Bottom", (0, 0.08, BODY_BOTTOM_Z+0.015), (0.42, 0.16, 0.03), "white", True)
    b.cube(c+"/Top", (0, 0.08, BODY_TOP_Z-0.015), (0.42, 0.16, 0.03), "white", True)
    for i, x in enumerate((-0.205, 0.205)):
        b.cube(c+f"/Side{i}", (x, 0.08, SHELF_Z+inner/2), (0.01, 0.16, inner), "white", True)
    door = b.fixture_link("cabinet_door")
    d = str(door.GetPath())
    b.cube(d+"/Panel", (0.21, -0.0075, 0), (0.42, 0.015, height), "white", True)
    b.cube(d+"/Mirror", (0.19, -0.0155, 0), (0.32, 0.001, height-0.08), "glass", False)
    b.cube(d+"/Handle", (0.39, -0.025, 0), (0.02, 0.02, 0.10), "silver", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        shape = obj["shape"]
        if shape == "candle":
            b.cylinder(q+"/Wax", (0, 0, -0.003), 0.04, 0.074, "cream", True)
            b.cylinder(q+"/Wick", (0, 0, 0.037), 0.003, 0.006, "black", False)
        elif shape == "aerosol":
            b.cylinder(q+"/Can", (0, 0, -0.015), 0.03, 0.15, "white", True)
            b.cylinder(q+"/Cap", (0, 0, 0.075), 0.024, 0.03, "teal", True)
        elif shape == "pump_bottle":
            b.cylinder(q+"/Bottle", (0, 0, -0.015), 0.03, 0.12, "pink", True)
            b.cylinder(q+"/Pump", (0, 0, 0.06), 0.01, 0.03, "white", True)
            b.cube(q+"/Nozzle", (0.0125, 0, 0.07), (0.025, 0.008, 0.008), "white", False)
        elif shape == "soap_bar":
            b.cube(q+"/Body", (0, 0, 0), (0.09, 0.06, 0.03), "white", True)
        else:
            raise ValueError(f"unknown shape {shape!r} for {name}")

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
