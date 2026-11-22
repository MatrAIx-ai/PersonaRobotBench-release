"""Counter with four groceries and an open two-shelf rack beside it."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

RACK_X0, RACK_X1, RACK_Y0, RACK_Y1 = 0.02, 0.62, -0.15, 0.20
BOARD = 0.025
LOW_TOP, HIGH_TOP = 0.74, 1.02
POST = 0.03

def scene(b):
    cfg = b.config
    b.table("/World/Counter", (-0.37, 0.10, 0), 0.70, 0.60, 0.90, "white", "metal")
    b.xform("/World/Rack")
    r = "/World/Rack"
    cx, cy = (RACK_X0+RACK_X1)/2, (RACK_Y0+RACK_Y1)/2
    w, d = RACK_X1-RACK_X0, RACK_Y1-RACK_Y0
    b.cube(r+"/LowShelf", (cx, cy, LOW_TOP-BOARD/2), (w, d, BOARD), "wood", True)
    b.cube(r+"/HighShelf", (cx, cy, HIGH_TOP-BOARD/2), (w, d, BOARD), "wood", True)
    for i, (x, y) in enumerate(((RACK_X0+POST/2, RACK_Y0+POST/2), (RACK_X1-POST/2, RACK_Y0+POST/2),
                                (RACK_X0+POST/2, RACK_Y1-POST/2), (RACK_X1-POST/2, RACK_Y1-POST/2))):
        b.cube(r+f"/Post{i}", (x, y, HIGH_TOP/2), (POST, POST, HIGH_TOP), "metal", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        shape = obj["shape"]
        if shape == "water_pack":
            b.cube(q+"/Body", (0, 0, -0.003), (0.25, 0.17, 0.114), "blue", True)
            for i, x in enumerate((-0.08, 0.0, 0.08)):
                for j, y in enumerate((-0.042, 0.042)):
                    b.cylinder(q+f"/Cap{i}{j}", (x, y, 0.056), 0.018, 0.008, "white", False)
        elif shape == "rice_bag":
            b.cube(q+"/Body", (0, 0, -0.001), (0.20, 0.12, 0.078), "white", True)
            b.cube(q+"/Label", (0, 0, 0.039), (0.11, 0.07, 0.002), "red", False)
        elif shape == "cereal_box":
            b.cube(q+"/Body", (0.001, 0, 0), (0.078, 0.20, 0.22), "yellow", True)
            b.cube(q+"/Front", (-0.039, 0, 0.02), (0.002, 0.15, 0.13), "orange", False)
        elif shape == "cracker_box":
            b.cube(q+"/Body", (0.001, 0, 0), (0.058, 0.15, 0.18), "red", True)
            b.cube(q+"/Front", (-0.029, 0, 0.02), (0.002, 0.11, 0.09), "cream", False)
        else:
            raise ValueError("unknown shape "+shape)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
