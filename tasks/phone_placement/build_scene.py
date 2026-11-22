"""Desk with a wireless charging pad (left) and a shallow tray (right); one smartphone."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def phone(b, path):
    b.cube(path+"/Body", (0, 0, 0), (0.075, 0.155, 0.009), "black", True)
    b.cube(path+"/Screen", (0, 0, 0.0048), (0.068, 0.145, 0.0006), "blue", False)
    b.cube(path+"/CameraBump", (-0.022, 0.058, -0.0048), (0.022, 0.022, 0.0006), "grey", False)
    b.cube(path+"/Logo", (0, -0.01, -0.0048), (0.012, 0.014, 0.0006), "silver", False)

def scene(b):
    cfg = b.config
    b.table("/World/Desk", (0, 0, 0), 1.2, 0.6, 0.78, "wood", "metal")
    b.xform("/World/ChargingPad", (-0.25, 0.10, 0))
    b.cylinder("/World/ChargingPad/Disc", (0, 0, 0.785), 0.05, 0.01, "black", True)
    b.cylinder("/World/ChargingPad/Ring", (0, 0, 0.7905), 0.046, 0.001, "teal", False)
    b.cube("/World/ChargingPad/Cable", (0, 0.12, 0.7825), (0.006, 0.16, 0.005), "black", False)
    b.xform("/World/Tray", (0.28, -0.05, 0))  # front right, within the G1's reach
    b.box_open_top("/World/Tray/Box", (0, 0, 0.79), (0.26, 0.20, 0.025), 0.01, "darkwood", True)
    obj = cfg["objects"]["phone"]
    b.rigid(obj["prim_path"], obj["initial_position"], obj["mass"])
    phone(b, obj["prim_path"])

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
