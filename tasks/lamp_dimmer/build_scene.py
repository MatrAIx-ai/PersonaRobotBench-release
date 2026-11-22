"""Desk with a lamp whose rotary dimmer knob is a passive revolute joint (0-270 deg); nothing to carry."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def scene(b):
    b.table("/World/Desk", (0, 0, 0), 1.2, 0.6, 0.78, "wood", "metal")
    b.xform("/World/DeskLamp")
    b.cylinder("/World/DeskLamp/Base", (0.30, 0.12, 0.795), 0.09, 0.03, "metal", True)
    b.cube("/World/DeskLamp/KnobHousing", (0.30, 0.01, 0.80), (0.07, 0.06, 0.04), "metal", True)
    b.cylinder("/World/DeskLamp/Stem", (0.30, 0.16, 1.0), 0.012, 0.38, "silver", True)
    b.cylinder("/World/DeskLamp/Arm", (0.30, 0.10, 1.19), 0.01, 0.16, "silver", False, "Y")
    b.cone("/World/DeskLamp/Shade", (0.30, 0.02, 1.15), 0.11, 0.14, "cream", True)
    b.cylinder("/World/DeskLamp/Bulb", (0.30, 0.02, 1.09), 0.03, 0.02, "yellow", False)
    knob = b.fixture_link("dimmer_knob")
    path = str(knob.GetPath())
    b.cylinder(path+"/Dial", (0, 0, 0.022), 0.0175, 0.016, "black", True)
    b.cube(path+"/Ridge", (0, 0, 0.036), (0.034, 0.008, 0.012), "black", True)
    b.cube(path+"/Pointer", (0.012, 0, 0.0305), (0.008, 0.0025, 0.002), "white", False)
    for i, a in enumerate((0, 90, 180, 270)):
        import math
        b.cube(f"/World/DeskLamp/Tick{i}", (0.30+0.028*math.cos(math.radians(a)), 0.01+0.028*math.sin(math.radians(a)), 0.8205), (0.006, 0.0015, 0.001), "white", False, a)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
