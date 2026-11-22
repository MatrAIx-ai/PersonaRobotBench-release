"""Entryway console table with a letter tray (left) and a wall cubby (right); two letters, a magazine and a parcel."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def scene(b):
    cfg = b.config
    b.table("/World/ConsoleTable", (0, 0, 0), 1.2, 0.4, 0.85, "darkwood", "darkwood")
    b.cube("/World/ConsoleTable/Wall", (0, 0.53, 1.2), (2.6, 0.06, 2.4), "cream", True)
    b.xform("/World/LetterTray", (-0.40, 0.05, 0))
    b.box_open_top("/World/LetterTray/Box", (0, 0, 0.855), (0.26, 0.34, 0.05), 0.008, "grey", True)
    b.xform("/World/Cubby", (0.45, 0.35, 0))
    b.cube("/World/Cubby/Bottom", (0, 0, 1.0), (0.30, 0.30, 0.02), "wood", True)
    b.cube("/World/Cubby/Top", (0, 0, 1.30), (0.30, 0.30, 0.02), "wood", True)
    for i, x in enumerate((-0.145, 0.145)):
        b.cube(f"/World/Cubby/Side{i}", (x, 0, 1.15), (0.01, 0.30, 0.30), "wood", True)
    b.cube("/World/Cubby/Back", (0, 0.145, 1.15), (0.30, 0.01, 0.30), "wood", True)
    for name, obj in cfg["objects"].items():
        p = obj["prim_path"]
        b.rigid(p, obj["initial_position"], obj["mass"])
        if obj["shape"] == "letter":
            b.cube(p+"/Envelope", (0, 0, 0), (0.11, 0.22, 0.012), obj["color"], True)
            b.cube(p+"/Stamp", (0.035, 0.085, 0.0023), (0.02, 0.025, 0.0005), "red", False)
            b.cube(p+"/Address", (0, -0.01, 0.0023), (0.06, 0.03, 0.0005), "grey", False)
        elif obj["shape"] == "magazine":
            b.cube(p+"/Pages", (0, 0, 0), (0.21, 0.28, 0.008), "white", True)
            b.cube(p+"/Cover", (0, 0, 0.0043), (0.21, 0.28, 0.0006), "orange", False)
            b.cube(p+"/Title", (0, 0.10, 0.0047), (0.15, 0.03, 0.0004), "white", False)
        elif obj["shape"] == "parcel":
            b.cube(p+"/Box", (0, 0, 0), (0.18, 0.14, 0.10), "brown", True)
            b.cube(p+"/Tape", (0, 0, 0.0503), (0.03, 0.14, 0.0005), "cream", False)
            b.cube(p+"/Label", (0.04, -0.03, 0.0503), (0.06, 0.04, 0.0005), "white", False)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
