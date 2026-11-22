"""Side table with a fixed pile of magazines (left) and an upright magazine rack (right); one loose magazine."""
from pathlib import Path
from pxr import Gf
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def magazine(b, path, cover="orange"):
    b.cube(path+"/Pages", (0, 0, 0), (0.21, 0.28, 0.008), "white", True)
    b.cube(path+"/Cover", (0, 0, 0.0043), (0.21, 0.28, 0.0006), cover, False)
    b.cube(path+"/Title", (0, 0.10, 0.0047), (0.15, 0.03, 0.0004), "white", False)

def scene(b):
    cfg = b.config
    b.table("/World/SideTable", (0, 0, 0), 0.9, 0.5, 0.70, "darkwood", "metal")
    b.xform("/World/Pile", (-0.25, 0.10, 0))
    for i, color in enumerate(("blue", "teal", "red")):
        b.cube(f"/World/Pile/Magazine{i}", (0.004*i, -0.003*i, 0.704+0.008*i), (0.21, 0.28, 0.008), color, True)
    # Keep the rack fully supported by the 0.90 m-wide table (table edge x=.45).
    # A low, wide slot leaves the standing magazine and the receiving hand accessible.
    rack = b.xform("/World/MagazineRack", (0.26, 0.10, 0.704))
    rack.AddScaleOp().Set(Gf.Vec3f(1, 2.5, 0.2))
    b.box_open_top("/World/MagazineRack/Box", (0, 0, 0.006), (0.34, 0.07, 0.30), 0.006, "black", True)
    # Two low rails hold the thin magazine upright after the receiving hand releases it.
    for name, y in (("GuideFront", -0.0088), ("GuideBack", -0.0008)):
        b.cube("/World/MagazineRack/"+name, (0, y, 0.275), (0.30, 0.0024, 0.06), "black", True)
    obj = cfg["objects"]["magazine"]
    b.rigid(obj["prim_path"], obj["initial_position"], obj["mass"])
    magazine(b, obj["prim_path"])

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
