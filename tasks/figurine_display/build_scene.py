"""Sideboard with a display shelf along its back, a lidded storage box and four figurines."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

TOP_Z = 0.85
SIDEBOARD = ((0.0, 0.025, 0.0), 1.10, 0.45)
BAND = (-0.40, 0.40, 0.10, 0.25)
RISER = 0.02
SHELF_Z = TOP_Z+RISER
SLOT_EDGES = (-0.20, 0.0, 0.20)
BOX_XY, BOX_OUT, WALL = (0.33, -0.06), (0.264, 0.184, 0.125), 0.012
FLOOR_Z = TOP_Z+WALL
RIM_Z = FLOOR_Z+BOX_OUT[2]
LID_PANEL = (0.274, 0.194, 0.012)

def scene(b):
    cfg = b.config
    b.table("/World/Sideboard", *SIDEBOARD, TOP_Z, "darkwood", "darkwood")
    body = "/World/SideboardBody"
    b.xform(body)
    b.cube(body+"/Front", (0.0, -0.19, 0.45), (1.10, 0.02, 0.70), "darkwood", True)
    b.cube(body+"/Back", (0.0, 0.24, 0.45), (1.06, 0.02, 0.70), "darkwood", True)
    for key, x in (("Left", -0.54), ("Right", 0.54)):
        b.cube(body+"/"+key, (x, 0.025, 0.45), (0.02, 0.41, 0.70), "darkwood", True)
    for key, x in (("DoorL", -0.2725), ("DoorR", 0.2725)):
        b.cube(body+"/"+key, (x, -0.2006, 0.45), (0.525, 0.0008, 0.62), "wood", False)
        b.cube(body+"/"+key+"Knob", (x*0.12, -0.2045, 0.66), (0.02, 0.007, 0.02), "silver", False)
    x0, x1, y0, y1 = BAND
    b.cube("/World/DisplayShelf/Riser", ((x0+x1)/2, (y0+y1)/2, TOP_Z+RISER/2), (x1-x0, y1-y0, RISER), "darkwood", True)
    b.cube("/World/DisplayShelf/Runner", ((x0+x1)/2, (y0+y1)/2, SHELF_Z+0.0003), (x1-x0, y1-y0, 0.0006), "red", False)
    for i, x in enumerate(SLOT_EDGES):
        b.cube(f"/World/DisplayShelf/Divider{i}", (x, (y0+y1)/2, SHELF_Z+0.0007), (0.004, y1-y0, 0.0006), "cream", False)
    b.xform("/World/StorageBox")
    b.box_open_top("/World/StorageBox/Box", (BOX_XY[0], BOX_XY[1], FLOOR_Z), BOX_OUT, WALL, "wood", True)
    lid = b.fixture_link("box_lid")
    path = str(lid.GetPath())
    w, d, t = LID_PANEL
    b.cube(path+"/Panel", (0, -d/2, t/2), (w, d, t), "wood", True)
    b.cube(path+"/Tab", (0, -d-0.010, t/2), (0.08, 0.02, t), "silver", True)
    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        shape = obj["shape"]
        if shape == "dragon":
            b.cone(q+"/Body", (0, 0, 0), 0.03, 0.09, "green", True)
            for key, x in (("WingL", -0.021), ("WingR", 0.021)):
                b.cube(q+"/"+key, (x, 0.004, 0.004), (0.018, 0.004, 0.022), "darkgreen", False)
            b.cube(q+"/Eyes", (0, -0.0075, 0.024), (0.012, 0.0008, 0.003), "yellow", False)
        elif shape == "knight":
            b.cube(q+"/Body", (0, 0, 0), (0.04, 0.04, 0.09), "grey", True)
            b.cube(q+"/Visor", (0, -0.0203, 0.03), (0.026, 0.0006, 0.006), "black", False)
            b.cube(q+"/Shield", (0, -0.0203, -0.012), (0.022, 0.0006, 0.03), "red", False)
        elif shape == "wizard":
            b.cylinder(q+"/Robe", (0, 0, 0), 0.025, 0.10, "purple", True)
            b.cylinder(q+"/HatBand", (0, 0, 0.034), 0.0252, 0.006, "blue", False)
            b.cube(q+"/Beard", (0, -0.0252, 0.012), (0.014, 0.0006, 0.022), "white", False)
        elif shape == "castle":
            b.cube(q+"/Keep", (0, 0, -0.005), (0.06, 0.05, 0.07), "cream", True)
            for i, (x, y) in enumerate(((-0.024, -0.019), (0.024, -0.019), (-0.024, 0.019), (0.024, 0.019))):
                b.cube(q+f"/Merlon{i}", (x, y, 0.035), (0.012, 0.012, 0.01), "cream", True)
            b.cube(q+"/Gate", (0, -0.0253, -0.025), (0.018, 0.0006, 0.03), "darkwood", False)
        else:
            raise ValueError("unknown figurine shape "+shape)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
