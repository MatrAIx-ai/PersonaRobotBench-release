"""Kitchen counter with a lidded lunch box, a pantry basket and five lunch items."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_scene import Builder

HERE = Path(__file__).resolve().parent
builder = Builder(HERE)

def scene(b):
    cfg = b.config
    furniture = cfg["furniture"]
    wall, floor = furniture["wall_thickness"], furniture["floor_thickness"]

    def container(path, spec):
        (x, y), size, z = spec["center_xy"], spec["size"], spec["floor_top_z"]
        b.box_open_top(path, (x, y, z), size, wall, spec["color"], True, bottom=False)
        b.cube(path+"/Bottom", (x, y, z - floor/2), (size[0], size[1], floor), spec["color"], True)
    counter = furniture["counter"]
    (cx, cy), (cw, cd), top, thick = counter["center_xy"], counter["size_xy"], counter["top_z"], counter["thickness"]
    b.xform("/World/Counter", (cx, cy, 0))
    b.cube("/World/Counter/Top", (0, 0, top - thick/2), (cw, cd, thick), "white", True)
    for i, (x, y) in enumerate(((-cw/2 + .07, -cd/2 + .07), (cw/2 - .07, -cd/2 + .07),
                                (-cw/2 + .07, cd/2 - .07), (cw/2 - .07, cd/2 - .07))):
        b.cube(f"/World/Counter/Leg{i}", (x, y, (top - thick)/2), (.055, .055, top - thick), "metal", True)
    b.cube("/World/Counter/Front", (0, -cd/2 + 0.01, (top - thick)/2), (cw, 0.02, top - thick), "white", True)
    b.cube("/World/Counter/Wall", (0, cd/2 + 0.08, 1.2), (2.6, 0.06, 2.4), "cream", True)

    b.xform("/World/LunchBox")
    container("/World/LunchBox/Box", furniture["lunch_box"])
    lid_cfg = furniture["lunchbox_lid"]
    lid = b.fixture_link("lunchbox_lid")
    path = str(lid.GetPath())
    (ow, od), thick = lid_cfg["outer_xy"], lid_cfg["thickness"]
    b.cube(path+"/Panel", (0, -od/2, thick/2), (ow, od, thick), lid_cfg["color"], True)
    lw, ld, lt = lid_cfg["latch"]
    b.cube(path+"/Clasp", (0, -od - ld/2, lt/2), (lw, ld, lt), lid_cfg["latch_color"], True)

    b.xform("/World/PantryBasket")
    container("/World/PantryBasket/Box", furniture["pantry_basket"])

    for name, obj in cfg["objects"].items():
        q = obj["prim_path"]
        b.rigid(q, obj["initial_position"], obj["mass"])
        shape = obj["shape"]
        if shape == "apple":
            b.sphere(q+"/Body", (0, 0, 0), (0.07, 0.07, 0.07), "red", True)
            b.cylinder(q+"/Base", (0, 0, -0.033), 0.012, 0.004, "red", True)
        elif shape == "bar":
            b.cube(q+"/Wrapper", (0, 0, 0), (0.10, 0.035, 0.02), "brown", True)
            b.cube(q+"/Label", (0, 0, 0.0098), (0.05, 0.025, 0.0004), "yellow", False)
        elif shape == "sandwich":
            for part, z, side, h, color in (("BreadBottom", -0.0115, 0.11, 0.012, "cream"),
                                            ("Cheese", -0.0035, 0.106, 0.004, "yellow"),
                                            ("Ham", 0.002, 0.104, 0.007, "pink"),
                                            ("BreadTop", 0.0115, 0.11, 0.012, "cream")):
                b.cube(q+"/"+part, (0, 0, z), (side, side, h), color, True)
        elif shape == "wrap":
            b.cylinder(q+"/Tortilla", (0, 0, 0), 0.03, 0.144, "cream", True, axis="X")
            for i, x in enumerate((-0.0735, 0.0735)):
                b.cylinder(q+f"/Filling{i}", (x, 0, 0), 0.026, 0.003, "green", True, axis="X")
            b.cube(q+"/Sole", (0, 0, -0.028), (0.12, 0.016, 0.004), "cream", True)
        elif shape == "yogurt_cup":
            b.cylinder(q+"/Cup", (0, 0, -0.001), 0.035, 0.068, "pink", True)
            b.cylinder(q+"/Foil", (0, 0, 0.034), 0.035, 0.002, "silver", True)
        else:
            raise ValueError(f"{name}: unknown shape {shape!r}")

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build(scene)
