"""Audit visual-only home sets against initial and persona task geometry.

The thin wood floor is intentionally excluded: it is a visual finish over the
existing physics floor and carries no collision API. Every other backdrop mesh
must be clear of the existing task furniture, objects, and robot envelope.
"""
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TASKS = ("shared_desk", "glass_organization", "lift_table",
         "travel_packing", "coffee_station", "kitchen_organization",
         "shoe_storage", "laundry_organization", "dining_table",
         "bedside_table", "mug_handover", "living_room")
SKIP_ROOT = {"Looks", "Lights", "Cameras", "PhysicsScene", "Floor"}
SKIP_DECOR = {"OakFloor", "TexturedOakFloor"}
MARGIN = .001


def aabb(cache, prim):
    bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return tuple(map(float, bounds.GetMin())), tuple(map(float, bounds.GetMax()))


def overlaps(box_a, box_b):
    (a0, a1), (b0, b1) = box_a, box_b
    gaps = [min(a1[i], b1[i]) - max(a0[i], b0[i]) for i in range(3)]
    return min(gaps) > MARGIN and gaps[0] * gaps[1] * gaps[2] > 1e-6


checked = 0
for task in TASKS:
    for layout in ("initial", "A", "B"):
        overlay_path = HERE / f"{task}_home_{layout}.usda"
        overlay = Usd.Stage.Open(str(overlay_path))
        if overlay.GetCompositionErrors():
            raise RuntimeError((task, layout, overlay.GetCompositionErrors()))
        home = overlay.GetPrimAtPath("/World/HomeSet")
        if not home:
            raise RuntimeError((task, layout, "missing home set"))
        colliders = [str(prim.GetPath()) for prim in Usd.PrimRange(home)
                     if prim.HasAPI(UsdPhysics.CollisionAPI)]
        if colliders:
            raise RuntimeError((task, layout, "background has colliders", colliders))
        overlay_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        decor = [(prim.GetName(), aabb(overlay_cache, prim)) for prim in home.GetChildren()
                 if prim.IsA(UsdGeom.Gprim) and prim.GetName() not in SKIP_DECOR]
        scene = ROOT / "tasks" / task / "scenes" / (f"{task}_g1.usda" if layout == "initial"
                                          else f"goal_{layout}.usda")
        original = Usd.Stage.Open(str(scene))
        original_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                                           [UsdGeom.Tokens.default_])
        subjects = [prim for prim in original.GetPrimAtPath("/World").GetChildren()
                    if prim.GetName() not in SKIP_ROOT]
        hits = [(name, prim.GetName()) for name, box in decor for prim in subjects
                if overlaps(box, aabb(original_cache, prim))]
        if hits:
            raise RuntimeError((task, layout, "background overlaps", hits))
        checked += 1
        print("CLEAR", task, layout, "decor_meshes", len(decor), flush=True)
print("PASS", checked, "layouts; no backdrop colliders or geometric intersections")
