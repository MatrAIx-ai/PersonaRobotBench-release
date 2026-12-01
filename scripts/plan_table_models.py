"""Write ``config/visual_models.json`` for tasks whose furniture is a plain box table.

A group qualifies when it is built on a ``Top`` slab and ``Leg*`` boxes with no rigid body or
joint under it. Those parts' bounding box is the table itself, so a model scaled onto that box
puts its tabletop on the collider's top; anything else in the group (a backsplash, an appliance)
is left as it is. The library model with the least per-axis distortion
is chosen, and a group no model fits within the limit is left as it is.

  /home/robot/.venvs/amazon-litellm/bin/python -m scripts.plan_table_models [--write]
"""
import argparse
import json
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics

from scripts.task_context_rooms import ROOMS, derived_room

ROOT = Path(__file__).resolve().parents[1]
# Library tables: size (W, D, H) in metres as exported, and where each came from.
TABLES = {
    "wooden_table_02": (1.134, 0.706, 0.800),
    "painted_wooden_table": (2.406, 1.137, 0.959),
    "metal_office_desk": (2.000, 0.947, 0.788),
    "small_wooden_table_01": (0.916, 0.440, 0.533),
    "modern_coffee_table_01": (1.202, 0.600, 0.390),
    "side_table_01": (0.550, 0.450, 0.550),
    "woodentable_01": (1.800, 0.657, 0.549),
    "chinese_console_table": (1.720, 0.339, 0.661),
}
LIMIT = 1.5   # largest allowed ratio between the biggest and smallest axis scale


def table_groups(stage):
    """(path, size, has extras) for every static group built on a ``Top`` slab and ``Leg*`` boxes."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide"])
    for prim in stage.Traverse():
        names = [child.GetName() for child in prim.GetChildren() if child.GetName() != "VisualModel"]
        core = [n for n in names if n == "Top" or n.startswith("Leg")]
        if "Top" not in names or len(core) < 4:
            continue
        if any(p.HasAPI(UsdPhysics.RigidBodyAPI) or p.IsA(UsdPhysics.Joint) for p in Usd.PrimRange(prim)):
            continue
        solids = [prim.GetChild(n) for n in core if prim.GetChild(n).IsA(UsdGeom.Gprim)]
        if len(solids) < 4:
            continue
        box = cache.ComputeWorldBound(solids[0]).ComputeAlignedRange()
        for solid in solids[1:]:
            box.UnionWith(cache.ComputeWorldBound(solid).ComputeAlignedRange())
        yield str(prim.GetPath()), tuple(box.GetSize()), len(core) < len(names)


def choose(workshop, size):
    """(model, distortion, quarter turn) with the least stretch; style breaks near-ties."""
    best = None
    for model, source in TABLES.items():
        for turned in (False, True):
            fitted = (source[1], source[0], source[2]) if turned else source
            scale = [size[i] / fitted[i] for i in range(3)]
            distortion = max(scale) / min(scale)
            if distortion > LIMIT:
                continue
            # the steel desk belongs in a workshop, the wooden tables in a home
            rank = distortion + (0.0 if (model == "metal_office_desk") == workshop else 0.2)
            if best is None or rank < best[0]:
                best = (rank, model, distortion, turned)
    return best[1:] if best else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    planned = skipped = 0
    for row in json.loads((ROOT / "artifacts/audit/audit_realism.json").read_text()):
        package = (ROOT / row["scene"]).parents[1]
        name = package.name
        stage = Usd.Stage.Open(str(package / "scenes" / (name + ".usda")))
        plan_path = package / "config" / "visual_models.json"
        plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
        theme = (ROOMS.get(name) or derived_room(package))["theme"]
        workshop = "workshop" in theme or "lab" in theme
        for path, size, extras in table_groups(stage):
            if path in plan:
                continue
            pick = choose(workshop, size)
            if not pick:
                skipped += 1
                print(f"skip {name} {path} {[round(v, 2) for v in size]}: no model within {LIMIT}x")
                continue
            plan[path] = {"model": pick[0], "source": f"https://polyhaven.com/a/{pick[0]}", "license": "CC0"}
            if pick[2]:
                plan[path]["quarter_turn"] = True
            if extras:
                plan[path]["only"] = ["Top", "Leg"]
            planned += 1
            print(f"plan {name} {path} {[round(v, 2) for v in size]} -> {pick[0]} (distortion {pick[1]:.2f})")
        if args.write and plan:
            plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"{planned} tables planned, {skipped} skipped")


if __name__ == "__main__":
    main()
