"""Validate visual home overlays without starting Isaac Sim or changing scenes.

The checks compare each composed home view with its own initial/persona source.
Clearance is a conservative per-geometry world-AABB check, not a physics rollout.
Floor finishes and floor support contacts are deliberately outside that check.
Run with ``bash scripts/usd_python.sh home_backgrounds/validate_backgrounds.py``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from scripts.task_registry import ALL_TASKS, resolve_task
from home_backgrounds.source_shells import SOURCE_ROOM_WALLS
from home_backgrounds.task_scope import BACKGROUND_EXCLUSIONS, BACKGROUND_TASKS

BACKGROUND_ROOTS = ("/World/HomeSet", "/World/HomeLooks")
CAMERA_PATH = "/World/Cameras/Overview"
FLOOR_FINISH_NAMES = {"OakFloor", "TexturedOakFloor", "ConcreteFloor"}
# These historical overlays explicitly hide the old flat visual walls. Their
# collision geometry remains unchanged, while the room shell/trim replaces the
# wall's appearance. This exception never applies to furniture or new rooms.
LEGACY_REPLACED_WALLS = {
    "plant_placement": "/World/Window/Wall",
    "speaker_facing": "/World/Shelf/Wall",
    "plant_arrangement": "/World/Window/Wall",
    "bathroom_counter": "/World/Vanity/Wall",
    "mail_sorting": "/World/ConsoleTable/Wall",
    "bottle_storage": "/World/Sideboard/Wall",
    "entryway_tidy": "/World/ConsoleTable/Wall",
    "dish_putaway": "/World/Counter/Wall",
    "cleaning_supplies": "/World/Counter/Wall",
}
EPSILON = 0.001


@lru_cache(maxsize=None)
def sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path: str | Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def plain(value):
    """Stable USD value representation suitable for exact source comparisons."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Sdf.AssetPath):
        return {"asset": value.path, "resolved": value.resolvedPath}
    if isinstance(value, Sdf.Path):
        return str(value)
    try:
        return [plain(item) for item in value]
    except TypeError:
        return str(value)


def attr_values(attr):
    return {"default": plain(attr.Get()),
            "samples": [[time, plain(attr.Get(time))] for time in attr.GetTimeSamples()]}


def physics_signature(stage):
    result = {}
    for prim in stage.TraverseAll():
        apis = sorted(api for api in prim.GetAppliedSchemas()
                      if "physics" in api.lower() or "physx" in api.lower())
        attrs = {attr.GetName(): attr_values(attr) for attr in prim.GetAttributes()
                 if attr.GetName().lower().startswith(("physics:", "physx"))}
        rels = {rel.GetName(): plain(rel.GetTargets()) for rel in prim.GetRelationships()
                if rel.GetName().lower().startswith(("physics:", "physx"))}
        if apis or attrs or rels or "physics" in prim.GetTypeName().lower():
            result[str(prim.GetPath())] = {
                "type": prim.GetTypeName(), "active": prim.IsActive(),
                "schemas": apis, "attributes": attrs, "relationships": rels,
            }
    return result


def different_keys(left, right):
    return [key for key in sorted(set(left) | set(right)) if left.get(key) != right.get(key)]


def transform_differences(source, home):
    source_cache = UsdGeom.XformCache()
    home_cache = UsdGeom.XformCache()
    changed, count = [], 0
    for prim in source.TraverseAll():
        path = str(prim.GetPath())
        if path.startswith(("/World/Cameras", "/World/Lights")):
            continue  # Viewpoint and lighting are appearance-only overrides.
        if not prim.IsA(UsdGeom.Xformable):
            continue
        count += 1
        composed = home.GetPrimAtPath(prim.GetPath())
        if not composed or prim.IsActive() != composed.IsActive():
            changed.append({"prim": path, "reason": "missing or changed active state"})
            continue
        source_ops = {a.GetName(): attr_values(a) for a in prim.GetAttributes()
                      if a.GetName().startswith("xformOp")}
        home_ops = {a.GetName(): attr_values(a) for a in composed.GetAttributes()
                    if a.GetName().startswith("xformOp")}
        world_equal = Gf.IsClose(source_cache.GetLocalToWorldTransform(prim),
                                home_cache.GetLocalToWorldTransform(composed), 1e-10)
        if source_ops != home_ops or not world_equal:
            changed.append({"prim": path, "reason": "source local/world transform changed"})
    return count, changed


def room_signature(stage):
    """Ignore camera/source differences when comparing room content across personas."""
    result = {}
    for prim in stage.TraverseAll():
        path = str(prim.GetPath())
        if not path.startswith(BACKGROUND_ROOTS):
            continue
        result[path] = {
            "type": prim.GetTypeName(), "active": prim.IsActive(),
            "attributes": {a.GetName(): attr_values(a) for a in prim.GetAttributes()},
            "relationships": {r.GetName(): plain(r.GetTargets()) for r in prim.GetRelationships()},
        }
    return result


def asset_problems(stage):
    missing = []
    assets = set()
    runtime_modules = set()
    for prim in stage.TraverseAll():
        for attr in prim.GetAttributes():
            if attr.GetTypeName() not in (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray):
                continue
            value = attr.Get()
            values = [value] if isinstance(value, Sdf.AssetPath) else list(value or [])
            for asset in values:
                if not asset.path:
                    continue
                assets.add(asset.resolvedPath or asset.path)
                # The vendored G1 references Isaac Sim's installed material module;
                # plain OpenUSD does not load the renderer's MDL search path.
                if asset.path == "OmniPBR.mdl" and attr.GetName() == "info:mdl:sourceAsset":
                    runtime_modules.add(asset.path)
                    continue
                if not asset.resolvedPath or not Path(asset.resolvedPath).is_file():
                    missing.append({"attribute": str(attr.GetPath()), "asset": asset.path})
    for layer in stage.GetUsedLayers():
        if not layer.anonymous and (not layer.realPath or not Path(layer.realPath).is_file()):
            missing.append({"layer": layer.identifier})
    return len(assets), missing, sorted(runtime_modules)


def world_bounds(stage):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                             [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                              UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide],
                             useExtentsHint=False, ignoreVisibility=True)
    items = []
    for prim in stage.TraverseAll():
        # Rect/sphere lights also inherit Boundable but are not scene geometry.
        if not prim.IsActive() or not prim.IsA(UsdGeom.Gprim):
            continue
        visible = UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
        collision = (prim.HasAPI(UsdPhysics.CollisionAPI) and
                     UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False)
        if not visible and not collision:
            continue
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if bounds.IsEmpty():
            continue
        lo, hi = tuple(bounds.GetMin()), tuple(bounds.GetMax())
        if not all(math.isfinite(v) for v in lo + hi):
            continue
        items.append({"prim": str(prim.GetPath()), "min": lo, "max": hi,
                      "visible": visible, "collision": collision})
    return items


def source_floor(item):
    """Only a floor-shaped primitive with a floor/ground name is floor support."""
    name = item["prim"].split("/")[-1].lower()
    extent = [b - a for a, b in zip(item["min"], item["max"])]
    return (("floor" in name or "ground" in name) and extent[0] > 1 and extent[1] > 1
            and extent[2] < .25 and item["max"][2] < .05)


def background_floor_finish(item):
    return (item["prim"].split("/")[-1] in FLOOR_FINISH_NAMES
            and item["max"][2] <= .012 and item["min"][2] >= -.012)


def intersection(a, b):
    """Report genuine AABB penetration, including crossing a zero-thickness wall.

    We test individual render/collision geometry, never an enclosing Xform's box:
    a U-shaped wall group must not fill its doorway for this check.
    """
    penetration = []
    separation = []
    for i in range(3):
        low, high = max(a["min"][i], b["min"][i]), min(a["max"][i], b["max"][i])
        separation.append(max(0., low - high))
        # Planes have no volume but may still cut through a task object.
        if a["max"][i] - a["min"][i] <= 1e-8:
            penetration.append(min(a["min"][i] - b["min"][i], b["max"][i] - a["min"][i]))
        elif b["max"][i] - b["min"][i] <= 1e-8:
            penetration.append(min(b["min"][i] - a["min"][i], a["max"][i] - b["min"][i]))
        else:
            penetration.append(high - low)
    return min(penetration) > EPSILON, penetration, math.sqrt(sum(v * v for v in separation))


def clearance(stage, folder):
    items = world_bounds(stage)
    background = [item for item in items if item["prim"].startswith("/World/HomeSet/")]
    replaced_walls = [item["prim"] for item in items
                      if item["prim"] == LEGACY_REPLACED_WALLS.get(folder) and not item["visible"]]
    task = [item for item in items if not item["prim"].startswith(BACKGROUND_ROOTS)
            and not source_floor(item) and item["prim"] not in replaced_walls]
    excluded_floors = [item["prim"] for item in background if background_floor_finish(item)]
    background = [item for item in background if item["prim"] not in excluded_floors]
    overlaps = []
    min_gap = None
    nearest_pair = None
    for room_item in background:
        for task_item in task:
            hit, depths, gap = intersection(room_item, task_item)
            if hit:
                overlaps.append({"background_prim": room_item["prim"],
                                 "task_prim": task_item["prim"],
                                 "penetration_m": [round(value, 6) for value in depths],
                                 "background_bounds": [room_item["min"], room_item["max"]],
                                 "task_bounds": [task_item["min"], task_item["max"]]})
            if min_gap is None or gap < min_gap:
                min_gap = gap
                nearest_pair = [room_item["prim"], task_item["prim"]]
    return {"background_geometry_count": len(background), "task_geometry_count": len(task),
            "tested_pairs": len(background) * len(task), "excluded_floor_finishes": excluded_floors,
            "excluded_legacy_replaced_wall_visual_overlays": replaced_walls,
            "minimum_aabb_gap_m": min_gap, "nearest_pair": nearest_pair,
            "intersections": overlaps}, items


def camera_report(stage, items, folder=None):
    schema = UsdGeom.Camera(stage.GetPrimAtPath(CAMERA_PATH))
    if not schema:
        return {"valid": False, "reason": "Overview camera is absent"}
    camera = schema.GetCamera()
    frustum = camera.frustum
    eye = frustum.GetPosition()
    near, far = camera.clippingRange.min, camera.clippingRange.max
    values = list(eye) + [camera.focalLength, camera.horizontalAperture,
                          camera.verticalAperture, near, far]
    valid = (all(math.isfinite(value) for value in values) and camera.focalLength > 0
             and camera.horizontalAperture > 0 and camera.verticalAperture > 0
             and 0 < near < far)
    matrix = frustum.ComputeViewMatrix() * frustum.ComputeProjectionMatrix()
    room_walls = set(SOURCE_ROOM_WALLS.get(folder, ()))
    outside, clipped, camera_intersections = [], [], []
    for item in items:
        if item["prim"].startswith("/World/HomeSet/"):
            if all(item["min"][i] + EPSILON < eye[i] < item["max"][i] - EPSILON for i in range(3)):
                camera_intersections.append(item["prim"])
            continue
        if (not item["visible"] or source_floor(item)
                or item["prim"] in room_walls
                or item["prim"].startswith(("/World/Background", "/World/Lights"))):
            continue
        lo, hi = item["min"], item["max"]
        bounds = Gf.BBox3d(Gf.Range3d(Gf.Vec3d(*lo), Gf.Vec3d(*hi)))
        if not frustum.Intersects(bounds):
            outside.append(item["prim"])
            continue
        points = [Gf.Vec4d(x, y, z, 1) * matrix
                  for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        if any(p[3] <= 0 or abs(p[0] / p[3]) > 1.01 or abs(p[1] / p[3]) > 1.01 for p in points):
            clipped.append(item["prim"])
    return {"valid": valid, "position": list(eye), "focal_length_mm": camera.focalLength,
            "aperture_mm": [camera.horizontalAperture, camera.verticalAperture],
            "clipping_range_m": [near, far], "geometry_outside_frame": outside,
            "geometry_potentially_clipped": clipped, "camera_inside_background_geometry": camera_intersections}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="*", help="Public numbers, aliases, or package folders")
    parser.add_argument("--existing", action="store_true", help="Audit only home stages already present")
    parser.add_argument("--output", type=Path, default=ROOT / "validation/home_backgrounds_report.json")
    args = parser.parse_args()
    folders = {folder for _, _, folder in BACKGROUND_TASKS}
    registered_folders = {folder for _, _, folder in ALL_TASKS}
    try:
        selected = ({value if value in registered_folders else resolve_task(value) for value in args.tasks}
                    if args.tasks else folders)
    except KeyError as error:
        parser.error("Unknown task: " + str(error.args[0]))
    if selected - folders:
        parser.error("Outside shared background scope: " + "; ".join(
            folder + ": " + BACKGROUND_EXCLUSIONS.get(folder, "not included")
            for folder in sorted(selected - folders)))
    if args.existing:
        selected = {folder for folder in selected if (HERE / f"{folder}_home_initial.usda").exists()}
    checks, tasks = [], []

    def check(name, passed, **details):
        checks.append({"check": name, "passed": bool(passed), **details})

    for number, alias, folder in BACKGROUND_TASKS:
        if folder not in selected:
            continue
        personas = json.loads((ROOT / "tasks" / folder / "config/personas.json").read_text())
        layouts = ["initial", *personas]
        record = {"task_number": number, "folder": folder, "expected_layouts": layouts, "layouts": {}}
        baseline_room = None
        for layout in layouts:
            path = HERE / f"{folder}_home_{layout}.usda"
            source = ROOT / "tasks" / folder / "scenes" / (f"{folder}_g1.usda" if layout == "initial" else f"goal_{layout}.usda")
            prefix = f"{number}/{folder}/{layout}"
            check(prefix + "/coverage", path.is_file() and source.is_file(),
                  home=relative(path), source=relative(source))
            if not path.is_file() or not source.is_file():
                continue
            try:
                original = Usd.Stage.Open(str(source))
                stage = Usd.Stage.Open(str(path))
                if not original or not stage:
                    raise RuntimeError("USD stage failed to open")
                errors = [str(error) for error in stage.GetCompositionErrors()]
                check(prefix + "/composition", not errors, errors=errors)
                used_layers = {relative(layer.realPath): sha256(layer.realPath)
                               for layer in stage.GetUsedLayers() if not layer.anonymous and layer.realPath}
                check(prefix + "/source_composed", relative(source) in used_layers)
                assets, missing, runtime_modules = asset_problems(stage)
                check(prefix + "/assets_resolve", not missing, checked_assets=assets, missing=missing,
                      renderer_provided_mdl_modules=runtime_modules)
                signature = room_signature(stage)
                check(prefix + "/room_present", bool(signature))
                if baseline_room is None:
                    baseline_room = signature
                changes = different_keys(baseline_room, signature)
                check(prefix + "/same_room_for_personas", not changes, changed_prims=changes)
                differences = different_keys(physics_signature(original), physics_signature(stage))
                check(prefix + "/physics_preserved", not differences, changed_prims=differences)
                count, changes = transform_differences(original, stage)
                check(prefix + "/transforms_preserved", not changes, checked_prims=count, changes=changes)
                spatial, items = clearance(stage, folder)
                gap = spatial["minimum_aabb_gap_m"]
                check(prefix + "/room_task_clearance",
                      not spatial["intersections"] and gap is not None and gap > EPSILON,
                      intersection_count=len(spatial["intersections"]),
                      minimum_gap_m=gap, required_gap_m=EPSILON)
                camera = camera_report(stage, items, folder)
                check(prefix + "/camera_valid", camera["valid"])
                check(prefix + "/camera_clear", not camera.get("camera_inside_background_geometry"))
                check(prefix + "/task_in_camera", not camera.get("geometry_outside_frame"),
                      outside=camera.get("geometry_outside_frame", []))
                record["layouts"][layout] = {"scene": relative(path), "source": relative(source),
                                              "source_sha256": sha256(str(source)),
                                              "used_layer_sha256": used_layers,
                                              "clearance": spatial, "camera": camera}
            except Exception as error:
                check(prefix + "/exception", False, error=f"{type(error).__name__}: {error}")
        tasks.append(record)
        print(f"Checked {number}: {folder} ({len(record['layouts'])}/{len(layouts)} layouts)", flush=True)
    passed = sum(item["passed"] for item in checks)
    report = {"schema_version": 1, "generated_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Static visual background composition; no simulated policy or physics rollout",
              "background_exclusions": BACKGROUND_EXCLUSIONS,
              "clearance_method": "Per-Gprim world AABBs for visible geometry and active colliders; require more than 1 mm separation. Penetrations beyond 1 mm are detailed, including planar walls. Floor finish geometry within 12 mm of z=0, task floor support, and specifically declared hidden wall replacements in nine historical rooms are excluded. Light emitters are not geometry. AABB intersection may conservatively overestimate curved/rotated geometry; individual intersections require review.",
              "camera_method": "Overview frustum vs individual visible task geometry. Partially clipped AABBs are reported for visual review; entirely excluded geometry fails. Original background walls/floor are not task frame targets.",
              "summary": {"registered_tasks": len(ALL_TASKS), "background_scope_tasks": len(BACKGROUND_TASKS),
                          "selected_tasks": len(selected),
                          "layouts_checked": sum(len(task["layouts"]) for task in tasks),
                          "checks_passed": passed, "checks_failed": len(checks) - passed},
              "checks": checks, "tasks": tasks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"]), flush=True)
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
