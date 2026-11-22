"""Measure authored USD backgrounds and lift geometry without running physics.

Run from the repository root with:
    bash scripts/usd_python.sh scripts/validate_industrial_worksites.py

This checks the actual composed initial/A/B scene geometry, not robot execution
or physical settling. Runtime reports are a separate source of evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics


ROOT = Path(__file__).resolve().parent.parent
FOLDERS = ("marking_tool_preparation", "hardhat_selection", "auxiliary_table", "wrench_orientation")
LAYOUTS = ("initial", "A", "B")


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def background_snapshot(stage):
    """Compare geometry, transforms, material bindings and worker metadata."""
    return {
        str(prim.GetPath()): {
            "type": prim.GetTypeName(),
            "attributes": {attr.GetName(): str(attr.Get()) for attr in prim.GetAttributes()},
            "relationships": {rel.GetName(): [str(path) for path in rel.GetTargets()]
                              for rel in prim.GetRelationships()},
            "custom_data": str(prim.GetCustomData()),
        }
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Background"))
    }


def bounds(cache, stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise AssertionError("Missing measured prim: " + path)
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return [[float(value) for value in box.GetMin()], [float(value) for value in box.GetMax()]]


def rigid_owner(prim):
    while prim:
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return str(prim.GetPath())
        prim = prim.GetParent()
    return None


def validate():
    checks, sources, scenes, snapshots = {}, {}, {}, {}
    report = {
        "scope": "static_composed_USD_geometry_only",
        "limitations": "No simulator stepping, contact measurement, robot execution, or dynamic stability evidence.",
        "units": "metres; world-space aligned bounds at default time",
        "checks": checks,
        "sources_sha256": sources,
        "backgrounds": {},
        "auxiliary_table_layouts": {},
        "marking_tool_frame_intersections": {},
        "electrical_service_surfaces": {},
    }

    def check(name, passed):
        checks[name] = bool(passed)

    for folder in FOLDERS:
        scenes[folder], snapshots[folder] = {}, {}
        for layout in LAYOUTS:
            name = folder + "_g1.usda" if layout == "initial" else "goal_" + layout + ".usda"
            path = ROOT / "tasks" / folder / "scenes" / name
            stage = Usd.Stage.Open(str(path))
            check(folder + "/" + layout + "/composes", stage is not None and not stage.GetCompositionErrors())
            scenes[folder][layout] = stage
            snapshots[folder][layout] = background_snapshot(stage)
            check(folder + "/" + layout + "/background_static",
                  not any(prim.HasAPI(UsdPhysics.RigidBodyAPI)
                          for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Background"))))
            for layer in stage.GetUsedLayers():
                if not layer.realPath:
                    continue
                layer_path = Path(layer.realPath)
                if layer_path.parent == ROOT / "tasks" / folder / "scenes":
                    sources[str(layer_path.relative_to(ROOT))] = digest_file(layer_path)
        check(folder + "/background_identical_across_layouts",
              all(snapshots[folder][layout] == snapshots[folder]["initial"] for layout in LAYOUTS))
        report["backgrounds"][folder] = {
            "prim_count": len(snapshots[folder]["initial"]),
            "layout_sha256": {
                layout: hashlib.sha256(json.dumps(snapshots[folder][layout], sort_keys=True).encode()).hexdigest()
                for layout in LAYOUTS
            },
        }
    for first, second in (("marking_tool_preparation", "auxiliary_table"),
                          ("hardhat_selection", "wrench_orientation")):
        check(first + "/shares_background_with/" + second,
              snapshots[first]["initial"] == snapshots[second]["initial"])

    for layout, stage in scenes["auxiliary_table"].items():
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        link = "/World/Fixtures/Height/HeightLink"
        wood = bounds(cache, stage, "/World/Objects/WoodBlock")
        top = bounds(cache, stage, link + "/Part0")
        shaft = bounds(cache, stage, link + "/Part1")
        guide = bounds(cache, stage, "/World/Furniture/GuideLeft")
        gap = wood[0][2] - top[1][2]
        check("auxiliary_table/" + layout + "/wood_on_physical_slab", abs(gap) < 1e-6)
        check("auxiliary_table/" + layout + "/wood_footprint_supported",
              all(wood[0][axis] >= top[0][axis] and wood[1][axis] <= top[1][axis] for axis in (0, 1)))
        engagement = min(guide[1][2], shaft[1][2]) - max(guide[0][2], shaft[0][2])
        check("auxiliary_table/" + layout + "/central_shaft_engaged", engagement >= .04)
        guide_clearances = []
        for side, axis, direction in (("Left", 0, -1), ("Right", 0, 1), ("Front", 1, -1), ("Back", 1, 1)):
            shell = bounds(cache, stage, "/World/Furniture/Guide" + side)
            clearance = shaft[0][axis] - shell[1][axis] if direction < 0 else shell[0][axis] - shaft[1][axis]
            guide_clearances.append(clearance)
        check("auxiliary_table/" + layout + "/central_shaft_clears_guide_walls", min(guide_clearances) >= .009)
        crossbar_clearances, side_engagements = [], []
        for i in range(2):
            sleeve_path = "/World/Furniture/LiftDetails/TelescopicSleeve" + str(i)
            sleeve = bounds(cache, stage, sleeve_path)
            support = bounds(cache, stage, link + "/UpperSupport" + str(i))
            post = bounds(cache, stage, link + "/TelescopicPost" + str(i))
            crossbar_clearances.append(support[0][2] - sleeve[1][2])
            side_engagements.append(min(sleeve[1][2], post[1][2]) - max(sleeve[0][2], post[0][2]))
            check("auxiliary_table/" + layout + f"/sleeve_{i}_static", rigid_owner(stage.GetPrimAtPath(sleeve_path)) is None)
        check("auxiliary_table/" + layout + "/crossbars_clear_stationary_sleeves", min(crossbar_clearances) >= .002)
        check("auxiliary_table/" + layout + "/side_posts_engaged", min(side_engagements) >= .04)
        moving_parts = ("ViceFixedJaw", "ViceWoodJaw", "ViceScrew", "ViceHandle",
                        "HardwoodApron0", "HardwoodApron1", "UpperSupport0", "UpperSupport1",
                        "TelescopicPost0", "TelescopicPost1")
        check("auxiliary_table/" + layout + "/bench_details_follow_lift",
              all(rigid_owner(stage.GetPrimAtPath(link + "/" + name)) == link for name in moving_parts))
        report["auxiliary_table_layouts"][layout] = {
            "slab_bounds_m": top,
            "wood_bounds_m": wood,
            "wood_support_gap_m": gap,
            "central_shaft_engagement_m": engagement,
            "central_shaft_wall_clearances_m": guide_clearances,
            "crossbar_sleeve_clearances_m": crossbar_clearances,
            "side_post_engagements_m": side_engagements,
        }

    for layout, stage in scenes["marking_tool_preparation"].items():
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        frame = [(str(prim.GetPath()), bounds(cache, stage, str(prim.GetPath())))
                 for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Furniture/Workbench"))
                 if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.GetName() != "Top"]
        intersections = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Objects")):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            shape = bounds(cache, stage, str(prim.GetPath()))
            for name, other in frame:
                overlap = [min(shape[1][axis], other[1][axis]) - max(shape[0][axis], other[0][axis]) for axis in range(3)]
                if min(overlap) > 1e-6:
                    intersections.append({"object": str(prim.GetPath()), "frame": name, "overlap_m": overlap})
        report["marking_tool_frame_intersections"][layout] = intersections
        check("marking_tool_preparation/" + layout + "/objects_clear_bench_frame", not intersections)

    for folder in ("hardhat_selection", "wrench_orientation"):
        config = json.loads((ROOT / "tasks" / folder / "config/task.json").read_text())
        expected_z = next(item["surface"] for item in config["furniture"] if item.get("name") == "Workbench")
        report["electrical_service_surfaces"][folder] = {}
        for layout, stage in scenes[folder].items():
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
            top_path = "/World/Furniture/Workbench/Top"
            top = bounds(cache, stage, top_path)
            check(folder + "/" + layout + "/service_surface_retains_physical_height",
                  abs(top[1][2] - expected_z) < 1e-6 and stage.GetPrimAtPath(top_path).HasAPI(UsdPhysics.CollisionAPI))
            check(folder + "/" + layout + "/no_coincident_mat_overlay",
                  not stage.GetPrimAtPath("/World/Furniture/Workbench/Mat"))
            report["electrical_service_surfaces"][folder][layout] = {"physical_top_z_m": top[1][2]}

    for name in ("scripts/industrial_worksite_scene.py", "tasks/auxiliary_table/config/task.json"):
        sources[name] = digest_file(ROOT / name)
    report["passed"] = sum(checks.values())
    report["failed"] = [name for name, passed in checks.items() if not passed]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "validation/industrial_worksite_geometry_report.json")
    args = parser.parse_args()
    report = validate()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Static industrial USD geometry: {report['passed']} passed, {len(report['failed'])} failed")
    print(args.report)
    if report["failed"]:
        raise SystemExit("Failed checks: " + ", ".join(report["failed"]))


if __name__ == "__main__":
    main()
