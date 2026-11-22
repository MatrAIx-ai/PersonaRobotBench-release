#!/usr/bin/env python3
"""Check the cafe head camera's geometric framing without launching Isaac.

Example, from the repository root:
    bash scripts/usd_python.sh scene_sets/cafe/validation/check_camera_framing.py \
        --runtime-report outputs/cafe_validation/policy_interface.json

Uses the camera-local transform recorded at episode reset and the authored G1
anchor frame. Bounds are projected for the initial layout and both native
persona reference layouts. This does not test occlusion, image quality, or
camera motion caused by a policy after reset.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))


def source_name(path):
    path = path.resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def validate(config_path, runtime_path, margin):
    from pxr import Gf, Usd, UsdGeom
    from scene_sets.runtime import NativeStation
    from scripts.run_scene_set import place_robot

    config = json.loads(config_path.read_text())
    runtime = json.loads(runtime_path.read_text())
    if runtime.get("scene_set") != config["id"] or not runtime.get("completed"):
        raise ValueError("Supply a completed runtime report for this scene set")
    lens = config["head_camera"]
    focal, horizontal, vertical = (float(lens[key]) for key in
                                  ("focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm"))
    if not all(math.isfinite(v) and v > 0 for v in (focal, horizontal, vertical)):
        raise ValueError("Camera focal length and apertures must be finite and positive")
    width, height = lens["resolution_px"]
    if (type(width) is not int or type(height) is not int or min(width, height) < 1
            or not math.isclose(width / height, horizontal / vertical, abs_tol=1e-8)):
        raise ValueError("Sensor aspect ratio must match the camera apertures")
    episodes = {episode["station"]: episode for episode in runtime["episodes"]}
    scene_path = ROOT / config["scene"]
    stage = Usd.Stage.Open(str(scene_path))
    if not stage or stage.GetCompositionErrors():
        raise ValueError("The composed cafe stage must load without composition errors")
    stage.SetEditTarget(stage.GetSessionLayer())
    sources = {config_path.resolve(), runtime_path.resolve(), scene_path.resolve(), Path(__file__).resolve(),
               ROOT / "scene_sets/runtime.py", ROOT / "scene_sets/transforms.py", ROOT / "scripts/run_scene_set.py",
               ROOT / "scripts/persona_task_logic.py", ROOT / "scripts/task_kit.py"}
    checks, summaries = [], []
    for station in config["stations"]:
        episode = episodes.get(station["id"])
        if episode is None or episode["task_id"] != station["task_id"]:
            raise ValueError("Missing matching runtime episode for station " + station["id"])
        head = episode["head_camera"]
        recorded_lens = head.get("intrinsics")
        if recorded_lens is not None and any(recorded_lens[key] != lens[key] for key in
                                           ("focal_length_mm", "horizontal_aperture_mm",
                                            "vertical_aperture_mm", "resolution_px")):
            raise ValueError("Runtime and configured intrinsics differ for station " + station["id"])
        native = NativeStation(station)
        task_root = ROOT / "tasks" / station["folder"]
        sources.add(task_root / "task_logic.py")
        sources.update((task_root / "config").glob("*.json"))
        sources.add(ROOT / station["source_scene"])
        place_robot(stage, native, config["robot_prim"])
        cache = UsdGeom.XformCache()
        anchor = stage.GetPrimAtPath(head["anchor_prim"])
        if not anchor or not head["anchor_prim"].startswith(config["robot_prim"] + "/"):
            raise ValueError("Head camera anchor must be on the shared robot")
        rows = head["local_transform_row_major"]
        if (len(rows) != 4 or any(len(row) != 4 for row in rows)
                or not all(math.isfinite(v) for row in rows for v in row)):
            raise ValueError("Camera-local transform must be a finite 4 x 4 matrix")
        camera_world = Gf.Matrix4d(*sum(rows, [])) * cache.GetLocalToWorldTransform(anchor)
        world_to_camera = camera_world.GetInverse()
        bounds_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                                       [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        corners = {}
        for name, obj in native.config["objects"].items():
            if not obj["movable"]:
                continue
            prim = stage.GetPrimAtPath(native.object_prim_path(name))
            bounds = bounds_cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if bounds.IsEmpty():
                raise ValueError("No authored render bounds for " + str(prim.GetPath()))
            object_inverse = cache.GetLocalToWorldTransform(prim).GetInverse()
            corners[name] = [object_inverse.Transform(Gf.Vec3d(*xyz))
                             for xyz in itertools.product(*zip(bounds.GetMin(), bounds.GetMax()))]
        layouts = [("initial", native.logic.initial_state()),
                   ("persona_A", native.logic.reference_state("A")),
                   ("persona_B", native.logic.reference_state("B"))]
        station_checks = []
        for layout, state in layouts:
            world_state = native.frame.to_world_state(state)
            for name, local_corners in corners.items():
                pose = world_state[name]
                q = pose["orientation_wxyz"]
                object_world = Gf.Matrix4d(Gf.Rotation(Gf.Quatd(q[0], Gf.Vec3d(*q[1:]))),
                                          Gf.Vec3d(*pose["position"]))
                points = [world_to_camera.Transform(object_world.Transform(p)) for p in local_corners]
                depth = [-p[2] for p in points]
                if min(depth) <= 0:
                    raise ValueError(f"Object is behind the head camera: {station['id']}/{layout}/{name}")
                xs = [p[0] / -p[2] * focal / (horizontal / 2) for p in points]
                ys = [p[1] / -p[2] * focal / (vertical / 2) for p in points]
                extent = max(abs(value) for value in xs + ys)
                check = {"station": station["id"], "task_id": station["task_id"],
                         "layout": layout, "object": name,
                         "ndc_bounds_xy": [[min(xs), min(ys)], [max(xs), max(ys)]],
                         "maximum_absolute_ndc": extent, "depth_range_m": [min(depth), max(depth)],
                         "passed": extent <= 1 - margin and min(depth) > .03 and max(depth) < 100.}
                station_checks.append(check)
                checks.append(check)
        summaries.append({"station": station["id"], "object_layout_checks": len(station_checks),
                          "maximum_absolute_ndc": max(c["maximum_absolute_ndc"] for c in station_checks),
                          "runtime_intrinsics_verified": recorded_lens is not None,
                          "reconstructed_camera_position_m": list(camera_world.ExtractTranslation())})
    expected = 3 * sum(sum(bool(obj["movable"]) for obj in NativeStation(station).config["objects"].values())
                       for station in config["stations"])
    return {"schema_version": 1, "scene_set": config["id"],
            "scope": "CPU geometric framing of authored movable-object bounds at station reset; not an occlusion or policy-execution test.",
            "pose_reconstruction": "Recorded camera-local matrix times authored G1 d435 anchor frame after station placement. Dynamic FK deflection after reset is excluded.",
            "intrinsics": lens, "runtime_report": source_name(runtime_path),
            "ndc_convention": "Visible image spans -1 to +1 on each axis; positive y is up.",
            "required_ndc_margin": margin, "expected_object_layout_checks": expected,
            "object_layout_checks": len(checks), "maximum_absolute_ndc": max(c["maximum_absolute_ndc"] for c in checks),
            "passed": len(checks) == expected and all(c["passed"] for c in checks),
            "stations": summaries, "checks": checks,
            "source_sha256": {source_name(path): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in sorted(sources)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE.parent / "config.json")
    parser.add_argument("--runtime-report", type=Path, required=True,
                        help="Completed six-station report containing head_camera transforms")
    parser.add_argument("--report", type=Path, default=HERE / "camera_framing.json")
    parser.add_argument("--margin", type=float, default=.09,
                        help="Required inset from the +/-1 normalized image boundary (default: 0.09)")
    args = parser.parse_args()
    if not math.isfinite(args.margin) or not 0 <= args.margin < 1:
        parser.error("Margin must be finite and between 0 and 1")
    result = validate(args.config, args.runtime_report, args.margin)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": result["passed"], "checks": len(result["checks"]),
                      "maximum_absolute_ndc": result["maximum_absolute_ndc"],
                      "report": source_name(args.report)}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
