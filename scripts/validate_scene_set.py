"""Validate composed cafe geometry and native task bindings without starting Isaac.

Run with bash scripts/usd_python.sh scripts/validate_scene_set.py.
This checks authored scene data; the separate runtime report tests real physics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def validate(config_path):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics
    from scene_sets.runtime import NativeStation
    config = json.loads(config_path.read_text())
    scene = ROOT / config["scene"]
    stage = Usd.Stage.Open(str(scene))
    checks = []

    def check(name, passed, **details):
        checks.append({"name": name, "passed": bool(passed), **details})

    check("usd_composition", not stage.GetCompositionErrors(), errors=[str(e) for e in stage.GetCompositionErrors()])
    # ComputeAllDependencies also traverses unselected vendor variants (e.g.
    # optional Inspire hands and Thor backpack), absent from the bundled G1.
    # Validate the active composition plus the assets it actually consumes.
    unresolved, runtime_assets = [], set()
    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            value = attr.Get()
            values = [value] if isinstance(value, Sdf.AssetPath) else (value if attr.GetTypeName() == Sdf.ValueTypeNames.AssetArray and value is not None else [])
            for asset in values:
                if asset.path and not asset.resolvedPath:
                    if asset.path == "OmniPBR.mdl":
                        runtime_assets.add(asset.path)
                    else:
                        unresolved.append({"attribute": str(attr.GetPath()), "asset": asset.path})
    check("active_scene_assets_resolve", not unresolved, unresolved=unresolved, isaac_builtin_assets=sorted(runtime_assets))
    roots = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    check("one_shared_articulation", roots == [config["robot_prim"] + "/TaskBaseAnchor"], paths=roots)
    scenes = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    check("one_physics_scene", scenes == [config["physics_prim"]], paths=scenes)
    robot = stage.GetPrimAtPath(config["robot_prim"])
    joints = [str(p.GetPath()) for p in Usd.PrimRange(robot) if p.IsA(UsdPhysics.RevoluteJoint)]
    check("g1_43_joints", len(joints) == 43, count=len(joints))
    check("colliding_floor", stage.GetPrimAtPath("/World/Floor").HasAPI(UsdPhysics.CollisionAPI))
    check("metric_z_up", UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == "Z")
    cache = UsdGeom.XformCache()
    stations = []
    for station in config["stations"]:
        native = NativeStation(station)
        state = {}
        maximum_error = 0.
        collisions = []
        for name, expected in native.initial_world_state().items():
            path = native.object_prim_path(name)
            prim = stage.GetPrimAtPath(path)
            check(station["id"] + "/" + name + "/exists", bool(prim), prim_path=path)
            if not prim:
                continue
            matrix = cache.GetLocalToWorldTransform(prim)
            q = matrix.ExtractRotationQuat()
            position = list(matrix.ExtractTranslation())
            state[name] = {"position": position, "orientation_wxyz": [q.GetReal(), *q.GetImaginary()]}
            maximum_error = max(maximum_error, math.dist(position, expected["position"]))
            if native.config["objects"][name]["movable"]:
                check(station["id"] + "/" + name + "/rigid", prim.HasAPI(UsdPhysics.RigidBodyAPI))
                colliders = [str(p.GetPath()) for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
                check(station["id"] + "/" + name + "/collision", bool(colliders))
                collisions.extend(colliders)
        check(station["id"] + "/initial_placement", maximum_error < 1e-5, maximum_error_m=maximum_error)
        check(station["id"] + "/camera", stage.GetPrimAtPath(station["camera_path"]).IsA(UsdGeom.Camera))
        cases = {}
        for persona, opposite in (("A", "B"), ("B", "A")):
            initial = native.evaluate_world_state(state, persona)["success"]
            correct = native.evaluate_world_state(native.frame.to_world_state(native.logic.reference_state(persona)), persona)["success"]
            wrong = native.evaluate_world_state(native.frame.to_world_state(native.logic.reference_state(opposite)), persona)["success"]
            compiled = native.compiled_instruction(persona)
            check(station["id"] + "/persona_" + persona, not initial and correct and not wrong)
            cases[persona] = {"composed_initial_success": initial, "cpu_correct_reference_success": correct,
                              "cpu_opposite_reference_success": wrong, "instruction": compiled.instruction}
        stations.append({"id": station["id"], "task_id": station["task_id"], "object_colliders": len(collisions), "personas": cases})
    return {"schema_version": 1, "scene_set": config["id"], "scope": "USD composition and CPU native-score parity; no robot execution",
            "scene": config["scene"], "scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
            "passed": all(c["passed"] for c in checks), "checks": checks, "stations": stations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "scene_sets/cafe/config.json")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = validate(args.config)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": result["passed"], "checks": len(result["checks"]),
                      "failures": [c for c in result["checks"] if not c["passed"]]}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
