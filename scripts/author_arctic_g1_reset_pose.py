"""Bake a fresh bounded robot reset pose into an immutable G1 candidate.

The joint graph supplies every robot body's pose. Body-local geometry and
native physics joint frames/limits remain unchanged. Source objects and table
remain at their parent scene states. This is CPU scene authoring only.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np

import arctic_g1_kinematics as kinematics
from arctic_g1_kinematics import load_candidate
from prepare_arctic_g1_candidate import artifact, digest, preflight


def reset_coordinates(model, initial, targets):
    if not isinstance(targets, dict) or not targets or set(targets) - set(model.limits):
        raise ValueError("Use an explicit nonempty subset of native robot joints")
    result = model.validate_q(initial)
    result.update(targets)
    return model.validate_q(result)


def geometry_screen(stage, spec):
    """Record potential input-AABB overlap; physical contacts need readback."""
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"], False, True)
    def enabled(prim):
        return prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
    def bounds(prim):
        box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
        if box.IsEmpty():
            raise ValueError("Enabled collider has empty bounds: " + str(prim.GetPath()))
        low, high = np.asarray(box.GetMin()), np.asarray(box.GetMax())
        if not np.isfinite(low).all() or not np.isfinite(high).all():
            raise ValueError("Enabled collider has nonfinite bounds: " + str(prim.GetPath()))
        return low, high
    scene = []
    for body in spec.get("object_bodies", []):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(body), Usd.TraverseInstanceProxies()):
            if enabled(prim):
                scene.append((prim, "object"))
    support = stage.GetPrimAtPath(spec.get("support_body", "/World/Table"))
    if support and enabled(support):
        scene.append((support, "table"))
    boxes = []
    seen = set()
    for prim, kind in scene:
        path = str(prim.GetPath())
        if path in seen:
            continue
        seen.add(path)
        low, high = bounds(prim)
        boxes.append((path, kind, low, high))
    rows, tested = [], 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(spec["robot_path"]), Usd.TraverseInstanceProxies()):
        if not enabled(prim):
            continue
        low, high = bounds(prim)
        tested += 1
        for name, kind, other_low, other_high in boxes:
            overlap = np.minimum(high, other_high) - np.maximum(low, other_low)
            if np.all(overlap > 1e-9):
                rows.append({"robot_collider": str(prim.GetPath()), "scene_collider": name,
                             "kind": kind, "input_aabb_intersection_extent_m": overlap.tolist()})
    return {"scope": "All-purpose enabled input collider AABBs including guide and instance proxies; cooked geometry and post-reset contacts require physical measurement",
            "robot_colliders_checked": tested, "scene_colliders_checked": len(boxes),
            "ignored_enabled_geometry": 0,
            "potential_overlaps": rows, "task_success": "NOT_EVALUATED"}


def author(base_candidate, output, *, joint_targets_rad, source_candidate=False):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils
    if type(source_candidate) is not bool:
        raise ValueError("Explicit Boolean source-candidate selection required")
    if source_candidate:
        from prepare_arctic_g1_sources import preflight as selected_preflight
    else:
        selected_preflight = preflight
    base = Path(base_candidate).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError("Use a fresh reset-pose candidate")
    model, original = load_candidate(base, source_candidate=source_candidate)
    spec = copy.deepcopy(original)
    q0 = reset_coordinates(model, spec["initial_joint_positions_rad"], joint_targets_rad)
    world_poses = model.poses(q0)
    parent_files = {name: artifact(base / name) for name in ("initial.usda", "g1_candidate.json")}
    output.mkdir(parents=True)
    shutil.copyfile(base / "initial.usda", output / "initial.usda")
    snapshot = output / "generator_snapshot.py"
    shutil.copyfile(spec["generator_snapshot"]["path"], snapshot)
    spec["generator_snapshot"] = artifact(snapshot)
    stage = Usd.Stage.Open(str(output / "initial.usda"))
    cache = UsdGeom.XformCache()
    for body in sorted(world_poses, key=lambda name: (name.count("/"), name)):
        prim = stage.GetPrimAtPath(body)
        if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError("Native FK body does not identify an actual rigid body")
        transformable = UsdGeom.Xformable(prim)
        desired = world_poses[body]
        if transformable.GetResetXformStack():
            local = desired
        else:
            parent = np.asarray(cache.GetLocalToWorldTransform(prim.GetParent()), dtype=float).T
            local = np.linalg.inv(parent) @ desired
        transformable.MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
        cache.Clear()
    for name, row in spec["joints"].items():
        prim = stage.GetPrimAtPath(row["path"])
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            raise ValueError("Native DOF no longer identifies a revolute joint")
        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        if not drive:
            raise ValueError("Native robot joint lacks its existing motor drive")
        drive.GetTargetPositionAttr().Set(math.degrees(q0[name]))
        drive.GetTargetVelocityAttr().Set(0.)
        prim.AddAppliedSchema("PhysicsJointStateAPI:angular")
        prim.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(math.degrees(q0[name]))
        prim.CreateAttribute("state:angular:physics:velocity", Sdf.ValueTypeNames.Float).Set(0.)
    stage.GetRootLayer().Save()
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(output / "initial.usda"))
    if unresolved:
        raise ValueError("Reset scene has unresolved native assets")
    dependencies = {str(Path(layer.realPath).resolve()) for layer in layers if layer.realPath}
    dependencies.update(str(Path(path).resolve()) for path in assets)
    dependencies.discard(str((output / "initial.usda").resolve()))
    if dependencies != {row["path"] for row in spec["asset_dependencies"]}:
        raise ValueError("Reset pose changed the source asset dependency set")
    # Freeze the author and numerical kinematics implementation separately from
    # the unchanged base G1/physics runtime used by the prospective worker.
    for name, source in [("reset_pose_author_snapshot.py", Path(__file__)),
                         ("reset_pose_kinematics_snapshot.py", Path(kinematics.__file__))]:
        path = output / name
        shutil.copyfile(source, path)
        spec["preparation_sources"].append(artifact(path))
    spec["initial_joint_positions_rad"] = q0
    spec["robot_reset"] = "Declared bounded authored robot joint pose, baked into body transforms and native angular state before physics"
    spec["scene_sha256"] = digest(output / "initial.usda")
    spec["reset_pose_variant"] = {"schema_version": "arctic.g1_authored_reset_pose/1",
        "parent_candidate": parent_files, "author_source": artifact(__file__),
        "changed_robot_joints": dict(joint_targets_rad),
        "source_arrays_changed": False, "object_and_table_prims_changed": False,
        "native_joint_local_frames_and_limits_changed": False, "masses_and_collision_shapes_changed": False,
        "body_world_poses": "Native USD joint-frame FK at the declared new reset coordinates",
        "runtime_requirement": "New physical reset-order verification and task controls before model evaluation"}
    spec["initial_geometry_screen"] = geometry_screen(stage, spec)
    with (output / "g1_candidate.json").open("x") as stream:
        json.dump(spec, stream, indent=2, allow_nan=False); stream.write("\n")
    selected_preflight(output)
    actual_model, actual_spec = load_candidate(output, source_candidate=source_candidate)
    # load_candidate checks every reset body against the joint-frame FK, and
    # independently revalidates all frozen source/runtime dependencies.
    for name, record in parent_files.items():
        if artifact(base / name) != record:
            raise ValueError("Parent candidate changed while authoring a reset")
    return actual_spec


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--joint-targets", type=Path, required=True, help="Private authoring JSON map of native joint radians")
    parser.add_argument("--source-candidate", action="store_true", help="Use strict source-use preflight; preserve missing original checker status")
    args = parser.parse_args(argv)
    targets = json.loads(args.joint_targets.read_text())
    spec = author(args.base_candidate, args.out, joint_targets_rad=targets, source_candidate=args.source_candidate)
    print(json.dumps({"number": spec["number"], "status": "CPU_AUTHORED_RESET_POSE_REQUIRES_PHYSICAL_VALIDATION",
        "changed_joints": len(targets), "potential_aabb_overlaps": len(spec["initial_geometry_screen"]["potential_overlaps"])}))


if __name__ == "__main__":
    main()
