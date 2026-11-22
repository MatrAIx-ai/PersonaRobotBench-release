"""Author a fresh whole-robot placement while preserving source scene data.

The Robot subtree receives one rigid transform at scene authoring time. The
world-side fixed-pelvis anchor follows that authored pose. Native joint frames,
limits, object/support geometry and runtime actuation interfaces are preserved.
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
from scipy.spatial.transform import Rotation

from arctic_g1_kinematics import finite_vector, matrix_pose, rigid_matrix


def artifact(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def placement_transform(old_world_wrist, desired_position_m, yaw_delta_degrees):
    old = rigid_matrix(old_world_wrist)
    target = finite_vector(desired_position_m, 3, "Desired initial wrist metres")
    if type(yaw_delta_degrees) not in (int, float) or not math.isfinite(yaw_delta_degrees) or not -180 <= yaw_delta_degrees <= 180:
        raise ValueError("Declare a finite initial yaw delta within [-180,180] degrees")
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("z", yaw_delta_degrees, degrees=True).as_matrix()
    result[:3, 3] = target - result[:3, :3] @ old[:3, 3]
    return result


def author(base_candidate, output, *, neutral_wrist_position_m, yaw_delta_degrees=180., source_candidate=False):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils
    if type(source_candidate) is not bool:
        raise ValueError("Explicit Boolean source-candidate selection required")
    if source_candidate:
        from prepare_arctic_g1_sources import preflight
    else:
        from prepare_arctic_g1_candidate import preflight
    base = Path(base_candidate).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError("Use a fresh authored candidate")
    spec = copy.deepcopy(preflight(base))
    parent_records = {name: artifact(base / name) for name in ("g1_candidate.json", "initial.usda")}
    output.mkdir(parents=True)
    shutil.copy2(base / "initial.usda", output / "initial.usda")
    generator = output / "generator_snapshot.py"
    shutil.copy2(spec["generator_snapshot"]["path"], generator)
    spec["generator_snapshot"] = artifact(generator)
    stage = Usd.Stage.Open(str(output / "initial.usda"))
    cache = UsdGeom.XformCache()
    wrist_path = spec["hand_mounts"]["right"]["wrist_body"]
    old_wrist = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(wrist_path)), dtype=float).T
    change = placement_transform(old_wrist, neutral_wrist_position_m, yaw_delta_degrees)
    root = stage.GetPrimAtPath(spec["robot_path"])
    old_root = np.asarray(cache.GetLocalToWorldTransform(root), dtype=float).T
    parent = np.asarray(cache.GetLocalToWorldTransform(root.GetParent()), dtype=float).T
    local = np.linalg.inv(parent) @ change @ old_root
    UsdGeom.Xform(root).MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
    cache.Clear()
    pelvis = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(spec["pelvis_body"])), dtype=float).T
    anchor = UsdPhysics.FixedJoint(stage.GetPrimAtPath(spec["articulation_path"]))
    if not anchor or anchor.GetBody0Rel().GetTargets() or list(map(str, anchor.GetBody1Rel().GetTargets())) != [spec["pelvis_body"]]:
        raise ValueError("Require a world-to-pelvis fixed anchor")
    pose = matrix_pose(pelvis)
    w, x, y, z = pose["orientation_wxyz"]
    anchor.GetLocalPos0Attr().Set(Gf.Vec3f(*pose["position_m"]))
    anchor.GetLocalRot0Attr().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    stage.GetRootLayer().Save()
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(output / "initial.usda"))
    if unresolved:
        raise ValueError("Authored placement has unresolved USD assets")
    dependencies = {str(Path(layer.realPath).resolve()) for layer in layers if layer.realPath}
    dependencies.update(str(Path(path).resolve()) for path in assets)
    dependencies.discard(str((output / "initial.usda").resolve()))
    if dependencies != {row["path"] for row in spec.get("asset_dependencies", [])}:
        raise ValueError("Moving the candidate changed its resolved source asset dependencies")
    # Retain original declared input dependencies and add the immutable author
    # snapshot. Its bytes are checked by the existing candidate preflight.
    snapshot = output / "placement_author_snapshot.py"
    snapshot.write_bytes(Path(__file__).read_bytes())
    spec["preparation_sources"].append(artifact(snapshot))
    spec["scene_sha256"] = artifact(output / "initial.usda")["sha256"]
    spec["placement_variant"] = {"schema_version": "arctic.g1_authored_placement/1",
        "parent_candidate": parent_records, "author_source": artifact(__file__), "author_snapshot": artifact(snapshot),
        "world_robot_rigid_transform": change.tolist(), "yaw_delta_degrees": yaw_delta_degrees,
        "desired_initial_wrist_position_m": list(map(float, neutral_wrist_position_m)),
        "new_fixed_pelvis_pose": pose, "source_arrays_changed": False,
        "object_and_support_scene_prims_changed": False, "native_joint_frames_and_limits_changed": False,
        "scope": "Prospective scene authoring condition; engineering/policy acceptance requires new measured execution"}
    with (output / "g1_candidate.json").open("x") as stream:
        json.dump(spec, stream, indent=2, allow_nan=False); stream.write("\n")
    preflight(output)
    for name, record in parent_records.items():
        if artifact(base / name) != record:
            raise ValueError("Parent candidate changed during authoring")
    return spec


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--neutral-wrist-position", type=float, nargs=3, required=True)
    parser.add_argument("--yaw-delta-degrees", type=float, default=180.)
    parser.add_argument("--source-candidate", action="store_true", help="Use the strict source-use preflight; no original use checker is inferred")
    args = parser.parse_args(argv)
    spec = author(args.base_candidate, args.out, neutral_wrist_position_m=args.neutral_wrist_position,
                  yaw_delta_degrees=args.yaw_delta_degrees, source_candidate=args.source_candidate)
    print(json.dumps({"number": spec["number"], "status": "CPU_AUTHORED_REQUIRES_FRESH_PHYSICAL_VALIDATION",
                      "yaw_delta_degrees": args.yaw_delta_degrees, "out": str(args.out)}))


if __name__ == "__main__":
    main()
