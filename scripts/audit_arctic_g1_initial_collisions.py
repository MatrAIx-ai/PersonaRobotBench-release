"""Audit every enabled native G1 collider against object and table on CPU.

Purpose and visibility do not filter collision geometry. Instance proxies,
meshes and analytic primitives are included. Mesh convexHull tests use the
mathematical input hull; PhysX cooked hulls/contact offsets are not measured.
Sphere/cylinder separation uses outer hulls, overlap uses inner hulls.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def transform(matrix, points):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def convex_intersection_radius(a, b):
    equations = np.concatenate([a, b])
    result = linprog([0., 0., 0., -1.], A_ub=np.c_[equations[:, :3], np.ones(len(equations))],
                     b_ub=-equations[:, 3], bounds=[(None, None)] * 4, method="highs")
    if not result.success:
        raise ValueError("Convex intersection solver failed: " + result.message)
    return float(result.x[3])


def geometry(kind, matrix, *, points=None, size=2., radius=1., height=2., axis="Z", samples=128):
    """Return inner/outer unit-normal halfspaces plus exact broad-phase bounds."""
    matrix = np.asarray(matrix, dtype=float)
    linear, center = matrix[:3, :3], matrix[:3, 3]
    if kind == "Mesh":
        vertices = transform(matrix, points)
        hull = ConvexHull(vertices)
        return hull.equations, hull.equations, vertices.min(0), vertices.max(0)
    if kind == "Cube":
        points = np.array(list(itertools.product((-.5 * size, .5 * size), repeat=3)))
        return geometry("Mesh", matrix, points=points)
    if kind == "Sphere":
        i = np.arange(samples)
        z = 1. - 2. * (i + .5) / samples
        phi = i * (np.pi * (3. - np.sqrt(5.)))
        points = radius * np.c_[np.sqrt(1. - z*z) * np.cos(phi), np.sqrt(1. - z*z) * np.sin(phi), z]
        support = lambda normals: normals @ center + radius * np.linalg.norm(normals @ linear, axis=1)
        extent = radius * np.linalg.norm(linear, axis=1)
    elif kind == "Cylinder":
        coordinate = "XYZ".index(axis)
        radial = [i for i in range(3) if i != coordinate]
        angles = np.arange(samples) * 2. * np.pi / samples
        points = np.zeros((2 * samples, 3))
        for index, sign in enumerate((-1., 1.)):
            subset = slice(index * samples, (index + 1) * samples)
            points[subset, coordinate] = sign * height / 2.
            points[subset, radial[0]] = radius * np.cos(angles)
            points[subset, radial[1]] = radius * np.sin(angles)
        def support(normals):
            local = normals @ linear
            return normals @ center + radius * np.linalg.norm(local[:, radial], axis=1) + height / 2. * abs(local[:, coordinate])
        extent = radius * np.linalg.norm(linear[:, radial], axis=1) + height / 2. * abs(linear[:, coordinate])
    else:
        raise ValueError("Unsupported enabled collision geometry: " + kind)
    inner = ConvexHull(transform(matrix, points)).equations
    normals = inner[:, :3]
    outer = np.c_[normals, -support(normals)]
    return inner, outer, center - extent, center + extent


def inventory(candidate):
    from pxr import Usd, UsdGeom, UsdPhysics
    candidate = Path(candidate).resolve(strict=True)
    spec = json.loads((candidate / "g1_candidate.json").read_text())
    scene = candidate / spec["scene"]
    if digest(scene) != spec["scene_sha256"]:
        raise ValueError("Frozen candidate scene hash differs")
    stage = Usd.Stage.Open(str(scene))
    cache = UsdGeom.XformCache()
    colliders, disabled, unsupported, self_collision_settings = [], [], [], []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        for attr in prim.GetAttributes():
            if "selfcollision" in attr.GetName().lower():
                self_collision_settings.append({"path": str(prim.GetPath()), "attribute": attr.GetName(), "value": attr.Get()})
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        path = str(prim.GetPath())
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            disabled.append(path); continue
        role = "robot" if path.startswith(spec["robot_path"] + "/") else "object" if path.startswith("/World/Object/") else "table" if path == "/World/Table" else "other"
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        kind = prim.GetTypeName()
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float).T
        kwargs = {}
        if kind == "Mesh":
            kwargs["points"] = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        elif kind == "Sphere":
            kwargs["radius"] = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        elif kind == "Cylinder":
            cylinder = UsdGeom.Cylinder(prim)
            kwargs.update(radius=cylinder.GetRadiusAttr().Get(), height=cylinder.GetHeightAttr().Get(), axis=cylinder.GetAxisAttr().Get())
        elif kind == "Cube":
            kwargs["size"] = UsdGeom.Cube(prim).GetSizeAttr().Get()
        else:
            unsupported.append({"path": path, "kind": kind}); continue
        inner, outer, low, high = geometry(kind, matrix, **kwargs)
        approximation = prim.GetAttribute("physics:approximation").Get() if kind == "Mesh" else "analytic"
        colliders.append({"path": path, "owner": str(owner.GetPath()) if owner else path,
                          "role": role, "kind": kind, "purpose": str(UsdGeom.Imageable(prim).ComputePurpose()),
                          "approximation": approximation, "inner": inner, "outer": outer, "low": low, "high": high})
    return spec, colliders, disabled, unsupported, self_collision_settings


def audit(candidate):
    spec, colliders, disabled, unsupported, settings = inventory(candidate)
    robot = [row for row in colliders if row["role"] == "robot"]
    scene = [row for row in colliders if row["role"] in ("object", "table")]
    pairs, overlaps, touching, ambiguous = [], [], [], []
    for a, b in itertools.product(robot, scene):
        delta = np.minimum(a["high"], b["high"]) - np.maximum(a["low"], b["low"])
        if np.any(delta < -1e-8):
            continue
        outer = convex_intersection_radius(a["outer"], b["outer"])
        inner = convex_intersection_radius(a["inner"], b["inner"])
        row = {"robot_collider": a["path"], "robot_owner": a["owner"], "scene_collider": b["path"],
               "scene_owner": b["owner"], "scene_role": b["role"], "robot_kind": a["kind"],
               "robot_purpose": a["purpose"], "aabb_overlap_extent_m": delta.tolist(),
               "inner_intersection_radius_m": inner, "outer_intersection_radius_m": outer}
        if inner > 1e-7:
            row["result"] = "POSITIVE_VOLUME_INPUT_CONVEX_OVERLAP"; overlaps.append(row)
        elif outer < -1e-7:
            row["result"] = "SEPARATED_AFTER_NARROW_PHASE"
        elif abs(outer) <= 1e-7:
            row["result"] = "BOUNDARY_TOUCH_OR_NUMERIC"; touching.append(row)
        else:
            row["result"] = "ANALYTIC_APPROXIMATION_REQUIRES_REFINEMENT"; ambiguous.append(row)
        pairs.append(row)
    counts = Counter((row["role"], row["kind"], row["purpose"]) for row in colliders)
    return {"schema_version": "arctic.g1_complete_initial_input_collision_audit/1", "number": spec["number"],
        "candidate": str(Path(candidate).resolve()), "candidate_spec_sha256": digest(Path(candidate) / "g1_candidate.json"),
        "scene_sha256": spec["scene_sha256"], "audit_source_sha256": digest(__file__),
        "scope": "All enabled native robot colliders versus source object parts and authored table at frozen initial pose; mathematical input hulls, not a PhysX cooked/global-runtime certificate",
        "status": "INPUT_CONVEX_OVERLAP_FOUND" if overlaps else "UNRESOLVED_GEOMETRY" if unsupported or ambiguous else "NO_POSITIVE_VOLUME_ROBOT_SCENE_INPUT_OVERLAP",
        "enabled_colliders": len(colliders), "robot_colliders": len(robot), "scene_colliders": len(scene),
        "collider_inventory": [{"role": key[0], "kind": key[1], "purpose": key[2], "count": n} for key,n in sorted(counts.items())],
        "disabled_colliders": disabled, "unsupported_enabled_colliders": unsupported,
        "tested_robot_scene_pairs": len(robot) * len(scene), "broad_phase_overlap_pairs": len(pairs),
        "narrow_phase_positive_overlap_pairs": overlaps, "boundary_touch_pairs": touching, "ambiguous_pairs": ambiguous,
        "narrow_phase_diagnostics": pairs, "robot_self_pairs_outside_this_audit_scope": len(robot)*(len(robot)-1)//2,
        "authored_self_collision_settings": settings, "purpose_filter_used": False, "instance_proxies_included": True,
        "ignored_enabled_geometry_count": len(unsupported), "new_simulations": 0, "new_model_calls": 0,
        "task_outcome": "NOT_EVALUATED", "source_persona_outcome": "NOT_EVALUATED"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists(): raise FileExistsError("Use a fresh read-only-audit output file")
    rows = []
    for candidate in args.candidate:
        row = audit(candidate); rows.append(row)
        print(json.dumps({"number": row["number"], "status": row["status"], "robot_colliders": row["robot_colliders"],
                          "overlap_pairs": len(row["narrow_phase_positive_overlap_pairs"])}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream: json.dump({"schema_version": "b06.complete_initial_collision_cohort/1", "rows": rows},stream,indent=2,allow_nan=False)


if __name__ == "__main__": main()
