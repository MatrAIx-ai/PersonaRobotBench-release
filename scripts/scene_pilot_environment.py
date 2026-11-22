#!/usr/bin/env python3
"""Authored, source-aligned test scenery for existing kinematic human replays.

This module adds a floor and optionally a table. It neither reconstructs the
recording room nor changes robot/object motion, collision settings, or gravity.
Geometry planning is CPU-only; importing it does not start Isaac Sim.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def bounds_from_points(points):
    """Return finite world bounds from any nonempty (..., 3) position array."""
    values = np.asarray(points, dtype=float)
    if values.ndim < 2 or values.shape[-1] != 3 or not values.size or not np.isfinite(values).all():
        raise ValueError("Require finite, nonempty world positions with shape (..., 3)")
    values = values.reshape(-1, 3)
    return {"min": values.min(axis=0).tolist(), "max": values.max(axis=0).tolist()}


def _checked_bounds(bounds):
    lo, hi = np.asarray(bounds["min"], float), np.asarray(bounds["max"], float)
    if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all() or np.any(hi < lo):
        raise ValueError("Bounds require finite min/max triples with max >= min")
    return lo, hi


def articulated_object_bounds(urdf, link_names, link_positions, link_wxyz):
    """Bound every original visual mesh vertex at every supplied FK frame.

    Uses the loader's world link poses, including articulation; using only the
    object root would miss the moving lid. Visual origin and mesh scale apply.
    Requires trimesh and scipy on the CPU preparation environment, not in Isaac.
    """
    import trimesh
    from scipy.spatial.transform import Rotation

    urdf = Path(urdf).resolve()
    names = list(link_names)
    pos, quat = np.asarray(link_positions, float), np.asarray(link_wxyz, float)
    if (not names or len(names) != len(set(names)) or pos.ndim != 3 or pos.shape[1:] != (len(names), 3)
            or not len(pos) or quat.shape != (*pos.shape[:-1], 4) or not np.isfinite(pos).all()
            or not np.isfinite(quat).all() or not np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=1e-5)):
        raise ValueError("Require normalized, finite aligned world link poses for every frame")
    meshes = {}
    sources = []
    tree = ET.parse(urdf).getroot()
    for link in tree.findall("link"):
        vertices = []
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                raise ValueError("Object bounds currently require mesh visuals for every visual")
            mesh_path = (urdf.parent / mesh.attrib["filename"]).resolve()
            scale = np.fromstring(mesh.attrib.get("scale", "1 1 1"), sep=" ")
            origin = visual.find("origin")
            attrs = {} if origin is None else origin.attrib
            xyz = np.fromstring(attrs.get("xyz", "0 0 0"), sep=" ")
            rpy = np.fromstring(attrs.get("rpy", "0 0 0"), sep=" ")
            if (any(x.shape != (3,) or not np.isfinite(x).all() for x in (scale, xyz, rpy))
                    or np.any(scale <= 0)):
                raise ValueError("Invalid mesh origin or scale")
            loaded = trimesh.load(mesh_path, force="mesh", process=False)
            local = np.asarray(loaded.vertices) * scale
            transformed = local @ Rotation.from_euler("xyz", rpy).as_matrix().T + xyz
            bounds_from_points(transformed)
            vertices.append(transformed)
            sources.append({"path": str(mesh_path), "sha256": hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
                            "vertices": len(local), "link": link.attrib["name"]})
        if vertices:
            meshes[link.attrib["name"]] = np.concatenate(vertices)
    if not meshes or set(meshes) - set(names):
        raise ValueError("Every mesh-bearing URDF link must have supplied world FK")
    lower = np.full((len(pos), 3), np.inf)
    upper = np.full_like(lower, -np.inf)
    for name, local in meshes.items():
        index = names.index(name)
        rotations = Rotation.from_quat(quat[:, index], scalar_first=True).as_matrix()
        # Bound memory for long sequences; do not approximate with root poses.
        for start in range(0, len(pos), 32):
            stop = min(start + 32, len(pos))
            cloud = np.einsum("fij,vj->fvi", rotations[start:stop], local) + pos[start:stop, index, None, :]
            lower[start:stop] = np.minimum(lower[start:stop], cloud.min(axis=1))
            upper[start:stop] = np.maximum(upper[start:stop], cloud.max(axis=1))
    return {"bounds": {"min": lower.min(axis=0).tolist(), "max": upper.max(axis=0).tolist()},
            "frames": len(pos), "bottom_z_per_frame_m": lower[:, 2].tolist(),
            "mesh_sources": sources, "urdf": str(urdf), "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
            "method": "all visual mesh vertices transformed by supplied world link FK at every frame"}


def plan_environment(*, dataset, sample_id, user_id, motion_bounds, kind="floor", object_geometry=None,
                     floor_z=None, clearance_m=0.005):
    """Create a JSON-serializable plan without moving the supplied actors.

    For a table, height comes from the minimum transformed object-mesh vertex
    over the complete replay, minus clearance. This is an authored conservative
    support, not an estimate of the source room or proof of support contact.
    A floor-only scene is for gesture/body-motion visualization. If floor_z is
    absent it is placed below the motion bounds (no inferred foot contact).
    """
    if kind not in ("floor", "table"):
        raise ValueError("Environment kind must be floor or table")
    if not all(isinstance(x, str) and x.strip() for x in (dataset, sample_id, user_id)):
        raise ValueError("Released dataset/sample/user identity must be provided")
    if not np.isfinite(clearance_m) or clearance_m <= 0:
        raise ValueError("Require a positive mesh clearance")
    low, high = _checked_bounds(motion_bounds)
    center = (low + high) / 2
    floor = min(0.0, float(low[2]) - 0.15) if floor_z is None else float(floor_z)
    if not np.isfinite(floor) or floor > low[2]:
        raise ValueError("Floor must be finite and no higher than supplied motion lower bound")
    widths = np.maximum(high[:2] - low[:2] + 2.0, 3.0)
    boxes = [{"name": "Floor", "position_m": [*center[:2].tolist(), floor - 0.03],
              "size_m": [*widths.tolist(), 0.06], "color": [0.17, 0.21, 0.26], "collision": True}]
    support = None
    if kind == "table":
        if object_geometry is None:
            raise ValueError("Table placement requires measured articulated object-mesh bounds")
        obj_low, obj_high = _checked_bounds(object_geometry["bounds"])
        top = float(obj_low[2]) - clearance_m
        if top - floor < 0.20:
            raise ValueError("Object coordinates leave insufficient height for the authored table")
        xy = (obj_low[:2] + obj_high[:2]) / 2
        size = np.maximum(obj_high[:2] - obj_low[:2] + 0.30, [1.10, 0.80])
        thickness = 0.045
        boxes.append({"name": "TableTop", "position_m": [*xy.tolist(), top - thickness / 2],
                      "size_m": [*size.tolist(), thickness], "color": [0.30, 0.38, 0.42], "collision": True})
        leg_height = top - thickness - floor
        for index, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            boxes.append({"name": f"TableLeg{index}",
                          "position_m": [float(xy[0] + sx * (size[0] / 2 - 0.065)),
                                         float(xy[1] + sy * (size[1] / 2 - 0.065)), floor + leg_height / 2],
                          "size_m": [0.05, 0.05, leg_height], "color": [0.11, 0.15, 0.18], "collision": True})
        bottoms = np.asarray(object_geometry.get("bottom_z_per_frame_m", [obj_low[2]]), float)
        if bottoms.ndim != 1 or not len(bottoms) or not np.isfinite(bottoms).all() or bottoms.min() < top:
            raise ValueError("Invalid object bottom evidence or table intersects the object")
        support = {"top_z_m": top, "clearance_rule": "minimum object mesh vertex z over all frames minus clearance",
                   "minimum_object_gap_m": float(bottoms.min() - top),
                   "initial_object_gap_m": float(bottoms[0] - top), "final_object_gap_m": float(bottoms[-1] - top),
                   "object_geometry": object_geometry}
    extent = float(np.linalg.norm(high - low))
    distance = max(extent * 1.6, 1.15)
    return {"schema_version": 1, "environment_kind": "authored_standard_test_environment",
            "dataset": dataset, "sample_id": sample_id, "user_id": user_id, "scene_type": kind,
            "length_units": "meters", "up_axis": "Z", "source_to_scene_transform": np.eye(4).tolist(),
            "source_environment_reconstructed": False, "actor_motion_modified": False,
            "physical_interaction_validated": False, "personalized_goal_state_task_success": "NOT_EVALUATED",
            "floor_z_m": floor, "motion_bounds": {"min": low.tolist(), "max": high.tolist()},
            "boxes": boxes, "support": support,
            "camera_hint": {"eye": (center + distance * np.array([-0.60, -0.80, 0.55])).tolist(),
                            "target": center.tolist()},
            "limitations": ["The floor/table are benchmark-authored scenery, not the recorded source environment.",
                            "Actor source poses and identity are preserved; existing replay remains kinematic.",
                            "Static scenery has collision geometry; enabling it does not validate actor contact or control.",
                            "Object geometry clearance does not certify robot-hand clearance or physical grasp success."]}


def add_authored_environment(stage, plan, root_path="/World/AuthoredEnvironment"):
    """Add only static scenery below a new USD prim; never change existing actors.

    Call after original actors are imported and before SimulationManager setup.
    The JSON plan is also embedded in USD so the provenance survives export.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    if plan.get("environment_kind") != "authored_standard_test_environment":
        raise ValueError("Require an explicit authored environment plan")
    if root_path != "/World/AuthoredEnvironment":
        raise ValueError("Use the dedicated authored-environment namespace")
    if stage.GetPrimAtPath(root_path):
        raise ValueError("Refusing to overwrite existing scene geometry")
    root = UsdGeom.Xform.Define(stage, root_path).GetPrim()
    root.CreateAttribute("personarobotbench:authoredEnvironmentPlan", Sdf.ValueTypeNames.String).Set(
        json.dumps(plan, sort_keys=True))
    paths = []
    for item in plan["boxes"]:
        path = root_path + "/" + item["name"]
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*item["position_m"]))
        cube.AddScaleOp().Set(Gf.Vec3f(*item["size_m"]))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*item["color"])])
        if item["collision"]:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
        paths.append(path)
    return paths
