#!/usr/bin/env python3
"""Rigid, explicitly authored placement in the official NuRec reference office.

Planning is CPU-only. No source room, source identity, or source motion is
reconstructed here. An official independently captured room is a visual
reference background; its learned volume does not supply collision geometry.
"""
from __future__ import annotations

from itertools import product

import numpy as np


SOURCE_RELATIVE_PATH = "data/raw/nurec_official_smoke/zh_fourth_floor_iphone/usd/zh_4th.usda"
SOURCE_REVISION = "58a4b600ca90c763f1e0dd59caadf18335386cac"
SOURCE_DATASET = "nvidia/PhysicalAI-Robotics-NuRec"
SOURCE_CAMERA_PATH = "/OmniverseKit_Persp"
SOURCE_CAMERA_POSITION = (0.2803622965229623, -5.5352591040524795, 1.9443577056813033)
SOURCE_CAMERA_QUATERNION_XYZW = (0.6035063603833729, -0.27648387114037926,
                               -0.3114964167676198, 0.6799314114798478)
SOURCE_RP_PATH = "/Render/OmniverseKit/HydraTextures/omni_kit_widget_viewport_ViewportTexture_0"
SOURCE_VOLUME_PATH = "/World/gauss"
REFERENCE_ANCHOR_XY = (2.05, -4.54)


def _bounds(bounds):
    low, high = np.asarray(bounds["min"], float), np.asarray(bounds["max"], float)
    if (low.shape != (3,) or high.shape != (3,) or not np.isfinite([low, high]).all()
            or np.any(high < low)):
        raise ValueError("Bounds require finite min/max triples with max >= min")
    return low, high


def _quaternion_xyzw(rotation):
    """Convert a proper 3x3 rotation to xyzw without a scipy dependency."""
    m = np.asarray(rotation, float)
    trace = float(np.trace(m))
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        q = np.array([(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
                      (m[1, 0] - m[0, 1]) / s, s / 4])
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + m[i, i] - m[j, j] - m[k, k])
        q = np.empty(4)
        q[i] = s / 4
        q[j] = (m[j, i] + m[i, j]) / s
        q[k] = (m[k, i] + m[i, k]) / s
        q[3] = (m[k, j] - m[j, k]) / s
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def _camera(eye, target, corners):
    """Author a USD -Z viewing camera and fit all supplied motion bounds."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    forward = target - eye
    distance = float(np.linalg.norm(forward))
    if distance < 1e-8:
        raise ValueError("Camera cannot share its target position")
    forward /= distance
    right = np.cross(forward, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-8:
        raise ValueError("Camera direction must not be parallel to the room up axis")
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rotation = np.column_stack((right, up, -forward))
    focal, horizontal = 14.0, 20.955
    vertical = horizontal * 9 / 16
    # Entire time-spanning bounds must fit with a 15% border. Camera movement
    # is authored, not an estimate of a camera from the human dataset.
    local = (corners - target) @ rotation
    tan_x, tan_y = horizontal / (2 * focal), vertical / (2 * focal)
    required = max(float(np.max(local[:, 2] + np.abs(local[:, 0]) / (0.85 * tan_x))),
                   float(np.max(local[:, 2] + np.abs(local[:, 1]) / (0.85 * tan_y))), 0.25)
    distance = max(distance, required)
    eye = target - forward * distance
    quaternion = _quaternion_xyzw(rotation)
    return {"eye": eye.tolist(), "target": target.tolist(),
            "pose_xyzw": [*eye.tolist(), *quaternion.tolist()],
            "focal_length_mm": focal, "horizontal_aperture_mm": horizontal,
            "vertical_aperture_mm": vertical, "clipping_range_m": [0.01, 100.0],
            "fit_bounds_margin_fraction": 0.15,
            "distance_from_official_camera_m": float(np.linalg.norm(eye - SOURCE_CAMERA_POSITION)),
            "provenance": "authored look-at and framing, initialized from official Persp camera eye"}


def plan_reference_placement(tracks_bounds, kind, source_floor_z=None, source_table_z=None, *,
                             yaw_degrees=0.0, anchor_xy=REFERENCE_ANCHOR_XY,
                             reference_floor_z=0.0, reference_table_z=0.85):
    """Plan one SE(3) for all actors and their optional authored scenery.

    `tracks_bounds` contains caller-supplied bounds over the complete motion.
    Callers must report their basis (visual vertices or link origins with an
    explicit margin). This function cannot establish visual-mesh coverage.
    `source_floor_z` and `source_table_z` refer to previously authored supports,
    not recovered human-recording surfaces. The result matrix uses column
    vectors: p_reference = R @ p_source + t. All distances are preserved.
    """
    low, high = _bounds(tracks_bounds)
    kind = "table" if kind == "manipulation" else kind
    if kind not in ("body", "signing", "table"):
        raise ValueError("kind must be body, signing, table, or manipulation")
    xy = np.asarray(anchor_xy, float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("anchor_xy must be a finite pair")
    numeric = [yaw_degrees, reference_floor_z, reference_table_z]
    numeric += [x for x in (source_floor_z, source_table_z) if x is not None]
    if not np.isfinite(numeric).all():
        raise ValueError("Placement heights and yaw must be finite")
    angle = np.deg2rad(yaw_degrees)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    center = (low + high) / 2
    translation = np.zeros(3)
    translation[:2] = xy - (rotation @ center)[:2]
    if kind == "body":
        if source_floor_z is None:
            translation[2] = reference_floor_z + 0.02 - low[2]
            anchor_rule = "authored 2 cm clearance below motion bounds; foot contact unknown"
        else:
            translation[2] = reference_floor_z - source_floor_z
            anchor_rule = "previously authored source floor aligned to official ground proxy"
    elif kind == "signing":
        translation[2] = reference_floor_z + 1.25 - center[2]
        anchor_rule = "authored signing motion center 1.25 m above reference ground"
    else:
        if source_table_z is None:
            raise ValueError("Table placement requires the previously authored source_table_z")
        translation[2] = reference_table_z - source_table_z
        anchor_rule = "previously authored tabletop aligned to authored reference tabletop height"
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, translation
    corners = np.array(list(product(*zip(low, high))))
    mapped = corners @ rotation.T + translation
    ref_low, ref_high = mapped.min(axis=0), mapped.max(axis=0)
    camera = _camera(SOURCE_CAMERA_POSITION, (ref_low + ref_high) / 2, mapped)
    transformed_floor = None if source_floor_z is None else float(source_floor_z + translation[2])
    floor_error = None if transformed_floor is None else float(transformed_floor - reference_floor_z)
    limitations = [
        "Independent official office background; it is not the human dataset's reconstructed room.",
        "Actor placement and camera are authored; no recovered source-to-room calibration is claimed.",
        "The learned room volume has no reconstructed furniture collision geometry.",
        "Rigid placement preserves motion scale and timing; it does not validate contact or task success.",
        "Bounds framing cannot detect occlusion by the learned room; rendered output requires inspection.",
    ]
    hide_floor = kind != "body" or (floor_error is not None and abs(floor_error) > 1e-6)
    if hide_floor:
        limitations.append("Omit the old authored floor proxy; retain the reference stage's ground plane. "
                           "Transform tabletop and actors together. Existing table legs may not meet the new ground.")
    return {
        "environment_kind": "official_reference_room_with_authored_rigid_motion_placement",
        "kind": kind, "source_motion_scale": 1.0, "matrix_convention": "column vectors, metres",
        "source_to_reference_4x4": transform.tolist(),
        "rotation_3x3": rotation.tolist(), "translation_m": translation.tolist(),
        "camera_pose_xyzw": camera["pose_xyzw"], "camera": camera,
        "reference_anchor": {"xy_m": xy.tolist(), "floor_z_m": float(reference_floor_z),
                             "table_z_m": float(reference_table_z) if kind == "table" else None,
                             "rule": anchor_rule},
        "source_bounds": {"min": low.tolist(), "max": high.tolist()},
        "reference_bounds": {"min": ref_low.tolist(), "max": ref_high.tolist()},
        "transformed_source_floor_z_m": transformed_floor,
        "reference_floor_alignment_error_m": floor_error,
        "omit_old_authored_floor": hide_floor,
        "source_room": {"dataset": SOURCE_DATASET, "revision": SOURCE_REVISION,
                        "path": SOURCE_RELATIVE_PATH, "license": "CC-BY-4.0"},
        "limitations": limitations,
    }


def apply_authored_transform(stage, prim_path, plan):
    """Append placement to an identity Xform without overwriting prior ops.

    Create an identity wrapper if an actor/scenery root already has a nonidentity
    local transform. Only the current USD edit target is written; callers should
    use the session layer to preserve original learned room files.
    """
    from pxr import Gf, UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"Missing prim: {prim_path}")
    xf = UsdGeom.Xformable(prim)
    if not xf:
        raise ValueError(f"Not Xformable: {prim_path}")
    if not np.allclose(np.asarray(xf.GetLocalTransformation()), np.eye(4), atol=1e-9):
        raise ValueError("Placement requires an identity root; use a new wrapper to preserve existing transforms")
    matrix = np.asarray(plan["source_to_reference_4x4"], float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-8)):
        raise ValueError("Placement must be a finite proper SE(3), without scaling")
    op = xf.AddTransformOp(opSuffix="personaReferencePlacement")
    op.Set(Gf.Matrix4d(matrix.T.tolist()))
    return op
