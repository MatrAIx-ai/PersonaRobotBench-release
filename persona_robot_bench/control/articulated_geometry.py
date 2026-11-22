"""Measured envelopes for collision avoidance around hinged task objects.

These bounds guide the assisted controller only. They do not change a native
body, joint, contact, goal, or score. A root-frame box encloses the actual link
corners, including a panel that has moved away from its authored flat pose.
"""
from collections.abc import Mapping

import numpy as np


def measured_articulated_box(env, name, matrix, margin=0.0):
    """Return ``(world_center, root_rotation, half_size)`` or ``None``.

    Non-articulated objects and adapters without measured corner support keep
    their existing authored bounds. Native generic garments require measured
    corners. Present but invalid native geometry always raises; it must never
    silently become a flat box or a repaired pose.
    """
    cfg = env.task.config["objects"][name]
    if not cfg.get("fold_joints"):
        return None
    native = getattr(env.task, "native", None)
    required = (getattr(env.backend, "physics", False)
                and name in getattr(native, "GENERIC_FOLD_OBJECTS", ()))
    state_reader = getattr(env.backend, "object_state", None)
    if not callable(state_reader):
        if required:
            raise ValueError(f"Missing measured articulated geometry for {name!r}")
        return None
    state = state_reader()
    if not isinstance(state, Mapping) or not isinstance(state.get(name), Mapping):
        raise ValueError(f"Invalid measured articulated state for {name!r}")
    pose = state[name]
    if "world_corners" not in pose:
        if required:
            raise ValueError(f"Missing measured articulated geometry for {name!r}")
        return None
    try:
        points = np.asarray(pose["world_corners"])
        root = np.asarray(matrix)
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 8
                or points.dtype.kind not in "iuf" or not np.isfinite(points).all()
                or root.shape != (4, 4) or root.dtype.kind not in "iuf"
                or not np.isfinite(root).all()
                or not np.allclose(root[3], [0, 0, 0, 1], atol=1e-10)
                or not np.isfinite(margin) or margin < 0):
            raise ValueError
        # Native poses are floating point. Convert validated numeric inputs
        # before arithmetic so integer fixtures cannot wrap during transforms.
        with np.errstate(over="raise", invalid="raise"):
            points = points.astype(np.float64, copy=False)
            root = root.astype(np.float64, copy=False)
        if not np.isfinite(points).all() or not np.isfinite(root).all():
            raise ValueError
        rotation = root[:3, :3]
        if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6)):
            raise ValueError
        with np.errstate(over="raise", invalid="raise"):
            local = (points - root[:3, 3]) @ rotation
            low, high = local.min(axis=0), local.max(axis=0)
            if np.any(high - low <= 1e-10):
                raise ValueError
            center = root[:3, 3] + rotation @ ((low + high) / 2)
            half = (high - low) / 2 + float(margin)
            if not np.isfinite(center).all() or not np.isfinite(half).all():
                raise ValueError
    except (TypeError, ValueError, OverflowError, FloatingPointError) as exc:
        raise ValueError(f"Invalid measured articulated geometry for {name!r}") from exc
    return center, rotation, half


def measured_articulated_obstacles(env):
    """Current measured boxes of articulated objects outside either hand.

    Rigid objects keep their original collision path; held objects must not
    obstruct the arm carrying them. No authored-flat fallback is introduced.
    """
    held = {name for name, _ in env.held.values()}
    boxes = []
    for name, cfg in env.task.config["objects"].items():
        if name in held or not cfg.get("fold_joints"):
            continue
        box = measured_articulated_box(env, name, env.backend.object_matrix(name))
        if box is not None:
            boxes.append(box)
    return boxes


def box_penetration(points, boxes):
    """Deepest sampled penetration into conservative measured boxes, in metres."""
    if not boxes:
        return 0.0
    points = np.asarray(points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all()):
        raise ValueError("Invalid arm collision samples")
    return max(0.0, *(float(np.max(np.min(half - np.abs((points - center) @ rotation), axis=1)))
                       for center, rotation, half in boxes))
