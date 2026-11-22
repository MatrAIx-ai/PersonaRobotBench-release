"""Where the robot should stand to reach a point: collision-free base stations.

The base is moved kinematically (assisted locomotion: no balance controller).
A station is a pelvis pose (x, y, yaw, height) whose body footprint clears
every static collider of the scene and from which an arm's grasp center can
reach the target with inverse kinematics.
"""
import functools
import json
import math
from pathlib import Path

import numpy as np

from ..kinematics import pose_matrix, solve_ik
from . import g1
from .planning_scope import rear_approach_enabled

OBSTACLES_PATH = Path(__file__).resolve().parent.parent / "data" / "scene_obstacles.json"
MARGIN_M = 0.03


def extract_obstacles(scene_path, exclude=("/World/Robot", "/World/Objects", "/World/Floor"), moving=(), include=()):
    """Axis-aligned world boxes of every static collider (needs pxr).

    `moving` lists prim paths of fixture links (doors, drawers, knobs, lids);
    their pose changes during a task, so they are not static obstacles.
    `include` lists prim paths under an excluded root that stand still for the whole task
    (a person who stays where they stand): their colliders are obstacles like the furniture's.
    """
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(scene_path))
    # Collider meshes are often invisible guides, so every purpose counts.
    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide]
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, useExtentsHint=False)
    boxes = []
    xforms = UsdGeom.XformCache()
    moving = tuple(moving)
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if path.startswith(exclude) and not any(path == p or path.startswith(p + "/") for p in include):
            continue
        if any(path == m or path.startswith(m + "/") for m in moving):
            continue
        approximation = prim.GetAttribute("physics:approximation").Get() if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else None
        if prim.IsA(UsdGeom.Mesh) and approximation in (None, "none"):
            # Triangle-mesh colliders are hollow (e.g. an open suitcase): one thin box per face.
            mesh = UsdGeom.Mesh(prim)
            world = xforms.GetLocalToWorldTransform(prim)
            points = [world.Transform(v) for v in mesh.GetPointsAttr().Get()]
            start = 0
            for k, count in enumerate(mesh.GetFaceVertexCountsAttr().Get()):
                face = [points[i] for i in mesh.GetFaceVertexIndicesAttr().Get()[start:start + count]]
                start += count
                boxes.append({"path": f"{path}#face{k}",
                              "min": [round(min(v[i] for v in face) - 0.005, 4) for i in range(3)],
                              "max": [round(max(v[i] for v in face) + 0.005, 4) for i in range(3)]})
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            raise ValueError(f"{scene_path}: collider {path} has no bounds")
        boxes.append({"path": path, "min": [round(v, 4) for v in box.GetMin()],
                      "max": [round(v, 4) for v in box.GetMax()]})
    return boxes


@functools.lru_cache(maxsize=None)
def obstacles(task_key):
    return json.loads(OBSTACLES_PATH.read_text())[task_key]


def write_obstacles(task_keys):
    """Re-extract the static colliders of these tasks' robot scenes into the obstacle file."""
    from ..task_api import scene_path
    from ..registry import resolve
    data = json.loads(OBSTACLES_PATH.read_text()) if OBSTACLES_PATH.exists() else {}
    for key in task_keys:
        entry = resolve(key)
        config = json.loads((entry.root / "config" / "task.json").read_text())
        moving = [f["link_path"] for f in config.get("fixtures", {}).values()]
        moving += _passive_caps(entry)
        moving += config.get("dynamic_body_paths", [])
        data[entry.key] = extract_obstacles(scene_path(entry, config), moving=moving,
                                            include=stance_limits(entry.key).get("static_participants", ()))
    data.pop("source", None)
    ordered = {"source": "static colliders of each task's scenes/<scene>_g1.usda (fixture links excluded); "
                         "regenerate with `python -m persona_robot_bench obstacles`"}
    ordered |= dict(sorted(data.items(), key=lambda kv: resolve(kv[0]).number))
    OBSTACLES_PATH.write_text(json.dumps(ordered, indent=0) + "\n")
    obstacles.cache_clear()
    return {k: len(v) for k, v in ordered.items() if k != "source"}


def _passive_caps(entry):
    """Bodies a benchmark adapter records as passive caps (buttons, sliders, platens): they move on
    their own joints when the robot pushes them, so, like fixture links, they are not obstacles."""
    if not (entry.root / "benchmark_adapter.py").exists():
        return []
    from ..task_api import _load_module
    objects = _load_module(entry).CONFIG.get("objects", {})
    return [cfg["prim_path"] for cfg in objects.values() if str(cfg.get("kind", "")).startswith("passive_")]


@functools.lru_cache(maxsize=None)
def stance_limits(task_key):
    from ..task_api import load_task
    return load_task(task_key).spec.get("stance", {})


def base_matrix(x, y, yaw, z=g1.STANDING_PELVIS_Z, pitch=0.0):
    """Pelvis pose: heading `yaw`, then a forward hip-hinge lean of `pitch` radians."""
    cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return pose_matrix([x, y, z], [cy * cp, -sy * sp, cy * sp, sy * cp])


def keep_out_gap(x, y, zone):
    """Distance (m) from the floor point (x, y) to a stance spec's `keep_out` zone, 0 inside it: the sector of a
    disc {"center_xy", "radius_m", "from_deg", "to_deg"} (angles counter-clockwise from +x), such as the floor a
    door sweeps between its closed and fully open positions."""
    v = np.array([x, y], float) - np.asarray(zone["center_xy"], float)
    r, radius = float(np.hypot(*v)), float(zone["radius_m"])
    a0, a1 = math.radians(zone["from_deg"]), math.radians(zone["to_deg"])
    if (math.atan2(v[1], v[0]) - a0) % (2 * math.pi) <= (a1 - a0) % (2 * math.pi):
        return max(0.0, r - radius)
    gaps = []
    for a in (a0, a1):  # outside its angles: the nearer straight edge
        edge = np.array([math.cos(a), math.sin(a)])
        gaps.append(float(np.hypot(*(v - min(max(float(v @ edge), 0.0), radius) * edge))))
    return min(gaps)


def footprint_clear(task_key, x, y, pelvis_z=g1.STANDING_PELVIS_Z, extra=()):
    """True if the robot body around (x, y) clears all static colliders, stays in the room and keeps out of the
    spec's `keep_out` zones (a door's swing: the panel is a fixture link, not a static collider)."""
    limits = stance_limits(task_key)
    if not rear_approach_enabled(task_key) and y > limits.get("max_y", float("inf")):
        return False
    body = max(radius for _, _, radius in g1.FOOTPRINT) + MARGIN_M
    if any(keep_out_gap(x, y, zone) < body for zone in limits.get("keep_out", ())):
        return False
    for box in list(obstacles(task_key)) + list(extra):
        low, high = box["min"], box["max"]
        for z0, z1, radius in g1.FOOTPRINT:
            if high[2] < pelvis_z + z0 or low[2] > pelvis_z + z1:
                continue
            dx = max(low[0] - x, 0.0, x - high[0])
            dy = max(low[1] - y, 0.0, y - high[1])
            if math.hypot(dx, dy) < radius + MARGIN_M:
                return False
    return True


def _box_array(task_key):
    boxes = obstacles(task_key)
    return np.array([b["min"] for b in boxes]), np.array([b["max"] for b in boxes])


def _obstacles_and_arrays(task_key, extra=()):
    if not extra:
        lo, hi = _box_array(task_key)
        return obstacles(task_key), lo, hi
    boxes = list(obstacles(task_key)) + list(extra)
    if not boxes:
        return boxes, np.zeros((0, 3)), np.zeros((0, 3))
    return boxes, np.array([b["min"] for b in boxes], float), np.array([b["max"] for b in boxes], float)


def penetration(task_key, points, margin=0.0, skip=None, extra=()):
    """Deepest intrusion (m) of any point into a static collider (plus `extra` boxes) grown by `margin`,
    and that collider. `skip` is a boolean mask of colliders to ignore."""
    boxes, lo, hi = _obstacles_and_arrays(task_key, extra)
    if not len(lo):
        return 0.0, None
    p = np.asarray(points, float)[:, None, :]
    depth = np.minimum(p - (lo - margin), (hi + margin) - p).min(axis=2)
    if skip is not None:
        depth[:, skip] = -1.0
    i, j = np.unravel_index(np.argmax(depth), depth.shape)
    return max(0.0, float(depth[i, j])), (boxes[j]["path"] if depth[i, j] > 0 else None)


def box_overlap(task_key, center, rotation, half, extra=()):
    """Overlap depth (m) of an oriented box with each static collider (plus `extra` boxes; 0 where apart).
    Exact for rotations about Z, where the face axes separate the boxes; conservative otherwise."""
    _, lo, hi = _obstacles_and_arrays(task_key, extra)
    if not len(lo):
        return np.zeros(0)
    axes = np.vstack([np.eye(3), np.asarray(rotation, float).T])
    r_obj = np.abs(axes @ rotation) @ np.asarray(half, float)
    r_box = ((hi - lo) / 2) @ np.abs(axes).T
    gap = np.abs((np.asarray(center, float) - (lo + hi) / 2) @ axes.T)
    return np.clip((r_obj + r_box - gap).min(axis=1), 0.0, None)


ARM_MARGIN_M = 0.01
HAND_CONTACT_M = 0.015  # fingers may press onto the surface an object rests on


def arm_clear(task_key, q, base, side, margin=ARM_MARGIN_M, exempt=None, extra=()):
    """The arm (sampled collision geometry) stays `margin` away from static colliders (plus `extra` boxes);
    the hand may touch a surface but not sink into it. Colliders containing the
    `exempt` point (the housing of a knob or handle being grasped) are ignored."""
    points = g1.collision_points(q, base, (side,))[side]
    hand = np.array(["hand" in link for link in g1.sample_links(side)])
    skip = _containing(task_key, exempt, extra=extra) if exempt is not None else None
    return (penetration(task_key, points[~hand], margin, skip, extra=extra)[0] == 0.0
            and penetration(task_key, points[hand], 0.0, skip, extra=extra)[0] <= HAND_CONTACT_M)


def free_fold(task_key, q, base, side):
    """The first of the arm's fold postures that is clear of furniture at this stance (or at
    every stance of a list: the start, middle and end of a walk), or None."""
    bases = base if isinstance(base, (list, tuple)) else [base]
    for fold in g1.FOLDS[side]:
        if all(arm_clear(task_key, {**q, **fold}, b, side) for b in bases):
            return fold
    return None


def _containing(task_key, point, margin=0.015, extra=()):
    _, lo, hi = _obstacles_and_arrays(task_key, extra)
    p = np.asarray(point, float)
    return np.all((p >= lo - margin) & (p <= hi + margin), axis=1)


def hand_rotation(kind, heading, side="left"):
    """Palm orientation for a grasp: fingers along palm +X, finger stack along palm +Z,
    the grasp centre on the thumb side (palm -Y for the left hand, +Y for the right).

    forward    fingers point horizontally along `heading` (side grasp)
    top_down   fingers point down, finger stack along `heading`
    palm_down  flat hand, fingers along `heading`, grasp centre below the palm (thin objects, knobs)
    palm_facing  palm toward `heading`, fingers down, grasp centre in front of the palm (handles)
    """
    d = np.array([math.cos(heading), math.sin(heading), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    if kind == "forward":
        x, z = d, up
    elif kind == "top_down":
        x, z = -up, d
    elif kind == "palm_down":
        x, y = d, (up if side == "left" else -up)
        return np.column_stack([x, y, np.cross(x, y)])
    elif kind == "palm_facing":
        x, y = -up, (-d if side == "left" else d)
        return np.column_stack([x, y, np.cross(x, y)])
    else:
        raise ValueError(kind)
    return np.column_stack([x, np.cross(z, x), z])


GRASP_KINDS = (None, "top_down", "forward")
ROTATION_TOLERANCE_RAD = 0.35


def reach(target, base, side, rotation=None, q_init=None, iterations=120):
    """IK for one arm plus waist; returns (q, position error, rotation error)."""
    tip = g1.PALM[side]
    goal = {"position": target, "offset": g1.TCP_OFFSET[side]}
    if rotation is not None:
        goal["rotation"] = rotation
    q, info = solve_ik(g1.model(), {tip: goal}, q_init or g1.HOME, g1.WAIST + g1.ARM[side],
                       base=base, posture=g1.HOME, iterations=iterations,
                       posture_weight=g1.POSTURE_WEIGHTS)
    return q, info[tip]["position_error_m"], info[tip].get("rotation_error_rad", 0.0)


def plan_station(task_key, target, sides=("left", "right"), heights=(0.79, 0.72, 0.65, 0.58),
                 pitches_deg=(0, 15, 25), radii=np.arange(0.25, 0.85, 0.05), angle_step_deg=10,
                 prefer_xy=None, tolerance=0.01, check_arm=True, rotation=None, kinds=GRASP_KINDS,
                 max_attempts=400, exempt=None, check_free=True, accept=None, accept_limit=6):
    """Closest collision-free station that reaches `target`; None if unreachable.

    Candidates are ranked by distance to the target, then by how much the robot
    must crouch or lean, then by travel from `prefer_xy`. With `rotation`, the
    palm must reach that orientation; otherwise free, top-down and forward
    grasps are tried. With `check_free`, the other (empty) arm must have a fold
    posture that stays out of furniture at the stance. `accept(station)` can veto
    stances (at most `accept_limit` are offered before giving up).
    """
    target = np.asarray(target, dtype=float)
    candidates = []
    for z in heights:
        for r in radii:
            for a in np.radians(np.arange(0, 360, angle_step_deg)):
                x, y = target[0] - r * math.cos(a), target[1] - r * math.sin(a)
                if not footprint_clear(task_key, x, y, z):
                    continue
                travel = math.dist((x, y), prefer_xy) if prefer_xy is not None else 0.0
                for pitch in pitches_deg:
                    cost = round(r, 3) + 0.5 * (g1.STANDING_PELVIS_Z - z) + 0.004 * pitch + 0.1 * travel
                    candidates.append((cost, x, y, a, z, math.radians(pitch)))
    attempts, rejected = 0, []
    for _, x, y, yaw, z, pitch in sorted(candidates):
        # A vetoed stance's neighbours fail the same way: look elsewhere (another side of the furniture).
        if any(math.hypot(x - rx, y - ry) < 0.15 and abs((yaw - ryaw + math.pi) % (2 * math.pi) - math.pi) < 0.5
               for rx, ry, ryaw in rejected):
            continue
        base = base_matrix(x, y, yaw, z, pitch)
        for side in sorted(sides, key=lambda s: _side_cost(base, target, s)):
            # Cheap position-only screen before the full orientation-constrained solves.
            if reach(target, base, side, iterations=25)[1] > 0.05:
                continue
            attempts += 1
            if attempts > max_attempts:
                return None
            for kind in (("given",) if rotation is not None else kinds):
                wanted = rotation if kind == "given" else None if kind is None else hand_rotation(kind, yaw, side)
                q, error, rot_error = reach(target, base, side, wanted)
                if kind in ("palm_down", "palm_facing"):
                    q = {**q, **{j: v for j, v in g1.THUMB_TUCK.items() if j.startswith(side)}}
                other = "right" if side == "left" else "left"
                if (error < tolerance and rot_error < ROTATION_TOLERANCE_RAD
                        and (not check_arm or arm_clear(task_key, q, base, side, exempt=exempt))
                        and (not check_arm or not check_free or free_fold(task_key, q, base, other) is not None)
                        and _walkable(task_key, prefer_xy, (x, y), z)):
                    found = {"x": float(x), "y": float(y), "yaw": float(yaw), "pelvis_z": float(z),
                             "pitch": float(pitch), "side": side, "grasp": kind,
                             "q": {k: float(v) for k, v in q.items()}, "error_m": float(error)}
                    if accept is None or accept(found):
                        return found
                    rejected.append((x, y, yaw))
                    accept_limit -= 1
                    if accept_limit <= 0:
                        return None
    return None


@functools.lru_cache(maxsize=4096)
def _walkable_cached(task_key, start, goal, pelvis_z):
    from .motion import plan_base_path
    return plan_base_path(task_key, start, goal, pelvis_z) is not None


def _walkable(task_key, start, goal, pelvis_z):
    """A stance only counts if the robot can walk there from where it stands."""
    if start is None:
        return True
    r = lambda p: (round(float(p[0]), 2), round(float(p[1]), 2))
    return _walkable_cached(task_key, r(start), r(goal), round(float(pelvis_z), 2))


def _side_cost(base, target, side):
    """Prefer the arm on the side of the target."""
    local = np.linalg.inv(base) @ np.append(target, 1.0)
    return -local[1] if side == "left" else local[1]
