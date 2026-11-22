"""Which pick and place targets can the G1 reach from a collision-free in-room stance?

Grasp centres are tried the way the expert grasps: first a flat hand hovering just above
the object's top (palm down), then top-down and side grasps. Fixtures are checked at their
handle. A target nothing reaches needs a scene change (or a different expert strategy).

    python -m persona_robot_bench reachability [--task glass] [--out reach.json]
"""
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .kinematics import quat_to_matrix

PALM_DOWN_HOVER_M = 0.025


def grasp_targets(task, name, pose):
    """(grasp kind, grasp centre) options for an object at `pose`, the expert's order."""
    cfg = task.config["objects"][name]
    r = quat_to_matrix(pose["orientation_wxyz"])
    centre = np.asarray(pose["position"], float) + r @ np.asarray(cfg.get("bounds_offset", [0, 0, 0]), float)
    height = float(np.abs(r[2]) @ np.asarray(cfg["size"], float))
    top = centre + [0, 0, height / 2]
    options = [("palm_down", top + [0, 0, PALM_DOWN_HOVER_M]), ("top_down", top + [0, 0, 0.03])]
    if height >= 0.06:
        options.append(("forward", centre))
    return options


def _reach(key, options, exempt=None):
    """`options`: (grasp kind, target) or (label, target, hand rotation, side)."""
    from .control.stations import plan_station
    for option in options:
        kind, target = option[:2]
        if len(option) == 4:
            station = plan_station(key, [float(v) for v in target], sides=(option[3],), rotation=option[2],
                                   exempt=exempt)
        else:
            station = plan_station(key, [float(v) for v in target], kinds=(kind,), exempt=exempt)
        if station is not None:  # a handle option without a grasp kind takes any hand orientation
            return {"grasp": kind or "free", "target": np.round(target, 3).tolist(),
                    **{k: round(v, 3) if isinstance(v, float) else v for k, v in station.items()
                       if k not in ("q", "grasp")}}
    return {"grasp": None, "target": np.round(options[0][1], 3).tolist()}


def check_task(key):
    from .task_api import load_task
    task = load_task(key)
    rows = {}
    start = task.initial_state()
    for name in task.movable_objects():
        targets = {"pick": start[name]}
        for persona in task.persona_ids():
            goal = task.reference_state(persona)[name]
            if math.dist(goal["position"], start[name]["position"]) > 0.01:
                targets[f"place_{persona}"] = goal
        for kind, pose in targets.items():
            rows[f"{name}:{kind}"] = _reach(key, grasp_targets(task, name, pose))
    for fixture, model in task.fixtures.items():
        rows[f"{fixture}:handle"] = _reach(key, *handle_targets(key, model))
    return key, rows


def handle_targets(key, model):
    """The grasps `operate` tries on a fixture handle (as seen from the room's front, -Y),
    and the point whose housing is exempt from the arm check."""
    from .control.stations import hand_rotation, penetration
    surface, normal = model.handle(model.authored)
    point = surface + PALM_DOWN_HOVER_M * normal
    if not model.small:
        if normal[1] > 0:
            normal = -normal
        point = surface + PALM_DOWN_HOVER_M * normal
        heading = math.atan2(-normal[1], -normal[0])
        options = [("palm_facing", point, hand_rotation("palm_facing", heading, s), s) for s in ("left", "right")]
        return options + [(k, point) for k in (None, "forward", "top_down")], surface
    if penetration(key, [surface + [0, 0, 0.03]])[0] == 0:
        return [("palm_down", point)], surface
    lo, hi = model.box(model.authored)  # covered knob: flat hand beside it, facing the room's front
    centre, radius = (lo + hi) / 2, float(np.max(hi[:2] - lo[:2])) / 2
    options = []
    for angle in np.radians([-90, -60, -120, -30, -150]):
        u = np.array([math.cos(angle), math.sin(angle)])
        side_point = np.array([*(centre[:2] + u * (radius + 0.049)), hi[2] + 0.005])
        for heading in (angle + math.pi / 2, angle - math.pi / 2):
            options += [("side_grip", side_point, hand_rotation("palm_down", heading, s), s) for s in ("left", "right")]
    return options, None


def check(keys, workers=None):
    workers = workers or int(os.environ.get("PRB_WORKERS", 0)) or os.cpu_count()
    with ProcessPoolExecutor(min(workers, len(keys))) as pool:
        return dict(pool.map(check_task, keys))
