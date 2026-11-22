"""How faithfully a physics rollout followed its commands (per episode).

Joint tracking compares recorded joint positions with the commanded targets
for each joint group; the backend adds base-pose error (assisted locomotion)
and held-object drift (assisted grasp). These numbers qualify a result: an
episode whose arm tracked its targets poorly or whose base was pushed away
was not executed the way the controller planned it.
"""
import math
from numbers import Real
import numpy as np

from .control import g1, stations
from .kinematics import pose_matrix

GROUPS = {"waist": g1.WAIST, "left_arm": g1.ARM["left"], "right_arm": g1.ARM["right"],
          "legs": g1.LEG["left"] + g1.LEG["right"], "hands": g1.HAND["left"] + g1.HAND["right"]}
TRACKING_LIMIT_RAD = 0.10   # arm/waist p95 error above this means the motion was obstructed or saturated
BASE_LIMIT_M = 0.01
HELD_LIMIT_M = 0.01
PENETRATION_LIMIT_M = 0.02  # arm/hand inside furniture: blocked in physics, invisible kinematically
SCORING_VERSION = "2-successful-complete-place-goal"


def tracking(episode):
    q, target = episode.get("robot/joint_positions"), episode.get("robot/joint_targets")
    if q is None or target is None:
        return {}
    names = episode.meta["joint_names"]
    out = {}
    for group, joints in GROUPS.items():
        idx = [names.index(j) for j in joints if j in names]
        if not idx:
            continue
        err = np.abs(q[:, idx] - target[:, idx])
        err = err[~np.isnan(err)]
        if err.size:
            out[group] = {"max_rad": float(err.max()), "p95_rad": float(np.percentile(err, 95))}
    return out


def furniture_penetration(episode, every=3):
    """Deepest intrusion of the arm and hand collision geometry into static furniture."""
    q, base = episode.get("robot/joint_positions"), episode.get("robot/base_pose")
    task = episode.meta.get("task")
    if q is None or base is None or task is None:
        return None
    names = episode.meta["joint_names"]
    worst, where, when = 0.0, None, None
    for k in range(0, len(q), every):
        points = g1.collision_points(dict(zip(names, q[k])), pose_matrix(base[k, :3], base[k, 3:]))
        depth, box = stations.penetration(task, np.vstack(list(points.values())))
        if depth > worst:
            worst, where, when = depth, box, float(episode.time[k])
    return {"max_m": worst, "collider": where, "time_s": when}


def held_intervals(episode):
    """(start, end, object) for every assisted grasp, from the attach/detach events."""
    out, open_ = [], {}
    for e in episode.events:
        if e.get("kind") == "attach":
            open_[e["object"]] = e["time"]
        elif e.get("kind") == "detach" and e.get("object") in open_:
            out.append((open_.pop(e["object"]), e["time"], e["object"]))
    end = float(episode.time[-1]) if len(episode.time) else 0.0
    return out + [(t, end, name) for name, t in open_.items()]


def held_object_penetration(episode, every=3):
    """Deepest intrusion of a carried object's box into static furniture. The arm check
    misses a glass pushed through a shelf; physics does not. Overlap the object has at its
    place goal (a mug set into the receiver's palm, a bottle in its rack slot) belongs to the
    goal, not to the motion, so it is subtracted per collider, as the planner does."""
    task = episode.meta.get("task")
    intervals = held_intervals(episode)
    if task is None or not intervals:
        return {"max_m": 0.0, "object": None, "collider": None, "time_s": None} if task else None
    import json
    from .registry import resolve
    objects = json.loads((resolve(task).root / "config" / "task.json").read_text())["objects"]
    boxes = stations.obstacles(task)
    if not boxes:
        return {"max_m": 0.0, "object": None, "collider": None, "time_s": None}
    t = episode.time
    worst = {"max_m": 0.0, "object": None, "collider": None, "time_s": None}
    for start, end, name in intervals:
        if f"objects/{name}/pose" not in episode.arrays or name not in objects:
            continue
        cfg = objects[name]
        half = np.asarray(cfg["size"], float) / 2
        offset = np.asarray(cfg.get("bounds_offset", [0, 0, 0]), float)
        pose = episode.arrays[f"objects/{name}/pose"]

        def overlap(position, orientation_wxyz):
            m = pose_matrix(position, orientation_wxyz)
            return stations.box_overlap(task, m[:3, 3] + m[:3, :3] @ offset, m[:3, :3], half)

        goal = _place_goal(episode, name, end)
        at_goal = overlap(goal["position"], goal["orientation_wxyz"]) if goal else 0.0
        # Skip the first and last 0.2 s: the object rests on (or in) its support there.
        frames = np.flatnonzero((t >= start + 0.2) & (t <= end - 0.2))[::every]
        for k in frames:
            depth = np.clip(overlap(pose[k, :3], pose[k, 3:7]) - at_goal, 0.0, None)
            j = int(np.argmax(depth))
            if depth[j] > worst["max_m"]:
                worst = {"max_m": float(depth[j]), "object": name, "collider": boxes[j]["path"], "time_s": float(t[k])}
    return worst


def _finite_number(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _complete_place_pose(action):
    for key, size in (("position", 3), ("orientation_wxyz", 4)):
        value = action.get(key)
        if (not isinstance(value, (list, tuple, np.ndarray))
                or (isinstance(value, np.ndarray) and value.ndim != 1) or len(value) != size
                or any(not _finite_number(v) for v in value)):
            return False
    norm_squared = sum(float(v) * float(v) for v in action["orientation_wxyz"])
    return _finite_number(norm_squared) and norm_squared > 0


def _place_goal(episode, name, released_at):
    """Only a successful, complete place command can exempt release-goal overlap.

    This scoring-version change rejects failed/incomplete commands without
    synthesizing a pose or changing collision calculations, sampling or thresholds.
    Invalid events remain in the original recording for diagnosis.
    """
    for e in episode.events:
        action, result, timestamp = e.get("action"), e.get("result"), e.get("time")
        if (e.get("kind") == "skill" and isinstance(action, dict) and isinstance(result, dict)
                and action.get("skill") == "place" and action.get("object") == name and result.get("status") == "ok"
                and _finite_number(timestamp) and timestamp >= released_at - 1e-6
                and _complete_place_pose(action)):
            return action
    return None


def physics_report(episode):
    report = {"joint_tracking": tracking(episode), "furniture_penetration": furniture_penetration(episode),
              "held_object_penetration": held_object_penetration(episode)}
    backend = episode.meta.get("backend_diagnostics") or {}
    report.update(backend)
    report["scoring_version"] = SCORING_VERSION
    checks = {}
    for group in ("waist", "left_arm", "right_arm"):
        if group in report["joint_tracking"]:
            checks[f"{group}_tracked"] = report["joint_tracking"][group]["p95_rad"] <= TRACKING_LIMIT_RAD
    if report["furniture_penetration"] is not None:
        checks["arm_clear_of_furniture"] = report["furniture_penetration"]["max_m"] <= PENETRATION_LIMIT_M
    if report["held_object_penetration"] is not None:
        checks["held_object_clear_of_furniture"] = report["held_object_penetration"]["max_m"] <= PENETRATION_LIMIT_M
    if "base_position_error_m" in backend:
        checks["base_followed"] = backend["base_position_error_m"]["p95"] <= BASE_LIMIT_M
    if "held_drift_m" in backend:
        checks["held_objects_followed"] = backend["held_drift_m"]["p95"] <= HELD_LIMIT_M
    report["checks"] = checks
    report["faithful"] = all(checks.values()) if checks else None
    return report
