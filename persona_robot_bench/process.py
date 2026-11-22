"""Trajectory-level ("how it was done") checks and metrics for a recorded episode.

Everything is computed from recorded object poses (and palm poses when present),
so it applies to any action interface: joint targets, IK, skills or teleop.

Persona process preferences come from the task's `config/benchmark.json`:

  pace                       "careful" | "brisk"
  object_order               [[group 1 objects], [group 2], ...] placed in this order
  carry_keep_out             {object: [static objects it must not be carried over]}
  max_carry_tilt_deg         {object: degrees}
  approach                   {object: "from_above" | "from_robot" | "from_left" | "from_right"}
  near_target_max_speed_mps  {object: {"radius_m": r, "max_speed_mps": v}}
"""
import math

import numpy as np

PACE = {"careful": {"max_p95_speed_mps": 0.30}, "brisk": {"min_p75_speed_mps": 0.40}}
MOVE_TOLERANCE_M = 0.02
SETTLE_TOLERANCE_M = 0.01
MOVING_SPEED_MPS = 0.02
DROP_SPEED_MPS = 1.0
HOLD_RADIUS_M = 0.15
HOLD_GAP_RATE_MPS = 0.5
APPROACH_PATH_M = 0.10


def _speeds(t, p):
    if len(t) < 3:
        return np.zeros(len(t))
    v = np.zeros(len(t))
    dt = t[2:] - t[:-2]
    v[1:-1] = np.linalg.norm(p[2:] - p[:-2], axis=1) / np.maximum(dt, 1e-9)
    v[0], v[-1] = v[1], v[-2]
    return v


def _held(t, p, hold, hands):
    """Samples where a closed hand carries the object rigidly: the palm is within HOLD_RADIUS_M and the
    palm-object distance is not changing faster than HOLD_GAP_RATE_MPS. A slip opens the gap, so it is not held."""
    held = np.zeros(len(t), dtype=bool)
    if hold is None or len(t) < 3:
        return held
    for i, palm in hands:
        if palm is None:
            continue
        gap = np.linalg.norm(palm[:, :3] - p, axis=1)
        held |= (hold[:, i] > 0.5) & (gap <= HOLD_RADIUS_M) & (np.abs(np.gradient(gap, t)) <= HOLD_GAP_RATE_MPS)
    return held


def _z_axis(q):
    w, x, y, z = (q[:, i] for i in range(4))
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.stack([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)], axis=1)


def object_motion(t, p, q):
    """Movement summary of one object; indices refer to recorded samples."""
    disp = np.linalg.norm(p - p[0], axis=1)
    speed = _speeds(t, p)
    info = {"moved": bool(disp.max(initial=0.0) > MOVE_TOLERANCE_M), "max_displacement_m": float(disp.max(initial=0.0)),
            "path_length_m": float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0}
    if not info["moved"]:
        return info | {"start": None, "placed": None, "transit": slice(0, 0), "speed": speed}
    start = int(np.argmax(disp > MOVE_TOLERANCE_M))
    while start > 0 and speed[start - 1] > MOVING_SPEED_MPS:
        start -= 1
    away = np.nonzero(np.linalg.norm(p - p[-1], axis=1) > SETTLE_TOLERANCE_M)[0]
    placed = int(away[-1] + 1) if len(away) else 0
    placed = min(max(placed, start + 1), len(t) - 1)
    # Separate pick-ups of the same object (re-grasps or adjustments).
    moving = speed > MOVING_SPEED_MPS
    segments = int(np.sum(moving[1:] & ~moving[:-1]) + (1 if moving[0] else 0))
    tilt = np.degrees(np.arccos(np.clip(np.sum(_z_axis(q) * _z_axis(q[:1]), axis=1), -1, 1)))
    transit = slice(start, placed + 1)
    return info | {"start": start, "placed": placed, "placed_time_s": float(t[placed] - t[0]),
                   "transit": transit, "speed": speed, "motion_segments": segments,
                   "max_transit_tilt_deg": float(tilt[transit].max(initial=0.0))}


def _aabb(task, name, pose_row):
    cfg = task.config["objects"][name]
    half = np.asarray(cfg["size"], dtype=float) / 2
    center = np.asarray(pose_row[:3], dtype=float)
    return center - half, center + half


def _approach_direction(t, p, motion, robot_xy):
    placed = motion["placed"]
    end = p[placed]
    i = placed
    while i > motion["start"] and np.linalg.norm(end - p[i]) < APPROACH_PATH_M:
        i -= 1
    d = end - p[i]
    norm = float(np.linalg.norm(d))
    if norm < 1e-3:
        return None
    if -d[2] > 0.7 * norm:
        return "from_above"
    if d[2] > 0.7 * norm:
        return "from_below"
    horizontal = d[:2] / (np.linalg.norm(d[:2]) or 1.0)
    outward = end[:2] - np.asarray(robot_xy, dtype=float)
    outward /= np.linalg.norm(outward) or 1.0
    if float(horizontal @ outward) > 0.7:
        return "from_robot"
    if float(horizontal @ outward) < -0.7:
        return "toward_robot"
    return "from_left" if horizontal[0] > 0 else "from_right"


def kendall_tau(expected_rank, observed_time):
    """Rank agreement over pairs from different groups; 1 is perfect order."""
    pairs = concordant = 0
    names = list(expected_rank)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if expected_rank[a] == expected_rank[b]:
                continue
            pairs += 1
            same = (expected_rank[a] < expected_rank[b]) == (observed_time[a] < observed_time[b])
            concordant += same
    return None if not pairs else 2 * concordant / pairs - 1


def evaluate_process(task, episode, persona):
    """Process checks for one persona; each check is tagged validity or preference."""
    t = episode.time
    validity_spec = task.spec.get("process", {}).get("validity", {})
    prefs = task.process_preferences(persona).get("preferences", {})
    poses = {n: episode.object_pose(n) for n in task.object_names}
    motion = {n: object_motion(t, *poses[n]) for n in task.object_names}
    checks, tags, metrics, details = {}, {}, {}, {}

    def add(name, value, tag, detail=None):
        checks[name], tags[name] = value, tag
        if detail is not None:
            details[name] = detail

    # Validity: persona-independent safety and side effects.
    if validity_spec.get("no_drops", True):
        worst = {}
        hold = episode.get("robot/hold")
        hands = [(i, episode.get(k)) for i, k in enumerate(("robot/left_palm_pose", "robot/right_palm_pose"))]
        for name in task.movable_objects():
            p = poses[name][0]
            vz = np.gradient(p[:, 2], t) if len(t) > 2 else np.zeros(len(t))
            worst[name] = float(vz[~_held(t, p, hold, hands)].min(initial=0.0))
        add("no_drops", all(v > -DROP_SPEED_MPS for v in worst.values()), "validity",
            {"min_vertical_speed_mps": worst})
    # A declared tool (e.g. a mallet) has to travel to do the task, so its motion is intentional.
    tools = set(validity_spec.get("tool_objects", []))
    if not tools <= set(task.object_names):
        raise ValueError(f"unknown tool_objects: {sorted(tools - set(task.object_names))}")
    movers = set(task.goal_movers(persona)) | tools
    # The package's scripted participants (e.g. a receiver's fingers closing on a presented tool) move by the
    # package's own law answering the policy's goal, not by the policy; how their motion ends up stays guarded
    # by the task's own measured checks.
    movers |= {n for n, cfg in task.config.get("objects", {}).items() if cfg.get("scripted_participant")}
    tolerance = validity_spec.get("side_effect_tolerance_m", 0.03)
    disturbed = {n: motion[n]["max_displacement_m"] for n in task.object_names
                 if n not in movers and motion[n]["max_displacement_m"] > tolerance}
    add("no_side_effects", not disturbed, "validity", {"disturbed_m": disturbed})
    for name, limit in validity_spec.get("max_carry_tilt_deg", {}).items():
        add(f"carry_tilt_{name}", motion[name].get("max_transit_tilt_deg", 0.0) <= limit, "validity",
            {"max_tilt_deg": motion[name].get("max_transit_tilt_deg", 0.0), "limit_deg": limit})
    user = task.spec.get("user")
    palms = [episode.get(k) for k in ("robot/left_palm_pose", "robot/right_palm_pose") if episode.get(k) is not None]
    if user and palms:
        points = np.asarray(list(user["points"].values()), dtype=float)
        clearance = min(float(np.nanmin(np.linalg.norm(pp[:, None, :3] - points[None], axis=2))) for pp in palms)
        metrics["min_user_clearance_m"] = clearance
        add("user_clearance", clearance >= user["min_clearance_m"], "validity")

    # Preference: how this user wants it done.
    transit_speeds = np.concatenate([m["speed"][m["transit"]] for m in motion.values() if m["moved"]] or [np.zeros(0)])
    transit_speeds = transit_speeds[transit_speeds > MOVING_SPEED_MPS]
    if len(transit_speeds):
        metrics["transit_speed_p95_mps"] = float(np.percentile(transit_speeds, 95))
        metrics["transit_speed_p75_mps"] = float(np.percentile(transit_speeds, 75))
        metrics["transit_speed_median_mps"] = float(np.median(transit_speeds))
    if "pace" in prefs:
        rule = task.spec.get("process", {}).get("pace", PACE)[prefs["pace"]]
        if not len(transit_speeds):
            ok = False
        elif "max_p95_speed_mps" in rule:
            ok = metrics["transit_speed_p95_mps"] <= rule["max_p95_speed_mps"]
        else:
            ok = metrics["transit_speed_p75_mps"] >= rule["min_p75_speed_mps"]
        add("pace_" + prefs["pace"], bool(ok), "preference", rule)
    if "object_order" in prefs:
        groups = prefs["object_order"]
        rank = {n: k for k, group in enumerate(groups) for n in group}
        placed = {n: motion[n].get("placed_time_s") for n in rank}
        complete = all(motion[n]["moved"] for n in rank)
        tau = kendall_tau(rank, placed) if complete else None
        in_order = complete and all(max(placed[a] for a in groups[k]) < min(placed[b] for b in groups[k + 1])
                                    for k in range(len(groups) - 1))
        metrics["order_kendall_tau"] = tau
        add("object_order", bool(in_order), "preference",
            {"expected": groups, "placed_time_s": placed})
    for name, blockers in prefs.get("carry_keep_out", {}).items():
        m = motion[name]
        p = poses[name][0]
        violations = []
        if m["moved"]:
            for i in range(m["transit"].start, m["transit"].stop):
                for blocker in blockers:
                    pose_row = np.concatenate(poses[blocker], axis=1)[i]
                    low, high = _aabb(task, blocker, pose_row)
                    if low[0] - .02 <= p[i, 0] <= high[0] + .02 and low[1] - .02 <= p[i, 1] <= high[1] + .02:
                        violations.append(blocker)
        add(f"keep_out_{name}", not violations, "preference", {"entered": sorted(set(violations))})
    for name, limit in prefs.get("max_carry_tilt_deg", {}).items():
        add(f"gentle_tilt_{name}", motion[name].get("max_transit_tilt_deg", 0.0) <= limit, "preference",
            {"max_tilt_deg": motion[name].get("max_transit_tilt_deg", 0.0), "limit_deg": limit})
    mount_xy = task.config.get("robot_mount", {}).get("position", [0, -1, 0])[:2]
    base = episode.get("robot/base_pose")
    for name, wanted in prefs.get("approach", {}).items():
        m = motion[name]
        # "from_robot" is judged against where the robot stood while placing.
        robot_xy = base[m["placed"], :2] if base is not None and m["moved"] else mount_xy
        observed = _approach_direction(t, poses[name][0], m, robot_xy) if m["moved"] else None
        add(f"approach_{name}", observed == wanted, "preference", {"expected": wanted, "observed": observed})
    for name, rule in prefs.get("near_target_max_speed_mps", {}).items():
        m = motion[name]
        p = poses[name][0]
        if m["moved"]:
            window = range(m["transit"].start, m["transit"].stop)
            near = [m["speed"][i] for i in window if np.linalg.norm(p[i] - p[m["placed"]]) <= rule["radius_m"]]
            peak = float(max(near, default=0.0))
        else:
            peak = None
        add(f"near_target_speed_{name}", peak is not None and peak <= rule["max_speed_mps"], "preference",
            {"peak_mps": peak, "limit_mps": rule["max_speed_mps"]})

    # Diagnostics for efficiency and smoothness.
    metrics["duration_s"] = float(t[-1] - t[0]) if len(t) else 0.0
    metrics["objects_moved"] = sorted(n for n, m in motion.items() if m["moved"])
    metrics["object_path_length_m"] = {n: m["path_length_m"] for n, m in motion.items() if m["moved"]}
    metrics["motion_segments"] = {n: m["motion_segments"] for n, m in motion.items() if m["moved"]}
    for side, key in (("left", "robot/left_palm_pose"), ("right", "robot/right_palm_pose")):
        palm = episode.get(key)
        if palm is not None and len(palm) > 4 and np.isfinite(palm[:, :3]).all():
            metrics[f"{side}_palm_path_m"] = float(np.linalg.norm(np.diff(palm[:, :3], axis=0), axis=1).sum())
            metrics[f"{side}_palm_mean_abs_jerk"] = _mean_abs_jerk(t, palm[:, :3])

    validity = [checks[n] for n in checks if tags[n] == "validity"]
    preference = [checks[n] for n in checks if tags[n] == "preference"]
    return {"persona": persona, "checks": checks, "tags": tags, "details": details, "metrics": metrics,
            "validity": all(validity) if validity else True,
            "preference_satisfaction": (sum(preference) / len(preference)) if preference else None,
            "preference_success": all(preference) if preference else None}


def _mean_abs_jerk(t, p):
    dt = float(np.median(np.diff(t)))
    if not math.isfinite(dt) or dt <= 0:
        return None
    jerk = np.diff(p, n=3, axis=0) / dt ** 3
    return float(np.linalg.norm(jerk, axis=1).mean())


def summarize_process(task, episode, persona):
    """Own-persona process result plus cross-persona preference scores."""
    own = evaluate_process(task, episode, persona)
    cross = {}
    for other in task.persona_ids():
        result = own if other == persona else evaluate_process(task, episode, other)
        cross[other] = {"preference_satisfaction": result["preference_satisfaction"],
                        "preference_success": result["preference_success"]}
    return own | {"cross": cross}
