"""Low-level motion: arm tracking by IK, leg posture under the moving pelvis,
base paths around obstacles, and hand opening/closing."""
import heapq
import math

import numpy as np

from ..kinematics import matrix_to_quat, pose_matrix, quat_to_matrix, solve_ik
from . import g1, stations

# Ankle (roll link) under the pelvis when standing, in the pelvis heading frame.
ANKLE_OFFSET = {"left": (-0.026, 0.119), "right": (-0.026, -0.119)}
ANKLE_HEIGHT_M = 0.041


def base_pose_matrix(base):
    """`base` is a dict with x, y, yaw, pelvis_z and optional pitch."""
    return stations.base_matrix(base["x"], base["y"], base["yaw"], base.get("pelvis_z", g1.STANDING_PELVIS_Z),
                                base.get("pitch", 0.0))


def leg_targets(base, q_init):
    """Leg joint angles that keep both feet flat on the floor under the pelvis."""
    model = g1.model()
    pelvis = base_pose_matrix(base)
    heading = np.array([[math.cos(base["yaw"]), -math.sin(base["yaw"]), 0.0],
                        [math.sin(base["yaw"]), math.cos(base["yaw"]), 0.0], [0.0, 0.0, 1.0]])
    targets = {}
    for side in ("left", "right"):
        dx, dy = ANKLE_OFFSET[side]
        foot = np.array([base["x"], base["y"], 0.0]) + heading @ np.array([dx, dy, 0.0])
        foot[2] = ANKLE_HEIGHT_M
        targets[g1.FOOT[side]] = {"position": foot, "rotation": heading, "rotation_weight": 0.5}
    joints = g1.LEG["left"] + g1.LEG["right"]
    q, _ = solve_ik(model, targets, q_init, joints, base=pelvis, posture=g1.HOME, iterations=60,
                    posture_weight=0.0)
    return {j: q[j] for j in joints}


class ArmTracker:
    """Streams IK solutions for palm-pose targets, warm-started from the last solution."""

    def __init__(self, q):
        self.q = dict(q)

    def tcp_pose(self, side, base):
        palm = g1.model().fk(self.q, g1.PALM[side], base_pose_matrix(base))
        tcp = palm.copy()
        tcp[:3, 3] = palm[:3, :3] @ np.asarray(g1.TCP_OFFSET[side]) + palm[:3, 3]
        return tcp

    def solve(self, side, base, position, rotation=None, rotation_weight=0.6, iterations=30, waist=True,
              tolerance=None):
        """`waist=False` holds the torso and moves the arm alone. `tolerance` (position m, rotation rad) replaces
        solve_ik's default."""
        goal = {"position": position, "offset": g1.TCP_OFFSET[side]}
        if rotation is not None:
            goal.update(rotation=rotation, rotation_weight=rotation_weight)
        joints = (g1.WAIST if waist else ()) + g1.ARM[side]
        q, info = solve_ik(g1.model(), {g1.PALM[side]: goal}, self.q, joints,
                           base=base_pose_matrix(base), posture=g1.HOME, iterations=iterations,
                           posture_weight=g1.POSTURE_WEIGHTS, **({} if tolerance is None else {"tolerance": tolerance}))
        self.q.update(q)
        return {j: q[j] for j in joints}, info[g1.PALM[side]]


def smoothstep(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * (3 - 2 * s)


def minimum_jerk(s):
    """Quintic time scaling: zero velocity AND acceleration at both ends.

    Used once per whole move (not per waypoint), so the arm accelerates smoothly, keeps
    speed through intermediate goals, and settles without the stop-start a per-segment
    smoothstep produces.
    """
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def segment_durations(points, speed):
    """Per-segment durations for a polyline at an average `speed` (smoothstep peaks at 1.5x)."""
    speeds = speed if isinstance(speed, (list, tuple)) else [speed] * (len(points) - 1)
    return [max(0.15, float(np.linalg.norm(np.subtract(b, a))) / max(v, 1e-3))
            for a, b, v in zip(points, points[1:], speeds)]


def interpolate(points, durations, t):
    """Position on a smoothstep-timed polyline at time t; returns (point, finished)."""
    for a, b, d in zip(points, points[1:], durations):
        if t <= d:
            return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * smoothstep(t / d), False
        t -= d
    return np.asarray(points[-1], dtype=float), True


def slerp(q0, q1, s):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
    dot = float(q0 @ q1)
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(dot)
    return (math.sin((1 - s) * theta) * q0 + math.sin(s * theta) * q1) / math.sin(theta)


def plan_base_path(task_key, start, goal, pelvis_z=g1.STANDING_PELVIS_Z, resolution=0.05):
    """Grid A* over footprint-clear cells; returns [(x, y), ...] or None."""
    def clear(p):
        return stations.footprint_clear(task_key, p[0], p[1], min(pelvis_z, g1.STANDING_PELVIS_Z))

    def straight_clear(a, b):
        n = max(2, int(math.dist(a, b) / 0.03))
        return all(clear((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)) for k in range(n + 1))

    start, goal = tuple(map(float, start)), tuple(map(float, goal))
    if straight_clear(start, goal):
        return [start, goal]
    key = lambda p: (round(p[0] / resolution), round(p[1] / resolution))
    cell = lambda k: (k[0] * resolution, k[1] * resolution)
    s, g = key(start), key(goal)
    frontier, came, cost = [(0.0, s)], {s: None}, {s: 0.0}
    while frontier:
        _, current = heapq.heappop(frontier)
        if current == g:
            break
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nxt = (current[0] + dx, current[1] + dy)
                if (dx or dy) and abs(nxt[0] - s[0]) < 80 and abs(nxt[1] - s[1]) < 80 and (nxt == g or clear(cell(nxt))):
                    new = cost[current] + math.hypot(dx, dy)
                    if new < cost.get(nxt, math.inf):
                        cost[nxt], came[nxt] = new, current
                        heapq.heappush(frontier, (new + math.dist(nxt, g), nxt))
    if g not in came:
        return None
    path, k = [], g
    while k is not None:
        path.append(cell(k))
        k = came[k]
    path = [start] + path[::-1][1:-1] + [goal]
    # Shortcut the grid path.
    simplified = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not straight_clear(path[i], path[j]):
            j -= 1
        simplified.append(path[j])
        i = j
    return simplified


def hand_targets(side, closure):
    """Interpolate a hand between open (0) and closed (1)."""
    return {j: g1.HAND_OPEN[j] + (g1.HAND_CLOSED[j] - g1.HAND_OPEN[j]) * closure for j in g1.HAND[side]}


def object_matrix(pose):
    return pose_matrix(pose["position"], pose["orientation_wxyz"])


def matrix_pose(m):
    return {"position": [float(v) for v in m[:3, 3]], "orientation_wxyz": [float(v) for v in matrix_to_quat(m[:3, :3])]}


def yaw_only(quat):
    """Keep only the heading of an orientation (used to carry objects level)."""
    r = quat_to_matrix(quat)
    yaw = math.atan2(r[1, 0], r[0, 0])
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
