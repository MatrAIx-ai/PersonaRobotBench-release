"""Joint-space path planning for an arm carrying an object (RRT-Connect).

The fixed placing paths (`skills._placing_candidates`: lift, cross, descend or slide in) fail
when the object or the arm has to go around furniture. The planner searches the arm's joint
space (the waist too, when the other hand is free) for a path to a posture from which the
existing straight final insertion works. A state is valid under the same checks the fixed
paths use: the held object's box overlaps furniture by at most `allowance` (beyond what it
overlaps at the goal anyway), the arm clears furniture (`stations.arm_clear`), the object stays
near upright, and a turning waist does not push the other, folded arm into furniture.

Sampling is seeded and bounded by a number of state checks, not by time, so an episode
replays identically.
"""
import math

import numpy as np

from ..kinematics import quat_to_matrix
from . import g1, motion, stations

EDGE_RAD = 0.03  # joint-space resolution of edge checks
STEP_RAD = 0.2  # RRT extension step
MAX_TILT_RAD = math.radians(30)  # held object's up axis vs. while carrying (or the goal's tilt + 10 deg)
GOAL_TILT_MARGIN_RAD = math.radians(10)
SHORTCUT_TRIES = 60


def _angle(a, b):
    return math.acos(max(-1.0, min(1.0, float(np.dot(a, b)))))


class Space:
    """The planning space for one arm holding one object at one stance.

    `q`: the full posture the planned joints start from (other joints stay put).
    `relative`: object pose in the palm frame. `size`/`offset`: the object's box.
    `beyond`: per-collider overlaps the object has anyway at its goal (not counted).
    `other_limit`: when the waist is planned, how deep the other (free) arm may reach into
    furniture (None: waist fixed)."""

    def __init__(self, task_key, side, base, q, relative, size, offset, carry_q, goal_q, allowance, beyond=None,
                 waist=True, other_limit=None, extra=()):
        self.task_key, self.side = task_key, side
        self.names = (g1.WAIST if waist else ()) + g1.ARM[side]
        self.lo, self.hi = g1.model().limits(self.names)
        self.stance = dict(base)
        self.base = motion.base_pose_matrix(base)
        self.q0 = dict(q)
        self.relative = np.asarray(relative, float)
        self.half = np.asarray(size, float) / 2
        self.offset = np.asarray(offset, float)
        self.allowance, self.beyond = allowance, beyond
        self.extra = tuple(extra)
        up = quat_to_matrix(carry_q)[:, 2]
        self.up = up
        self.max_tilt = max(MAX_TILT_RAD, _angle(up, quat_to_matrix(goal_q)[:, 2]) + GOAL_TILT_MARGIN_RAD)
        self.other = "right" if side == "left" else "left"
        self.other_limit = other_limit if waist else None
        self.checks = 0

    def q(self, x):
        return {**self.q0, **dict(zip(self.names, map(float, x)))}

    def vector(self, q):
        return np.array([q.get(n, 0.0) for n in self.names])

    def object_matrix(self, q):
        return g1.model().fk(q, g1.PALM[self.side], self.base) @ self.relative

    def object_depth(self, q):
        m = self.object_matrix(q)
        depth = stations.box_overlap(self.task_key, m[:3, 3] + m[:3, :3] @ self.offset, m[:3, :3], self.half,
                                     extra=self.extra)
        if self.beyond is not None and len(depth):
            depth = depth - self.beyond
        return float(depth.max()) if len(depth) else 0.0

    def tilt(self, q):
        return _angle(self.up, self.object_matrix(q)[:3, 2])

    def valid(self, x):
        self.checks += 1
        q = self.q(x)
        if self.tilt(q) > self.max_tilt or self.object_depth(q) > self.allowance:
            return False
        if not stations.arm_clear(self.task_key, q, self.base, self.side, extra=self.extra):
            return False
        if self.other_limit is not None:
            points = g1.collision_points(q, self.base, (self.other,))[self.other]
            if stations.penetration(self.task_key, points, extra=self.extra)[0] > self.other_limit:
                return False
        return True

    def edge(self, a, b, budget=None):
        n = max(1, int(np.ceil(np.abs(b - a).max() / EDGE_RAD)))
        for k in range(1, n + 1):
            if budget is not None and self.checks >= budget:
                return False
            if not self.valid(a + (b - a) * k / n):
                return False
        return True


def rrt_connect(space, start, goals, max_checks, seed=0):
    """Path (list of joint vectors) from `start` to one of `goals`, or None once `max_checks`
    state checks are spent. `start` and `goals` must be valid."""
    if not goals:
        return None
    rng = np.random.default_rng(seed)
    budget = space.checks + max_checks
    trees = [([np.asarray(start, float)], [-1]), ([np.asarray(g, float) for g in goals], [-1] * len(goals))]

    def extend(tree, target):
        nodes, parents = tree
        d = np.linalg.norm(np.asarray(nodes) - target, axis=1)
        i = int(np.argmin(d))
        new = target if d[i] <= STEP_RAD else nodes[i] + (target - nodes[i]) * STEP_RAD / d[i]
        if not space.edge(nodes[i], new, budget):
            return None
        nodes.append(new)
        parents.append(i)
        return len(nodes) - 1

    def trace(tree, k):
        nodes, parents = tree
        out = []
        while k >= 0:
            out.append(nodes[k])
            k = parents[k]
        return out

    from_start = True
    while space.checks < budget:
        a, b = trees if from_start else trees[::-1]
        k = extend(a, rng.uniform(space.lo, space.hi))
        if k is not None:
            target = a[0][k]
            while True:  # connect the other tree greedily
                j = extend(b, target)
                if j is None:
                    break
                if np.linalg.norm(b[0][j] - target) < 1e-9:
                    head, tail = trace(a, k), trace(b, j)
                    path = head[::-1] + tail[1:] if from_start else tail[::-1] + head[1:]
                    return shortcut(space, path, rng, budget + max_checks // 2)
        from_start = not from_start
    return None


def shortcut(space, path, rng, budget):
    """Drop waypoints where the straight joint-space edge between farther ones is valid."""
    path = list(path)
    for _ in range(SHORTCUT_TRIES):
        if len(path) < 3 or space.checks >= budget:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i >= 2 and space.edge(path[i], path[j], budget):
            path = path[:i + 1] + path[j:]
    return path


def ik_postures(space, tcp, rotation, seeds, random_seeds=0, seed=0, waist=True):
    """Distinct valid postures that put the palm's grasp centre at `tcp` with `rotation`, from
    the given seed postures and `random_seeds` random ones."""
    rng = np.random.default_rng(seed)
    starts = [dict(s) for s in seeds]
    for _ in range(random_seeds):
        starts.append({**space.q0, **dict(zip(space.names, rng.uniform(space.lo, space.hi)))})
    found = []
    for s in starts:
        tracker = motion.ArmTracker({**space.q0, **s})
        _, info = tracker.solve(space.side, space.stance, tcp, rotation, rotation_weight=0.8,
                                iterations=150, waist=waist)
        if info["position_error_m"] > 0.005 or info.get("rotation_error_rad", 0.0) > 0.08:
            continue
        x = space.vector(tracker.q)
        if any(np.abs(x - y).max() < 0.1 for y in found) or not space.valid(x):
            continue
        found.append(x)
    return found
