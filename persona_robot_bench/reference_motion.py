"""Kinematic persona reference trajectories (no physics, no robot dynamics).

Objects are carried along simple lift-move-place paths that follow the
persona's process preferences (order, pace, keep-out, approach). These are
labelled `physics: false` and are not robot demonstrations; they validate the
metric pipeline and act as trajectory references until simulator experts
exist.
"""
import math

import numpy as np

from . import evidence
from .episode import Episode
from .layouts import sample_initial_state

CRUISE_MPS = {"careful": 0.18, "brisk": 0.55}
DEFAULT_CRUISE_MPS = 0.30
LIFT_M = 0.10
APPROACH_M = 0.15
KEEP_OUT_MARGIN_M = 0.05
DWELL_S = 0.4
PALM_OFFSET = np.array([0.0, 0.0, 0.07])


def _smoothstep(s):
    return s * s * (3 - 2 * s)


def _slerp(q0, q1, s):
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


class _Timeline:
    def __init__(self, objects, palms, hz, fixtures=None):
        self.hz = hz
        self.objects = {n: (np.array(p["position"], float), np.array(p["orientation_wxyz"], float)) for n, p in objects.items()}
        self.palms = {k: np.array(v, float) for k, v in palms.items()}
        self.fixtures = dict(fixtures or {})
        self.frames = []
        self.events = []
        self.snapshot()

    def snapshot(self):
        self.frames.append(({n: np.concatenate(v) for n, v in self.objects.items()},
                            {k: v.copy() for k, v in self.palms.items()}, dict(self.fixtures)))

    @property
    def now(self):
        return (len(self.frames) - 1) / self.hz

    def dwell(self, seconds):
        for _ in range(max(1, int(round(seconds * self.hz)))):
            self.snapshot()

    def move(self, path, speed, carried=None, hand=None, q_target=None):
        """Move a palm (and optionally a carried object) through `path` points.

        `speed` is one cruise speed or a list with one speed per segment.
        """
        q_start = self.objects[carried][1] if carried else None
        speeds = list(speed) if isinstance(speed, (list, tuple)) else [speed] * (len(path) - 1)
        total = sum(np.linalg.norm(b - a) for a, b in zip(path, path[1:])) or 1e-9
        done = 0.0
        for a, b, speed in zip(path, path[1:], speeds):
            length = float(np.linalg.norm(b - a))
            steps = max(2, int(math.ceil(length / speed * self.hz)))
            for k in range(1, steps + 1):
                p = a + (b - a) * _smoothstep(k / steps)
                if carried:
                    s = (done + length * k / steps) / total
                    q = _slerp(q_start, q_target, s) if q_target is not None else q_start
                    self.objects[carried] = (p, q)
                    self.palms[hand] = p + PALM_OFFSET
                else:
                    self.palms[hand] = p
                self.snapshot()
            done += length


def _route(task, name, start, goal, prefs, z_travel, robot_xy):
    """Waypoints from start to goal honouring keep-out and approach preferences."""
    approach = prefs.get("approach", {}).get(name, "from_above")
    path = [start, np.array([start[0], start[1], z_travel])]
    blockers = prefs.get("carry_keep_out", {}).get(name, [])
    boxes = []
    for blocker in blockers:
        cfg = task.config["objects"][blocker]
        center, half = np.array(cfg["initial_position"]), np.array(cfg["size"]) / 2
        boxes.append((center[:2] - half[:2] - KEEP_OUT_MARGIN_M, center[:2] + half[:2] + KEEP_OUT_MARGIN_M))
    if boxes and _segment_hits(start[:2], goal[:2], boxes):
        y_front = min(low[1] for low, _ in boxes) - 0.06
        path += [np.array([start[0], y_front, z_travel]), np.array([goal[0], y_front, z_travel])]
    if approach == "from_robot":
        outward = goal[:2] - np.asarray(robot_xy, float)
        outward /= np.linalg.norm(outward)
        pre = goal.copy()
        pre[:2] -= outward * APPROACH_M
        pre[2] = goal[2] + 0.005
        path += [np.array([pre[0], pre[1], z_travel]), pre, goal]
    else:
        path += [np.array([goal[0], goal[1], z_travel]), goal]
    return path


def _slow_near_goal(path, cruise, rule):
    """Split the path where it enters the persona's slow zone around the goal."""
    if not rule:
        return path, [cruise] * (len(path) - 1)
    goal, radius = path[-1], rule["radius_m"] + 0.03
    slow = rule["max_speed_mps"] / 1.5 * 0.9  # smoothstep peaks at 1.5x the mean speed
    points, speeds = [path[0]], []
    for a, b in zip(path, path[1:]):
        da, db = np.linalg.norm(a - goal), np.linalg.norm(b - goal)
        if da > radius >= db:
            lo, hi = 0.0, 1.0
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if np.linalg.norm(a + (b - a) * mid - goal) > radius else (lo, mid)
            points.append(a + (b - a) * hi)
            speeds.append(cruise)
            points.append(b)
            speeds.append(slow)
        else:
            points.append(b)
            speeds.append(slow if da <= radius else cruise)
    return points, speeds


def _segment_hits(a, b, boxes, samples=50):
    for s in np.linspace(0, 1, samples):
        p = a + (b - a) * s
        if any(np.all(p >= low) and np.all(p <= high) for low, high in boxes):
            return True
    return False


FIXTURE_SPEED = {"revolute": 0.8, "prismatic": 0.15}


def _operate(timeline, task, name, value, cruise):
    """Hand to the fixture handle, then drive the joint; drawers carry their contents."""
    fixture = task.fixtures[name]
    start = timeline.fixtures[name]
    handle, _ = fixture.handle(start, 0.9)
    hand = "left" if handle[0] < 0 else "right"
    timeline.move([timeline.palms[hand], handle], cruise, hand=hand)
    timeline.events.append({"time": timeline.now, "kind": "grasp_handle", "fixture": name, "hand": hand})
    local = np.linalg.inv(fixture.transform(start)) @ np.append(handle, 1.0)
    carried = [n for n in timeline.objects if fixture.type == "prismatic" and fixture.contains(timeline.objects[n][0], start)]
    steps = max(2, int(math.ceil(abs(value - start) / FIXTURE_SPEED[fixture.type] * timeline.hz)))
    for k in range(1, steps + 1):
        v = start + (value - start) * _smoothstep(k / steps)
        shift = fixture.axis * (v - timeline.fixtures[name]) if fixture.type == "prismatic" else 0.0
        for other in carried:
            timeline.objects[other] = (timeline.objects[other][0] + shift, timeline.objects[other][1])
        timeline.fixtures[name] = v
        timeline.palms[hand] = (fixture.transform(v) @ local)[:3]
        timeline.snapshot()
    timeline.events.append({"time": timeline.now, "kind": "release_handle", "fixture": name, "hand": hand})
    timeline.move([timeline.palms[hand], timeline.palms[hand] + [0, 0, 0.10]], cruise, hand=hand)


def reference_episode(task, persona, seed=0, record_hz=30.0):
    if hasattr(task.native, "reference_episode"):
        return task.native.reference_episode(persona, seed, record_hz)
    kind = evidence.kinds(task.native)["trajectory"]
    if kind == "process":
        return _package_episode(task, persona, seed)
    if kind == "transfer":
        return _transfer_episode(task, persona, seed)
    initial = sample_initial_state(task, seed)
    goal = task.reference_state(persona)
    process = task.process_preferences(persona).get("preferences", {})
    movers = task.goal_movers(persona)
    ordered = [n for group in process.get("object_order", []) for n in group if n in movers]
    ordered += [n for n in movers if n not in ordered]
    cruise = CRUISE_MPS.get(process.get("pace"), DEFAULT_CRUISE_MPS)
    direct = set(task.spec.get("reference_motion", {}).get("direct_objects", []))
    mount = np.array(task.config.get("robot_mount", {}).get("position", [0, -0.9, 0.79]), float)
    palms = {"left": mount + [-0.152, 0.24, 0.093], "right": mount + [0.152, 0.24, 0.093]}
    timeline = _Timeline({n: initial[n] for n in task.object_names}, palms, record_hz,
                         {n: initial[n]["joint_position"] for n in task.fixture_names})
    timeline.dwell(DWELL_S)
    for name in ordered:
        start = timeline.objects[name][0].copy()
        target = np.array(task.placement_target(goal, name, timeline.fixtures)["position"], float)
        hand = "left" if start[0] < 0 else "right"
        z_travel = max(start[2], target[2]) + LIFT_M
        grasp = start + PALM_OFFSET
        timeline.move([timeline.palms[hand], np.array([*timeline.palms[hand][:2], z_travel + .07]),
                       np.array([*grasp[:2], z_travel + .07]), grasp], cruise, hand=hand)
        timeline.events.append({"time": timeline.now, "kind": "grasp", "object": name, "hand": hand})
        timeline.dwell(DWELL_S)
        path = [start, target] if name in direct else _route(task, name, start, target, process, z_travel, mount[:2])
        path, speeds = _slow_near_goal(path, cruise, process.get("near_target_max_speed_mps", {}).get(name))
        timeline.move(path, speeds, carried=name, hand=hand, q_target=goal[name]["orientation_wxyz"])
        timeline.events.append({"time": timeline.now, "kind": "release", "object": name, "hand": hand})
        timeline.dwell(DWELL_S)
        timeline.move([timeline.palms[hand], timeline.palms[hand] + [0, 0, 0.10]], cruise, hand=hand)
    for name in task.goal_fixtures(persona):
        _operate(timeline, task, name, goal[name]["joint_position"], cruise)
    timeline.dwell(1.0)

    final = {n: dict(initial[n]) for n in initial}
    for name in ordered:
        final[name] = {**goal[name], "position": list(map(float, goal[name]["position"]))}
    for name in task.goal_fixtures(persona):
        final[name] = dict(goal[name])
    times = np.arange(len(timeline.frames)) / record_hz
    arrays = {"time": times}
    for name in task.object_names:
        arrays[f"objects/{name}/pose"] = np.stack([f[0][name] for f in timeline.frames])
    for name in task.fixture_names:
        arrays[f"fixtures/{name}/position"] = np.array([f[2][name] for f in timeline.frames])
    for side in ("left", "right"):
        positions = np.stack([f[1][side] for f in timeline.frames])
        arrays[f"robot/{side}_palm_pose"] = np.concatenate([positions, np.tile([1.0, 0, 0, 0], (len(positions), 1))], axis=1)
    meta = {"episode_id": f"{task.key}-{persona}-structured-kinematic-s{seed:04d}", "task": task.key,
            "persona": persona, "seed": seed, "split": None, "conditioning": "structured",
            "track": "kinematic", "policy": "kinematic_reference", "physics": False, "assisted_grasp": None,
            "scope": "geometry_only", "record_hz": record_hz, "object_names": task.object_names,
            "fixture_names": task.fixture_names,
            "initial_state": initial, "final_state": final}
    return Episode(meta, arrays, timeline.events)


def _package_episode(task, persona, seed):
    """Process tasks (88-92) score where the robot walks and how its hands move, which the
    object-only motion above cannot express; their packages ship a synthetic reference
    trajectory with the base and both palms, recorded here as an episode."""
    fixture = task.native.reference_trajectory(persona)
    samples = fixture["trajectory"]
    pose = lambda p: list(p["position"]) + list(p["orientation_wxyz"])  # noqa: E731
    times = np.array([s["time_s"] for s in samples], float)
    arrays = {"time": times, "robot/base_pose": np.array([pose(s["base"]) for s in samples], float)}
    for name in task.object_names:
        arrays[f"objects/{name}/pose"] = np.array([pose(s["objects"][name]) for s in samples], float)
    for name in task.fixture_names:
        arrays[f"fixtures/{name}/position"] = np.array([s["fixtures"][name] for s in samples], float)
    for side in ("left", "right"):
        arrays[f"robot/{side}_palm_pose"] = np.array([pose(s["palms"][side]) for s in samples], float)
    meta = {"episode_id": f"{task.key}-{persona}-structured-kinematic-s{seed:04d}", "task": task.key,
            "persona": persona, "seed": seed, "split": None, "conditioning": "structured",
            "track": "kinematic", "policy": "package_reference", "physics": False, "assisted_grasp": None,
            "scope": "geometry_only", "record_hz": float(1 / np.median(np.diff(times))),
            "object_names": task.object_names, "fixture_names": task.fixture_names, "synthetic_fixture": True,
            "initial_state": task.initial_state(), "final_state": fixture["final_state"]}
    return Episode(meta, arrays, [])


def _transfer_episode(task, persona, seed):
    """Transfer tasks (66-69) score how their one object travels: around which side of the obstacle,
    with the label facing which way, lifted or slid, held by which part. The motion above carries it
    straight through the obstacle and records no contact, so their reference is the package's
    synthetic trace of that object: its poses become the object rows, its synthetic contacts a
    separate evidence array that only geometry-only scoring of this fixture reads."""
    samples = task.native.reference_trajectory(persona)
    name = next(iter(task.config["objects"]))
    times = np.array([s["time_s"] for s in samples], float)
    initial = task.initial_state()
    arrays = {"time": times}
    for other in task.object_names:
        pose = initial[other]["position"] + initial[other]["orientation_wxyz"]
        arrays[f"objects/{other}/pose"] = np.tile(np.asarray(pose, float), (len(times), 1))
    arrays[f"objects/{name}/pose"] = np.array([s["position"] + s["orientation_wxyz"] for s in samples], float)
    final = {n: dict(initial[n]) for n in initial}
    final[name] = {**final[name], "position": [float(v) for v in samples[-1]["position"]],
                   "orientation_wxyz": [float(v) for v in samples[-1]["orientation_wxyz"]]}
    meta = {"episode_id": f"{task.key}-{persona}-structured-kinematic-s{seed:04d}", "task": task.key,
            "persona": persona, "seed": seed, "split": None, "conditioning": "structured",
            "track": "kinematic", "policy": "package_reference", "physics": False, "assisted_grasp": None,
            "scope": "geometry_only", "record_hz": float(1 / np.median(np.diff(times))),
            "object_names": task.object_names, "fixture_names": task.fixture_names, "synthetic_fixture": True,
            "evaluation_fixture": True, "initial_state": initial, "final_state": final}
    episode = Episode(meta, arrays, [])
    evidence.record_fixture_contacts(episode, [s.get("contacts", []) for s in samples])
    return episode
