"""Skill-track macro-actions, executed control step by control step.

  pick              {"object", "speed_mps"?}
  place             {"object", "position", "orientation_wxyz", "approach"? ("from_above" | "from_robot"),
                     "via"? [[x, y, z], ...], "speed_mps"?, "near_target"? {"radius_m", "max_speed_mps"},
                     "keep_level"? bool, "carry_yaw_deg"?, "handover"? {settings} (see handover.py)}
  move_base         {"x", "y", "yaw", "pelvis_z"?, "pitch"?}
  set_table_height  {"height_m"}               lift table motor (assisted: no button pressing)
  fold / unfold     {"object"}                 garment panels (assisted: joints driven directly)
  operate           {"fixture", "value", "speed"?}  door, drawer, knob or lid to a joint value
                                               (assisted: the hand holds the handle, the joint is driven)

Locomotion and grasping are assisted: the pelvis is moved kinematically with
legs posed under it, and a closed hand rigidly attaches a nearby object.
"""
import math
import time
import zlib

import numpy as np

from ..kinematics import pose_matrix, quat_to_matrix
from . import g1, motion, planner, stations
from .articulated_geometry import box_penetration, measured_articulated_box, measured_articulated_obstacles

DEFAULT_SPEED_MPS = 0.30
WALK_SPEED_MPS = 0.35
LIFT_M = 0.08
HAND_TIME_S = 0.35
RELEASE_HEIGHT_M = 0.005
PALM_DOWN_HOVER_M = 0.025  # grasp centre above a thin object or knob; the open thumb reaches 2 cm below it


class SkillFailed(Exception):
    pass


class HandleStall(SkillFailed):
    """The final approach to a handle stopped short: the hand neither holds it nor touches the
    fixture close by. `operate` re-stations and retries this failure where the task's spec
    declares the opt-in (see `_operate_options`); every other handler treats it as a failure."""


def generic_fold_objects(task):
    """Simulator-free declaration of objects supported by the garment assist.

    Hinged inspection cases and laptop lids also have ``fold_joints`` for state
    measurement, but their native adapters do not implement generic folding.
    The task must explicitly declare the supported objects instead.
    """
    names = getattr(getattr(task, "native", None), "GENERIC_FOLD_OBJECTS", ())
    if (not isinstance(names, (list, tuple)) or any(not isinstance(name, str) for name in names)
            or len(names) != len(set(names))):
        raise ValueError("GENERIC_FOLD_OBJECTS must list unique object names")
    objects = task.config.get("objects", {})
    if any(name not in objects or not objects[name].get("fold_joints") for name in names):
        raise ValueError("Generic fold declarations require configured articulated objects")
    return tuple(names)


def run(env, action):
    name = action.get("skill")
    handler = getattr(getattr(getattr(env, "task", None), "native", None), "skill_handlers", {}).get(name) or SKILLS.get(name)
    if handler is None:
        from .process_skills import SKILLS as PROCESS_SKILLS
        handler = PROCESS_SKILLS.get(name)
    if handler is None:
        return {"status": "failed", "reason": f"unknown skill {name!r}"}
    try:
        handler(env, **{k: v for k, v in action.items() if k != "skill"})
    except SkillFailed as exc:
        return {"status": "failed", "reason": str(exc)}
    except TimeoutError:
        return {"status": "failed", "reason": "time limit"}
    return {"status": "ok"}


CONTROLLER_STATE = ("_station_cache", "_seed_postures", "_carry_turns", "_planner_stats", "_careful_folds")


def forget_state(env):
    """Drop what the skills keep on the environment (stance cache, IK seed postures, pending carry
    turns, planner counters), as a fresh environment starts. `sim.rollout` runs all episodes of a job
    in one environment, so otherwise an episode reuses stances found in earlier ones, for another user
    and from another start (the cache key leaves out where the robot stood). Called only for the users
    a task lists under `expert.fresh_controller_state` (off by default)."""
    for key in CONTROLLER_STATE:
        env.__dict__.pop(key, None)


def _tick(env, joints=None):
    if env.done:
        raise TimeoutError
    control = getattr(getattr(env, "task", None), "spec", {}).get("control", {})
    cap = control.get("arm_max_step_rad")
    if cap is not None and joints:
        start = {j: env.targets.get(j, env.arm.q.get(j, 0.0)) for j in joints}
        arm_joints = [j for j in joints if any(part in j for part in ("waist_", "shoulder_", "elbow_", "wrist_"))]
        jump = max((abs(joints[j] - start[j]) for j in arm_joints), default=0.0)
        onset = control.get("arm_step_onset_rad", cap)
        steps = max(1, int(math.ceil(jump / cap - 1e-9))) if jump > onset else 1
        for k in range(1, steps):
            _tick(env, {j: start[j] + (joints[j] - start[j]) * k / steps for j in joints})
    shaper = env.__dict__.get("_shaper")
    if shaper is None:
        env._apply(joints=joints)
        return
    shaped = shaper(env, joints)
    env._apply(joints={**(joints or {}), **shaped})
    env.targets.update(shaper.history[0])  # the unshaped command stays the reference the IK streams from


class _Shaper:
    """Input shaping of the arm and waist targets sent to the robot: each is a binomial blend of the
    command now and `spacing`, 2 x `spacing`, ... control steps ago (order 2: 1/4, 1/2, 1/4, the
    zero-vibration-and-derivative shaper; order 3: 1/8, 3/8, 3/8, 1/8). That cancels the residual
    swing of a lightly damped mode near 30 / (2 x spacing) Hz (the G1 torso rings at about 6.4 Hz
    with the arm out: its drives have almost no damping), whatever the command does, steps and IK
    branch changes included. `env.targets` keeps the unshaped command."""

    def __init__(self, env, joints, spacing, order=2):
        self.joints, self.spacing = tuple(joints), int(spacing)
        self.weights = [math.comb(int(order), k) / 2.0 ** int(order) for k in range(int(order) + 1)]
        start = {j: env.targets.get(j, env.arm.q.get(j, 0.0)) for j in self.joints}
        self.history = [dict(start) for _ in range(int(order) * self.spacing + 1)]

    def __call__(self, env, joints):
        raw = {j: (joints or {}).get(j, env.targets.get(j, 0.0)) for j in self.joints}
        self.history = [raw] + self.history[:-1]
        return {j: sum(w * self.history[i * self.spacing][j] for i, w in enumerate(self.weights))
                for j in self.joints}


def _station(env, target, sides=("left", "right"), rotation=None, kinds=stations.GRASP_KINDS, fallback=True,
             exempt=None, accept=None):
    if any(side in env.held for side in ("left", "right") if side not in sides):
        # The execution controller locks the waist while another hand carries an
        # object. A stance solved with a free waist can otherwise be unreachable.
        from .process_skills import held_arm_station
        found = held_arm_station(env, target, sides, rotation, kinds, exempt, accept)
        if found is None:
            raise SkillFailed(f"no stance reaches {np.round(target, 3).tolist()} with the other hand occupied")
        seeds = env.__dict__.setdefault("_seed_postures", [])
        seeds.insert(0, found["q"])
        del seeds[4:]
        return found
    if accept is not None:  # stances vetted by the caller (not cached); else the plain search below
        check_free = not any(s in env.held for s in ("left", "right") if s not in sides)
        found = stations.plan_station(env.task.key, target, sides=sides, rotation=rotation, kinds=kinds,
                                      prefer_xy=(env.base["x"], env.base["y"]), exempt=exempt,
                                      check_free=check_free, accept=accept, accept_limit=ACCEPT_LIMIT)
        if found is not None:
            seeds = env.__dict__.setdefault("_seed_postures", [])
            seeds.insert(0, found["q"])
            del seeds[4:]
            return found
    cache = env.__dict__.setdefault("_station_cache", {})
    # The other arm folds out of the way at the stance, unless it is carrying something.
    check_free = not any(s in env.held for s in ("left", "right") if s not in sides)
    key = (tuple(np.round(np.asarray(target, float), 2)), tuple(sides), tuple(map(str, kinds)),
           None if rotation is None else tuple(np.round(rotation, 2).ravel()), exempt is not None, check_free)
    if key not in cache:
        cache[key] = stations.plan_station(env.task.key, target, sides=sides, rotation=rotation, kinds=kinds,
                                           prefer_xy=(env.base["x"], env.base["y"]), exempt=exempt,
                                           check_free=check_free)
        if cache[key] is None and rotation is not None and fallback:
            cache[key] = stations.plan_station(env.task.key, target, sides=sides,
                                               prefer_xy=(env.base["x"], env.base["y"]), check_free=check_free)
    if cache[key] is None:
        raise SkillFailed(f"no collision-free stance reaches {np.round(target, 3).tolist()}")
    seeds = env.__dict__.setdefault("_seed_postures", [])
    seeds.insert(0, cache[key]["q"])
    del seeds[4:]
    return cache[key]


READY = {side: g1.FOLDS[side][0] for side in ("left", "right")}


def _joint_path(env, waypoints, joint_speed):
    """Follow the waypoint polyline under one continuous minimum-jerk profile.

    Timing is global instead of per waypoint, so the arm accelerates once, keeps speed
    through intermediate goals rather than stopping at each of them, and settles once.
    The path is the same polyline: only the speed along it changes.
    """
    goals = [dict(goal) for goal in waypoints]
    if not goals:
        return

    def value(pose, joint):
        return pose[joint] if joint in pose else env.arm.q.get(joint, 0.0)

    points = [{j: env.arm.q.get(j, 0.0) for j in goals[0]}] + goals
    jumps = [max(abs(value(b, j) - value(a, j)) for j in b) for a, b in zip(points, points[1:])]
    steps = sum(max(3, int(30 * jump / joint_speed)) for jump in jumps)
    total = sum(jumps) or 1e-9
    cum = [0.0]
    for jump in jumps:
        cum.append(cum[-1] + jump)
    for k in range(1, steps + 1):
        s = motion.minimum_jerk(k / steps) * total
        target = goals[-1]
        for index in range(len(jumps)):
            if s > cum[index + 1] and index < len(jumps) - 1:
                continue
            span = cum[index + 1] - cum[index]
            frac = 0.0 if span <= 1e-9 else min(1.0, max(0.0, (s - cum[index]) / span))
            a, b = points[index], points[index + 1]
            target = {j: value(a, j) + (value(b, j) - value(a, j)) * frac for j in b}
            break
        _tick(env, target)
    env.arm.q.update(goals[-1])


def ready(env, side, joint_speed=1.2, walk_to=None):
    """Fold a free arm against the chest, torso upright, so walking, crouching and
    leaning stay clear of furniture. The arm first swings back with the elbow bent
    (the task's home pose can have the hands under a table edge), then rises.
    With `walk_to` (a stance), the fold must stay clear all the way there. A clear current
    fold is kept: switching folds next to furniture swings the hand through it."""
    if side in env.held:
        return
    waist = {} if env.held else {j: 0.0 for j in g1.WAIST}
    careful = env.__dict__.get("_careful_folds") is env.recorder  # see `place`
    articulated = bool(measured_articulated_obstacles(env))
    if waist and (careful or articulated) and not _waist_turn_clear(env, side, waist):
        if careful and _torso_back(env, joint_speed):
            return
        waist = {}  # turning the torso back here would swing the other, folded arm into furniture
    # Crouched or leaning at furniture, the usual fold can put the hand into it.
    bases = [motion.base_pose_matrix(env.base)]
    if walk_to is not None:
        middle = {k: (env.base.get(k, 0.0) + walk_to.get(k, 0.0)) / 2 for k in ("x", "y", "pelvis_z", "pitch")}
        middle["yaw"] = env.base["yaw"] + ((walk_to["yaw"] - env.base["yaw"] + math.pi) % (2 * math.pi) - math.pi) / 2
        bases += [motion.base_pose_matrix(middle), motion.base_pose_matrix(walk_to)]
    q = {**env.arm.q, **waist}
    folds = ([f for f in g1.FOLDS[side] if all(stations.arm_clear(env.task.key, {**q, **f}, b, side) for b in bases)]
             or [f for f in g1.FOLDS[side] if stations.arm_clear(env.task.key, {**q, **f}, bases[-1], side)]
             or [READY[side]])
    proximal_tol = getattr(getattr(env, "task", None), "spec", {}).get("control", {}).get("fold_proximal_rad")
    commanded = _commanded(env) if (proximal_tol is not None
                                    and stations.arm_clear(env.task.key, env.arm.q, bases[0], side)) else None

    def folded(g):
        if max(abs(g[j] - env.arm.q.get(j, 0.0)) for j in g) < 0.05:
            return True
        return (commanded is not None
                and max(abs(g[j] - commanded.get(j, 0.0)) for j in g) < 0.05
                and max((abs(g[j] - env.arm.q.get(j, 0.0)) for j in g if "wrist_" not in j),
                        default=0.0) < proximal_tol)

    folds.sort(key=lambda f: not folded(f))  # the current one first
    pitch = f"{side}_shoulder_pitch_joint"
    for fold in folds:
        goal = {**fold, **waist}
        if folded(goal):
            return
        back = {**goal, pitch: max(env.arm.q.get(pitch, 0.0), 0.3), f"{side}_elbow_joint": 1.4}
        for waypoints in ([back, goal], [goal]):
            if _joint_path_clear(env, side, waypoints):
                _joint_path(env, waypoints, joint_speed)
                return
    # No fold is reachable in joint space without passing through furniture: lift the hand out
    # toward the chest first, then fold from there. If that is blocked too, the arm stays where
    # it is rather than being driven through the furniture.
    if _retreat_hand(env, side) or (careful and _retreat_hand(env, side, in_first=True)):
        for fold in folds:
            goal = {**fold, **waist}
            back = {**goal, pitch: max(env.arm.q.get(pitch, 0.0), 0.3), f"{side}_elbow_joint": 1.4}
            for waypoints in ([goal], [back, goal]):
                if _joint_path_clear(env, side, waypoints):
                    _joint_path(env, waypoints, joint_speed)
                    return
    env.recorder.event(env.elapsed, "fold_path_blocked", side=side)


OBJECT_MARGIN_M = 0.01


def _object_boxes(env):
    """(centre, rotation, half size) of every object not in a hand: what a folding arm must not
    sweep through (a mug just set into the receiver's palm, the next items on the table)."""
    held = {name for name, _ in env.held.values()}
    boxes = []
    for name, cfg in env.task.config["objects"].items():
        if name in held or "size" not in cfg:
            continue
        m = env.backend.object_matrix(name)
        measured = measured_articulated_box(env, name, m, OBJECT_MARGIN_M)
        if measured is not None:
            boxes.append(measured)
            continue
        offset = np.asarray(cfg.get("bounds_offset", [0, 0, 0]), float)
        boxes.append((m[:3, 3] + m[:3, :3] @ offset, m[:3, :3], np.asarray(cfg["size"], float) / 2 + OBJECT_MARGIN_M))
    return boxes


def _joint_path_clear(env, side, waypoints, step_rad=0.05):
    """The empty arm, hand included, stays out of furniture and away from the objects along a
    joint-space path (checked every `step_rad`): unlike a grasping hand, it has no reason to touch
    anything."""
    q = dict(env.arm.q)
    boxes = _object_boxes(env)
    base = motion.base_pose_matrix(env.base)
    for goal in waypoints:
        start = {j: q.get(j, 0.0) for j in goal}
        jump = max(abs(goal[j] - start[j]) for j in goal)
        for f in np.linspace(0.0, 1.0, max(8, int(jump / step_rad) + 1))[1:]:
            q.update({j: start[j] + (goal[j] - start[j]) * f for j in goal})
            if not _free_arm_clear(env, side, q):
                return False
            points = g1.collision_points(q, base, (side,))[side]
            if any(np.any(np.all(np.abs((points - c) @ r) < half, axis=1)) for c, r, half in boxes):
                return False
    return True


def _retreat_hand(env, side, in_first=False):
    """Lift the hand straight up, then bring it in toward the chest, if that path is clear;
    the joint-space fold would otherwise swing it through the furniture it is over. With
    `in_first` (careful folds only, see `place`), first in toward the chest at the hand's height,
    then up: a hand just out of a cubby would rise into its top board."""
    heading = np.array([math.cos(env.base["yaw"]), math.sin(env.base["yaw"]), 0.0])
    lateral = np.array([-heading[1], heading[0], 0.0]) * (1 if side == "left" else -1)
    tcp = np.asarray(env.tcp_pose(side)["position"])
    chest = np.array([env.base["x"], env.base["y"], 0.0]) + 0.22 * heading + 0.15 * lateral
    chest[2] = max(tcp[2] + 0.05, env.base["pelvis_z"] + 0.30)
    points = [tcp, np.array([tcp[0], tcp[1], chest[2]]), chest]
    if in_first:
        points = [tcp, np.array([chest[0], chest[1], tcp[2]]), chest]
    base = motion.base_pose_matrix(env.base)
    trial = motion.ArmTracker(env.arm.q)
    waist = ("right" if side == "left" else "left") not in env.held
    boxes = _free_arm_obstacles(env)
    rotation = env.backend.link_pose(g1.PALM[side])[:3, :3] if boxes else None
    free_sides = tuple(s for s in ("left", "right") if s not in env.held)
    depths = ({s: box_penetration(p, boxes)
               for s, p in g1.collision_points(trial.q, base, free_sides).items()} if boxes else {})
    for a, b in zip(points, points[1:]):
        for f in np.linspace(0.0, 1.0, 6)[1:]:
            if boxes:
                trial.solve(side, env.base, a + (b - a) * f, rotation=rotation, waist=waist)
            else:
                trial.solve(side, env.base, a + (b - a) * f, waist=waist)
            if not stations.arm_clear(env.task.key, trial.q, base, side):
                return False
            if boxes:
                next_depths = {s: box_penetration(p, boxes)
                               for s, p in g1.collision_points(trial.q, base, free_sides).items()}
                # Contact may exist at release. Escape without deepening it;
                # after clearance, no subsequent sample can enter an object.
                if any(next_depths[s] > depths[s] + 1e-10 for s in free_sides):
                    return False
                depths = next_depths
    # A free arm can knock the opposite hand's load during a retreat. Keep the
    # task's carried-object step cap active until both hands are empty.
    cap = _carry_step_setting(env) if env.held else None
    step_options = {"max_step_rad": cap} if cap is not None else {}
    if boxes:
        _move_tcp(env, side, points, DEFAULT_SPEED_MPS, rotation=rotation, settle=False, **step_options)
    else:
        _move_tcp(env, side, points, DEFAULT_SPEED_MPS, settle=False, **step_options)
    return True


def move_base(env, x, y, yaw, pelvis_z=g1.STANDING_PELVIS_Z, pitch=0.0, speed_mps=WALK_SPEED_MPS):
    """Walk (kinematically) along a collision-free path, then settle the posture."""
    for side in ("left", "right"):
        ready(env, side, walk_to={"x": x, "y": y, "yaw": yaw, "pelvis_z": pelvis_z, "pitch": pitch})
    walk = _walk(env, x, y, yaw, pelvis_z, pitch, speed_mps)
    if walk is None:
        raise SkillFailed("no base path")
    pose_at, total = walk
    t = 0.0
    while True:
        t += 1.0 / 30
        target, finished = pose_at(t)
        _tick(env, env.set_base(target))
        if finished and t >= total and math.hypot(env.base["x"] - x, env.base["y"] - y) < 0.01:
            for side in ("left", "right"):
                ready(env, side)  # the fold that suits the new stance (crouched at furniture)
            return


def _walk(env, x, y, yaw, pelvis_z=g1.STANDING_PELVIS_Z, pitch=0.0, speed_mps=WALK_SPEED_MPS):
    """The walk `move_base` takes: (pose_at(t) -> (base pose, path finished), duration), or None
    without a collision-free path."""
    path = motion.plan_base_path(env.task.key, (env.base["x"], env.base["y"]), (x, y),
                                 min(pelvis_z, env.base["pelvis_z"]))
    if path is None:
        return None
    durations = motion.segment_durations(path, speed_mps)
    start_yaw, start_z, start_pitch = env.base["yaw"], env.base["pelvis_z"], env.base.get("pitch", 0.0)
    turn = (yaw - start_yaw + math.pi) % (2 * math.pi) - math.pi
    total = max(sum(durations), abs(turn) / 0.8, abs(pelvis_z - start_z) / 0.15, 0.2)

    def pose_at(t):
        point, finished = motion.interpolate(path, durations, t)
        s = motion.smoothstep(t / total)
        return ({"x": point[0], "y": point[1], "yaw": start_yaw + turn * s,
                 "pelvis_z": start_z + (pelvis_z - start_z) * s, "pitch": start_pitch + (pitch - start_pitch) * s},
                finished)
    return pose_at, total


def _walk_poses(env, station, speed_mps, samples=20):
    """Base poses along the walk to `station`, after the start."""
    walk = _walk(env, station["x"], station["y"], station["yaw"], station["pelvis_z"], station.get("pitch", 0.0),
                 speed_mps)
    if walk is None:
        return [station]
    pose_at, total = walk
    return [pose_at(t)[0] for t in np.linspace(0.0, total, samples + 1)[1:]]


def _hand(env, side, closure, tuck_thumb=False, duration_s=HAND_TIME_S):
    start = env.grip[side]
    steps = max(1, int(duration_s * 30))
    tuck = {j: v for j, v in g1.THUMB_TUCK.items() if j.startswith(side)} if tuck_thumb else {}
    for k in range(1, steps + 1):
        env.grip[side] = start + (closure - start) * motion.smoothstep(k / steps)
        _tick(env, {**motion.hand_targets(side, env.grip[side]), **tuck})


def _object_contact_boxes(env, name, margin=0.0):
    """Authored compound grasp colliders, or the existing conservative body box.

    Carry planning still uses the full outer bounds. Compound parts keep empty
    space under a carry loop from blocking finger closure and release.
    """
    cfg = env.task.config['objects'][name]
    matrix = env.backend.object_matrix(name)
    measured = measured_articulated_box(env, name, matrix, margin)
    if measured is not None:
        return [measured]
    parts = cfg.get('collision_boxes_local') or [dict(
        center=cfg.get('bounds_offset', [0, 0, 0]), size=cfg['size'])]
    return [(matrix[:3, 3] + matrix[:3, :3] @ np.asarray(p['center'], float),
             matrix[:3, :3], np.asarray(p['size'], float) / 2 + margin) for p in parts]


def _safe_closure(env, side, target, tuck_thumb=False, obj=None, clearance=0.002):
    """The hand closure nearest `target`, moving from the current one, before the fingers
    would enter furniture or (when given) the object being grasped. Grasping is assisted:
    fingers closed into an object or a tabletop are forced apart under physics, which flings
    the object when it is let go; fingers opening into a shelf jam."""
    start = env.grip[side]
    q = dict(env.backend.joint_positions())
    base = env.backend.base_pose()
    hand = np.array(["hand" in link for link in g1.sample_links(side)])
    tuck = {j: v for j, v in g1.THUMB_TUCK.items() if j.startswith(side)} if tuck_thumb else {}

    def points(closure):
        q.update({**motion.hand_targets(side, closure), **tuck})
        return g1.collision_points(q, base, (side,))[side][hand]

    baseline = stations.penetration(env.task.key, points(start))[0]
    if obj is not None:
        boxes = _object_contact_boxes(env, obj)
    best = start
    for closure in np.linspace(start, target, 10)[1:]:
        p = points(closure)
        if stations.penetration(env.task.key, p)[0] > baseline + clearance:
            break
        if obj is not None and any(((half - np.abs((p - centre) @ rotation)).min(axis=1)).max() > clearance
                                   for centre, rotation, half in boxes):
            break
        best = float(closure)
    return best


def _thumb_tucked(env, side):
    """From the commanded targets: a thumb pressed against a held object reads as untucked."""
    return all(abs(env.targets.get(j, 0.0) - v) < 0.3 for j, v in g1.THUMB_TUCK.items() if j.startswith(side))


RELEASE_CLEARANCE_M = 0.01
RELEASE_TIME_S = 0.7


def _release(env, side, obj=None):
    """Open the hand as far as it goes without entering furniture. A tucked thumb stays
    tucked: swinging out, it reaches 9 cm toward the grasp side, into the surface below.
    Letting go of a placed object (`obj`), the fingers open slowly and only until they clear it
    by RELEASE_CLEARANCE_M: opened fully at once, they drag it round (a glass turns out of a rack
    slot with 8 mm to spare) or knock it over."""
    tuck = _thumb_tucked(env, side)
    full = _safe_closure(env, side, 0.0, tuck)
    if obj is None or env.task.config["objects"][obj].get("release_full_open", False):
        _hand(env, side, full, tuck_thumb=tuck, duration_s=RELEASE_TIME_S if obj else HAND_TIME_S)
        return
    _hand(env, side, _clearing_closure(env, side, obj, full, tuck), tuck_thumb=tuck, duration_s=RELEASE_TIME_S)


def _clearing_closure(env, side, obj, full, tuck_thumb):
    """The least opening, between the current closure and `full`, at which every finger is
    RELEASE_CLEARANCE_M clear of `obj`; `full` if none is."""
    q = dict(env.backend.joint_positions())
    base = env.backend.base_pose()
    fingers = np.array([any(f in link for f in ("index", "middle", "thumb")) for link in g1.sample_links(side)])
    tuck = {j: v for j, v in g1.THUMB_TUCK.items() if j.startswith(side)} if tuck_thumb else {}
    boxes = _object_contact_boxes(env, obj, RELEASE_CLEARANCE_M)
    for closure in np.linspace(env.grip[side], full, 12)[1:]:
        q.update({**motion.hand_targets(side, closure), **tuck})
        points = g1.collision_points(q, base, (side,))[side][fingers]
        if not any(np.any(np.all(np.abs((points - centre) @ rotation) < half, axis=1))
                   for centre, rotation, half in boxes):
            return float(closure)
    return full


FREE_ARM_CONTACT_M = 0.005  # a folded free arm pressed into furniture is pushed off its targets


def _free_arm_obstacles(env):
    """Opt-in rigid-object clearance for an empty arm, including staged jars."""
    control = getattr(getattr(env, "task", None), "spec", {}).get("control", {})
    return (_object_boxes(env) if control.get("avoid_unheld_objects")
            else measured_articulated_obstacles(env))


def _free_arm_depth(env, side, q):
    """Depth into furniture or measured unheld articulated objects.

    Used by streamed IK and waist checks: the other free hand must not drag a
    released garment when the reaching arm turns the torso.
    """
    if side in env.held:
        return 0.0
    points = g1.collision_points(q, motion.base_pose_matrix(env.base), (side,))[side]
    furniture = stations.penetration(env.task.key, points)[0]
    return max(furniture, box_penetration(points, _free_arm_obstacles(env)))


def _free_arm_clear(env, side, q):
    return _free_arm_depth(env, side, q) <= FREE_ARM_CONTACT_M


def _commanded(env, joints=None):
    """The posture the robot is driven to: the joint targets, with `joints` applied. `env.arm.q`
    holds measured positions under physics, where a free arm that furniture pushes off its
    targets would look clear."""
    return {**env.arm.q, **env.targets, **(joints or {})}


def _waist_turn_clear(env, side, waist, step_rad=0.05):
    """Turning the torso to `waist` (while `side` folds) keeps the other, folded arm out of furniture,
    or no deeper than it is now. Checked only under careful folds (see `place`, off by default):
    a long object set down at one end can need the torso turned far, and turning it straight back
    swings the folded arm into a wall next to the stance."""
    other = "right" if side == "left" else "left"
    q = _commanded(env)
    start = {j: q.get(j, 0.0) for j in waist}
    limit = max(FREE_ARM_CONTACT_M, _free_arm_depth(env, other, q))
    jump = max(abs(waist[j] - start[j]) for j in waist)
    for f in np.linspace(0.0, 1.0, max(2, int(jump / step_rad) + 1))[1:]:
        if _free_arm_depth(env, other, {**q, **{j: start[j] + (waist[j] - start[j]) * f for j in waist}}) > limit:
            return False
    return True


def _torso_back(env, joint_speed=1.2):
    """Both hands empty: turn the torso upright while both arms fold, in one checked joint-space
    move (all at once, or the arms first). The pair of folds is the first, nearest first, for which
    neither arm goes deeper into furniture or touches an object on the way. False if none does.
    Used only under careful folds (see `place`)."""
    if env.held:
        return False
    q = dict(env.arm.q)
    waist = {j: 0.0 for j in g1.WAIST}
    near = lambda fold: sum(abs(fold[j] - q.get(j, 0.0)) for j in fold)
    for left, right in sorted(((a, b) for a in g1.FOLDS["left"] for b in g1.FOLDS["right"]),
                              key=lambda pair: near(pair[0]) + near(pair[1])):
        goal = {**left, **right, **waist}
        for waypoints in ([goal], [{**left, **right}, goal]):
            if _arms_path_clear(env, waypoints):
                _joint_path(env, waypoints, joint_speed)
                return True
    return False


def _arms_path_clear(env, waypoints, step_rad=0.05):
    """Along a joint-space path (checked every `step_rad`), neither empty arm goes deeper into
    furniture than FREE_ARM_CONTACT_M (or than it is at the start) or touches an object."""
    q = dict(env.arm.q)
    boxes = _object_boxes(env)
    base = motion.base_pose_matrix(env.base)
    limit = {side: max(FREE_ARM_CONTACT_M, _free_arm_depth(env, side, q)) for side in ("left", "right")}
    for goal in waypoints:
        start = {j: q.get(j, 0.0) for j in goal}
        jump = max(abs(goal[j] - start[j]) for j in goal)
        for f in np.linspace(0.0, 1.0, max(8, int(jump / step_rad) + 1))[1:]:
            q.update({j: start[j] + (goal[j] - start[j]) * f for j in goal})
            points = g1.collision_points(q, base)
            for side in ("left", "right"):
                if stations.penetration(env.task.key, points[side])[0] > limit[side]:
                    return False
                if any(np.any(np.all(np.abs((points[side] - c) @ r) < half, axis=1)) for c, r, half in boxes):
                    return False
    return True


STREAM_TOLERANCE = (0.001, 0.01)  # IK tolerance of a paced pick's step-capped streamed carry (see _solve, pick)


def _solve(env, side, point, rotation=None, rotation_weight=0.6, commanded_seed=False, tolerance=None):
    """One streamed IK step for `side`. The torso turns with the reach and swings the other,
    folded arm along, which no path check covers: when that would drive the folded arm into
    furniture (deeper than it already is), the step holds the commanded waist and moves the
    reaching arm alone. While the other hand holds an object, the waist is always held.
    With `commanded_seed` the step starts from the torso and arm targets instead of the
    measured joints: under physics a lagging arm restarts every step from another posture,
    and the stream can drift onto the waist limits and the other elbow branch mid-path.
    `tolerance` replaces the IK's 3 mm: streamed from the targets at under 3 mm a step, the solution
    otherwise holds for a few steps and then jumps (stop-and-go)."""
    kw = {} if tolerance is None else {"tolerance": tolerance}
    if commanded_seed:
        env.arm.q.update({j: env.targets[j] for j in g1.WAIST + g1.ARM[side] if j in env.targets})
    other = "right" if side == "left" else "left"
    if other in env.held:  # the torso carries what the other hand holds: this arm moves alone
        return env.arm.solve(side, env.base, point, rotation, rotation_weight, waist=False, **kw)
    before = dict(env.arm.q)
    limit = max(FREE_ARM_CONTACT_M, _free_arm_depth(env, other, _commanded(env)))
    joints, info = env.arm.solve(side, env.base, point, rotation, rotation_weight, **kw)
    if _free_arm_depth(env, other, _commanded(env, joints)) <= limit:
        return joints, info
    env.arm.q.clear()
    env.arm.q.update(before)
    env.arm.q.update({j: env.targets[j] for j in g1.WAIST if j in env.targets})
    return env.arm.solve(side, env.base, point, rotation, rotation_weight, waist=False, **kw)


def _converge(env, side, point, rotation=None, rotation_weight=0.6, commanded_seed=False, accept_m=None,
              max_step_rad=None):
    """Solve the end point from several seeds; if the best solution is in another IK
    branch, move there by joint interpolation. Among solutions that reach the point, those
    that keep the other, folded arm out of furniture come first. Returns (joints, info).
    With `commanded_seed` the first seed and the interpolation start are the joint targets.
    With `accept_m` (off by default), the first seed's solution is kept when it reaches within
    `accept_m` with the other arm clear: no move to another IK branch, whose joint interpolation
    swings a long held object (or a bag into a shelf) on the way."""
    other = "right" if side == "left" else "left"
    waist = other not in env.held
    current = _commanded(env) if commanded_seed else env.arm.q
    seeds = [current, {**current, **g1.HOME}] + [dict(q) for q in env.__dict__.get("_seed_postures", [])]
    if not waist:
        seeds = [{**seed, **{j: current.get(j, 0.0) for j in g1.WAIST}} for seed in seeds]
    best = None
    for seed in seeds:
        trial = motion.ArmTracker(seed)
        joints, info = trial.solve(side, env.base, point, rotation, rotation_weight, iterations=150, waist=waist)
        clear = _free_arm_clear(env, other, _commanded(env, joints))
        key = (info["position_error_m"] > 0.01, not clear, info["position_error_m"])
        if best is None or key < best[2]:
            best = (joints, info, key)
        if clear and info["position_error_m"] < 0.005:
            break
        if accept_m is not None and seed is seeds[0] and clear and info["position_error_m"] <= accept_m:
            best = (joints, info, key)
            break
    joints, info, _ = best
    jump = max(abs(joints[j] - current.get(j, 0.0)) for j in joints)
    if jump > (min(0.05, max_step_rad) if max_step_rad is not None else 0.05):
        start = {j: current.get(j, 0.0) for j in joints}
        steps = max(3, int(30 * jump / 1.2))  # about 1.2 rad/s
        if max_step_rad is not None:
            steps = max(steps, int(math.ceil(1.5 * jump / max_step_rad)))
        for k in range(1, steps + 1):
            s = motion.smoothstep(k / steps)
            _tick(env, {j: start[j] + (joints[j] - start[j]) * s for j in joints})
    env.arm.q.update(joints)
    return joints, info


def _settle(env, side, position, joints, tolerance=0.008, timeout_s=1.5):
    """Hold the final joint targets until the grasp center arrives; False if it never does."""
    for _ in range(int(timeout_s * 30)):
        if np.linalg.norm(np.asarray(env.tcp_pose(side)["position"]) - position) < tolerance:
            return True
        _tick(env, joints)
    return False


def _move_tcp(env, side, points, speeds, rotation=None, settle=True, commanded_seed=False, max_step_rad=None):
    """Grasp center through `points`; optionally cap streamed and final joint steps."""
    commanded_seed = commanded_seed or max_step_rad is not None
    durations = motion.segment_durations(points, speeds)
    total, t = sum(durations), 0.0
    while True:
        t += 1.0 / 30
        point, finished = motion.interpolate(points, durations, t)
        r = rotation(min(t / total, 1.0)) if callable(rotation) else rotation
        joints, info = _solve(env, side, point, r, commanded_seed=commanded_seed)
        if max_step_rad is not None:
            _spread(env, joints, max_step_rad)
        _tick(env, joints)
        if finished:
            if info["position_error_m"] > 0.01:  # converge fully at the end point before judging
                step_options = {"max_step_rad": max_step_rad} if max_step_rad is not None else {}
                joints, info = _converge(env, side, point, r, commanded_seed=commanded_seed,
                                         **step_options)
            if settle and (info["position_error_m"] > 0.01 or not _settle(env, side, point, joints)):
                raise SkillFailed(f"{side} hand could not reach {np.round(point, 3).tolist()}")
            return


APPROACH_SPEED_MPS = 0.10
PLACE_TOLERANCE_M = 0.02  # release once the held object is this close to its goal
CLOSE_ENOUGH = 0.6  # of the grasp distance: stop here so fingers do not shove the object


def _approach(env, side, name, pre, target, speed_mps, rotation, commanded_seed=False):
    """Final grasp approach: stop as soon as the grasp centre is close to the object.

    Under physics, open fingers that keep going push the object away; stopping
    within grasp distance is what a closing hand needs."""
    durations = motion.segment_durations([pre, target], speed_mps)
    t = 0.0
    while True:
        t += 1.0 / 30
        point, finished = motion.interpolate([pre, target], durations, t)
        joints, _ = _solve(env, side, point, rotation, commanded_seed=commanded_seed)
        _tick(env, joints)
        contact_stop = getattr(env.task.native, "stop_grasp_approach", None)
        if contact_stop is not None and contact_stop(env, name):
            return
        tcp = np.asarray(env.tcp_pose(side)["position"])
        if not env.task.config["objects"][name].get("grasp_approach_target_only", False) and env._distance_to_object(name, tcp) <= CLOSE_ENOUGH * env.grasp_distance:
            return
        if finished:
            _settle(env, side, target, joints)
            return


def _carry(env, side, object_points, speeds, orientation, tolerance=0.01, home_in_m=None, commanded_seed=False,
           steady=False, max_step_rad=None, ik_tolerance=None):
    """Move the held object through `object_points`; `orientation(progress)` gives its quaternion.
    `tolerance` is how close the end point must be reached (tight for placing, loose for tucking in);
    with `home_in_m`, the object is then brought that close horizontally if the arm can (placing).
    With `commanded_seed` the IK streams from the joint targets (see _solve).
    ``steady`` (off by default) streams the IK from the joint targets as well and keeps the IK
    branch at the end point when it reaches within `tolerance` (see `_converge`).
    With `max_step_rad` (opt-in), the IK streams from the commanded posture and a step that would move a
    joint further than that in one control period is spread over several (`_spread`).
    `ik_tolerance` replaces the streamed IK's tolerance (see _solve)."""
    commanded_seed = commanded_seed or steady or max_step_rad is not None
    name, relative = env.held[side]
    inverse = np.linalg.inv(relative)
    tcp_local = np.append(g1.TCP_OFFSET[side], 1.0)
    durations = motion.segment_durations(object_points, speeds)
    total, t = sum(durations), 0.0
    while True:
        t += 1.0 / 30
        point, finished = motion.interpolate(object_points, durations, t)
        palm = pose_matrix(point, orientation(min(t / total, 1.0))) @ inverse
        tcp = (palm @ tcp_local)[:3]
        joints, info = _solve(env, side, tcp, palm[:3, :3], rotation_weight=0.8,
                              commanded_seed=commanded_seed or max_step_rad is not None,
                              tolerance=ik_tolerance)
        if max_step_rad is not None:
            _spread(env, joints, max_step_rad)
        _tick(env, joints)
        if finished:
            keep = tolerance if steady else None
            if info["position_error_m"] > 0.01:
                joints, info = _converge(env, side, tcp, palm[:3, :3], rotation_weight=0.8,
                                         commanded_seed=commanded_seed, accept_m=keep,
                                         max_step_rad=max_step_rad)
            if info["position_error_m"] > tolerance:
                # The stance planner accepts some hand-rotation error; trade rotation for position like it does.
                joints, info = _converge(env, side, tcp, palm[:3, :3], rotation_weight=0.3,
                                         commanded_seed=commanded_seed, accept_m=keep,
                                         max_step_rad=max_step_rad)
            if info["position_error_m"] > tolerance or not _settle(env, side, tcp, joints, max(tolerance, 0.008)):
                raise SkillFailed(f"could not carry {name} to {np.round(point, 3).tolist()}")
            if home_in_m is not None:
                _home_in(env, side, name, point, tcp, palm[:3, :3], home_in_m,
                         commanded_seed=commanded_seed, max_step_rad=max_step_rad)
            return


def _spread(env, goal, max_step_rad):
    """Lead up to joint targets `goal` over as many control periods as keep every joint's step under
    `max_step_rad` (the path waits meanwhile). Near joint limits streamed IK can switch posture between two
    steps; commanded at once, the switch whips the arm and what it holds."""
    start = {j: env.targets.get(j, env.arm.q.get(j, 0.0)) for j in goal}
    steps = int(math.ceil(max(abs(goal[j] - start[j]) for j in goal) / max_step_rad))
    for k in range(1, steps):
        _tick(env, {j: start[j] + (goal[j] - start[j]) * k / steps for j in goal})


HOME_IN_M = 0.003  # a rack slot or cup pad leaves millimetres around the object
HOME_IN_GAIN = 0.3
HOME_IN_MAX_M = 0.02


def _home_in(env, side, name, goal, tcp, rotation, within_m, timeout_s=1.0, commanded_seed=False,
             max_step_rad=None):
    """Hold the end pose until the object is within `within_m` of `goal` horizontally, moving
    the hand target by part of the remaining error each step. Under physics the arm lags and
    sags, and the object would be let go of anywhere within the placing tolerance (2 cm). Height
    is left alone, so the object is never pressed into what it is set on."""
    target = np.asarray(tcp, float).copy()
    for _ in range(int(timeout_s * 30)):
        error = np.asarray(goal, float) - env.backend.object_matrix(name)[:3, 3]
        error[2] = 0.0
        if np.linalg.norm(error) <= within_m:
            return
        offset = target + HOME_IN_GAIN * error - tcp
        if np.linalg.norm(offset) > HOME_IN_MAX_M:
            offset *= HOME_IN_MAX_M / np.linalg.norm(offset)
        target = tcp + offset
        joints, _ = _solve(env, side, target, rotation, rotation_weight=0.8,
                           commanded_seed=commanded_seed or max_step_rad is not None)
        if max_step_rad is not None:
            _spread(env, joints, max_step_rad)
        _tick(env, joints)


def _carry_pose(env, side, level_q, start, height_m=None):
    """Path from `start` (the lifted object) to a pose for walking: held level, close in front
    of the body, as high as the arm allows. Crouched at a table, a pose in front of the body
    can be below the tabletop the object came from; such poses, and paths that cut through
    furniture on the way, are skipped (higher ones are tried first when that happens)."""
    name, relative = env.held[side]
    heading = np.array([math.cos(env.base["yaw"]), math.sin(env.base["yaw"])])
    lateral = np.array([-heading[1], heading[0]]) * (1 if side == "left" else -1)
    tcp_local = np.append(g1.TCP_OFFSET[side], 1.0)
    at_start = _object_overlaps(env, name, pose_matrix(start, level_q))
    fallback = None
    heights = (0.20, 0.26, 0.32, 0.14, 0.08) if height_m is None else (float(height_m) - env.base["pelvis_z"],)
    for up in heights:
        for forward in (0.30, 0.36, 0.24):
            for side_offset in (0.18, 0.12):
                xy = np.array([env.base["x"], env.base["y"]]) + forward * heading + side_offset * lateral
                point = np.array([xy[0], xy[1], env.base["pelvis_z"] + up])
                palm = pose_matrix(point, level_q) @ np.linalg.inv(relative)
                trial = motion.ArmTracker(env.arm.q)
                _, info = trial.solve(side, env.base, (palm @ tcp_local)[:3], palm[:3, :3], 0.8, iterations=80,
                                      waist=("right" if side == "left" else "left") not in env.held)
                if info["position_error_m"] >= 0.01 or info.get("rotation_error_rad", 0) >= 0.1:
                    continue
                # Pull back at the lifted height first, then settle to the carrying height.
                path = _dedupe([start, [point[0], point[1], max(start[2], point[2])], point])
                fallback = fallback or path
                length = sum(np.linalg.norm(b - a) for a, b in zip(path, path[1:]))
                samples = [a + (b - a) * f for a, b in zip(path, path[1:])
                           for f in np.linspace(0, 1, max(2, int(length / PATH_SAMPLE_M)))]
                if all(_object_overlap(env, name, pose_matrix(p, level_q), beyond=at_start) <= PLACE_CLEARANCE_M
                       for p in samples):
                    return path[1:]
    if fallback is None:
        raise SkillFailed(f"no comfortable carrying pose for {name}")
    return fallback[1:]


def _object_box(env, name):
    """World center and height of an object's bounding box."""
    cfg = env.task.config["objects"][name]
    m = env.backend.object_matrix(name)
    center = m[:3, 3] + m[:3, :3] @ np.asarray(cfg.get("bounds_offset", [0, 0, 0]), float)
    height = float(np.abs(m[2, :3]) @ np.asarray(cfg["size"], float))
    return center, height


def _yaw(quat):
    r = quat_to_matrix(quat)
    return math.atan2(r[1, 0], r[0, 0])


def _pick_setting(env, name):
    """A task's pick setting, from the `pick` block of its config/benchmark.json (None if unset):
      ik_seed  "commanded" streams the approach to the object from the joint targets (see _solve)
      reach_speed_mps  minimum empty-hand travel speed; final approach and held transport keep speed_mps"""
    return getattr(env.task, "spec", {}).get("pick", {}).get(name)


def _carry_step_setting(env):
    """A task's carried-object step cap, from the `carry` block of its config/benchmark.json (None if unset):
      max_step_rad  streams the post-pick lift/carry from the joint targets and spreads any joint step larger
                    than this over several control periods (see _spread)"""
    return getattr(env.task, "spec", {}).get("carry", {}).get("max_step_rad")


def pick(env, object, speed_mps=DEFAULT_SPEED_MPS, side=None, place_hint=None, fixed_base=False, grasp_kind=None,
         carry_height_m=None, lift_only=False, shape_steps=None, lift_m=None, carry_orientation_wxyz=None,
         lift_speed_mps=None):
    """Grasp `object`. With `place_hint` ({"position", "orientation_wxyz"}) a top-down
    grasp is rotated so the object can later be set down in that orientation with
    the hand pointing straight ahead. ``fixed_base`` searches grasps at the current
    stance only, respecting the locked waist when the other hand carries an object.
    ``grasp_kind`` can request a side grip (``forward``) for a tall object.
    ``lift_only`` (or the object configuration ``pick_lift_only``) leaves the
    object above its grasp position instead of tucking it toward the torso.
    ``shape_steps`` (the pick before a carry turn, see _turn_setting) lifts with shaped targets
    streamed from the joint targets and leaves the shaping on for the turned placing.
    ``lift_m`` replaces the LIFT_M lift (an object turned right after the pick).
    ``carry_orientation_wxyz`` (off by default) then turns the held object to that
    orientation and carries it that way (see `_turn_for_carry`).
    ``lift_speed_mps`` (default ``speed_mps``) paces the lift alone; the rest of the carry keeps ``speed_mps``.
    With it and the task's carry step cap, the lift and tuck stream to STREAM_TOLERANCE (slow, they go stop-and-go)."""
    if object in (n for n, _ in env.held.values()):
        raise SkillFailed(f"{object} is already held")
    if side is not None and side not in ("left", "right"):
        raise SkillFailed("side must be left or right")
    if side in env.held:
        raise SkillFailed(f"{side} hand is already holding {env.held[side][0]}")
    obj = env.backend.object_matrix(object)
    center, height = _object_box(env, object)
    cfg = env.task.config['objects'][object]
    if 'grasp_center_local' in cfg:
        center = (obj @ np.append(cfg['grasp_center_local'], 1.0))[:3]
        height = float(cfg['grasp_height_m'])
    top = center + [0, 0, height / 2 + 0.03]  # top-down: fingertips just reach the top face
    if "grasp_tcp_target_local" in cfg:
        top = (obj @ np.append(cfg["grasp_tcp_target_local"], 1.0))[:3]
    tall = height >= 0.06                      # tall objects are grasped from the side at mid-height
    sides = (side,) if side else tuple(s for s in ("left", "right") if s not in env.held)
    if not sides:
        raise SkillFailed("both hands are full")
    # First choice: a flat hand hovering just above the top (thumb tucked). Nothing of the
    # hand touches the object before it attaches, so under physics it cannot be shoved away;
    # open fingers approaching from the side poke the object 4-10 cm before the grasp centre arrives.
    hover = center + [0, 0, height / 2 + PALM_DOWN_HOVER_M]
    options = [("palm_down", hover, None)]
    aligned = place_hint is not None and place_hint.get("orientation_wxyz") is not None \
        and not place_hint.get("yaw_free")
    if aligned:
        # Choose the hand heading so the object reaches its goal yaw with the hand pointing ahead.
        goal = np.asarray(place_hint["position"], float)
        ahead = stations.plan_station(env.task.key, goal + [0, 0, 0.05], sides=sides)
        heading = ahead["yaw"] if ahead else math.atan2(goal[1] - env.base["y"], goal[0] - env.base["x"])
        hand_yaw = heading - (_yaw(place_hint["orientation_wxyz"]) - _yaw(motion.matrix_pose(obj)["orientation_wxyz"]))
        options.append(("forward", center, hand_yaw) if tall else ("top_down", top, hand_yaw))
    # A side grasp at the neck of a tall object keeps the hand outside a rack slot the object
    # slides into lengthwise (a bottle laid in a wine rack).
    neck = center + [0, 0, max(height / 2 - 0.04, 0.0)]
    if aligned and tall:
        options.append(("forward", neck, hand_yaw))
    if tall:
        options += [("forward", center, None), ("forward", neck, None), (None, center, None)]
    options += [("top_down", top, None), (None, top, None)]
    if grasp_kind=='forward' and not tall:
        options.append(('forward',center,None))
    if "grasp_yaw_local_deg" in cfg:
        fixed_yaw = _yaw(motion.matrix_pose(obj)["orientation_wxyz"]) + math.radians(cfg["grasp_yaw_local_deg"])
        options = [(kind, candidate, fixed_yaw if kind is not None else None) for kind, candidate, _ in options]
    if grasp_kind is not None:
        if grasp_kind not in ("palm_down", "forward", "top_down"):
            raise SkillFailed("grasp_kind must be palm_down, forward or top_down")
        options = [option for option in options if option[0] == grasp_kind]
    # Check grasps against the placing pose only for goals inside something (bin, cabinet, rack
    # slot), whose way in the grasp decides. On open surfaces the check is too coarse (`place`
    # finds more ways than it does) and would trade the flat hover grasp for side grasps, whose
    # open fingers shove objects under physics.
    check = CHECK_GRASPS and place_hint is not None and _enclosed(env, object, place_hint)
    station, first = None, None
    for kind, candidate, hand_yaw in options:
        try:
            if fixed_base:
                from .process_skills import fixed_grasp_station
                found = fixed_grasp_station(env, candidate, sides, kind, hand_yaw)
            elif hand_yaw is None:
                found = _station(env, candidate, sides=sides, kinds=(kind,))
            else:
                found = _station(env, candidate, sides=sides, fallback=False,
                                 rotation=stations.hand_rotation(kind, hand_yaw, sides[0]))
                found = {**found, "grasp": kind, "hand_yaw": hand_yaw}
        except SkillFailed:
            continue
        first = first or (found, candidate)
        if check and not _placeable(env, object, obj, candidate, found, place_hint, path=True):
            continue
        station, target = found, candidate
        break
    if station is None and first is not None:
        station, target = first  # no grasp passed the placing check: the first feasible one
    if station is None:
        raise SkillFailed(f"no collision-free stance can grasp {object}")
    side = station["side"]
    if not fixed_base:
        move_base(env, station["x"], station["y"], station["yaw"], station["pelvis_z"], station["pitch"])
    rotation = None if station.get("grasp") is None else stations.hand_rotation(
        station["grasp"], station.get("hand_yaw", station["yaw"]), side)
    hand_heading = station.get("hand_yaw", station["yaw"])
    heading = np.array([math.cos(hand_heading), math.sin(hand_heading), 0.0])
    pre = target - 0.10 * heading if station.get("grasp") == "forward" else target + [0, 0, 0.10]
    start = np.asarray(env.tcp_pose(side)["position"])
    # Rise vertically first, cross over at that height, then descend: never sweep through furniture.
    cruise = max(start[2], pre[2], target[2]) + 0.03
    flat = station.get("grasp") == "palm_down"
    commanded = _pick_setting(env, "ik_seed") == "commanded"
    _hand(env, side, 0.0, tuck_thumb=flat)
    reach_speed = max(speed_mps, float(_pick_setting(env, "reach_speed_mps") or speed_mps))
    _move_tcp(env, side, [start, [start[0], start[1], cruise], [pre[0], pre[1], cruise], pre], reach_speed, rotation,
              settle=False, commanded_seed=commanded)
    approach_speed = min(speed_mps, APPROACH_SPEED_MPS, float(cfg.get('grasp_approach_speed_mps', APPROACH_SPEED_MPS)))
    _approach(env, side, object, pre, target, approach_speed, rotation, commanded_seed=commanded)
    closure = float(cfg.get("grasp_contact_closure", cfg.get("grasp_max_closure", 1.0)))
    if cfg.get("physical_grasp", False) and hasattr(env.backend, "has_grasp_contact"):
        # Furniture still bounds closure; the dynamic plate stops the fingers through contact.
        target_closure = _safe_closure(env, side, closure, flat)
        for step_closure in np.linspace(env.grip[side], target_closure, 16)[1:]:
            _hand(env, side, float(step_closure), tuck_thumb=flat, duration_s=0.1)
            if env.backend.has_grasp_contact(side, object):
                break
        contact_search = getattr(env.task.native, "seek_grasp_contact", None)
        if contact_search is not None:
            contact_search(env, side, object, rotation, commanded)
    else:
        _hand(env, side, _safe_closure(env, side, closure, flat, obj=object), tuck_thumb=flat)
    if env.attach(side) != object:
        if side in env.held:
            env.detach(side)
        _release(env, side)
        raise SkillFailed(f"{object} not within grasp distance")
    # Lift, back out of any shelf, and tuck the object in for walking.
    pose = env.backend.object_matrix(object)
    level = motion.yaw_only(motion.matrix_pose(pose)["orientation_wxyz"])
    start_q = motion.matrix_pose(pose)["orientation_wxyz"]
    lifted = pose[:3, 3] + [0, 0, LIFT_M]
    if lift_m is not None:
        lifted = pose[:3, 3] + [0, 0, float(lift_m)]
    points = [pose[:3, 3], lifted]
    if not (lift_only or cfg.get("pick_lift_only",False)):
        if station.get("grasp") == "forward":
            points.append(lifted - 0.12 * heading)
        points += _carry_pose(env, side, level, points[-1], carry_height_m)
    if shape_steps:
        _start_shaping(env, side, shape_steps)
    try:
        speeds = speed_mps if lift_speed_mps is None else [float(lift_speed_mps)] + [speed_mps] * (len(points) - 2)
        _carry(env, side, points, speeds, lambda s: motion.slerp(start_q, level, min(1.0, 3 * s)), tolerance=0.04,
               commanded_seed=bool(shape_steps) or commanded, max_step_rad=_carry_step_setting(env),
               ik_tolerance=STREAM_TOLERANCE if lift_speed_mps is not None and _carry_step_setting(env) else None)
    except SkillFailed:
        env.__dict__.pop("_shaper", None)
        raise
    if carry_orientation_wxyz is not None:
        _turn_for_carry(env, side, object, carry_orientation_wxyz)


CARRY_TURN_CHECK_DEG = 5.0


def _turn_for_carry(env, side, name, goal_q):
    """Turn the held object in place, about the grasp, to `goal_q` (its orientation at the goal) and
    carry it that way: a long object hanging below the hand otherwise reaches the floor and the
    knees when the robot crouches on the way. Skipped (event `carry_turn_blocked`) if a turned pose
    on the way enters furniture or the floor. The turn eases in and out (peak TURN_RATE_RAD_S)."""
    now = env.backend.object_matrix(name)
    start_q = motion.matrix_pose(now)["orientation_wxyz"]
    cfg = env.task.config["objects"][name]
    half = np.asarray(cfg["size"], float) / 2
    offset = np.asarray(cfg.get("bounds_offset", [0, 0, 0]), float)
    steps = max(2, int(math.ceil(math.degrees(_angle(start_q, goal_q)) / CARRY_TURN_CHECK_DEG)))
    for s in np.linspace(0.0, 1.0, steps + 1)[1:]:
        m = pose_matrix(now[:3, 3], motion.slerp(start_q, goal_q, s))
        low = (m[:3, 3] + m[:3, :3] @ offset)[2] - np.abs(m[2, :3]) @ half
        if _object_overlap(env, name, m) > PLACE_CLEARANCE_M or low < 0.0:
            env.recorder.event(env.elapsed, "carry_turn_blocked", object=name, at=float(s))
            return
    duration = max(0.5, 1.5 * _angle(start_q, goal_q) / TURN_RATE_RAD_S)
    p = now[:3, 3]
    _carry(env, side, [p, p + [0.0, 0.0, 0.002]], 0.002 / duration,
           lambda s: motion.slerp(start_q, goal_q, motion.smoothstep(s)), tolerance=0.04)


# Off: under physics the check traded the flat hover grasp for side grasps, whose open fingers
# shove the object (glass into the cabinet 2/3 -> 0/3, magazine B pick failures in phys15),
# and it fixed no physics failure (toys, wine A). Kept for the kinematic backend experiments.
CHECK_GRASPS = False


def _enclosed(env, name, hint, reach_m=0.12, rise_m=0.05):
    """True if furniture next to the goal rises above the placed object's top: a bin, a
    cabinet, a rack slot. There, how the object is held decides whether it can go in."""
    cfg = env.task.config["objects"][name]
    r = quat_to_matrix(hint["orientation_wxyz"])
    half = np.abs(r) @ (np.asarray(cfg["size"], float) / 2)
    centre = np.asarray(hint["position"], float) + r @ np.asarray(cfg.get("bounds_offset", [0, 0, 0]), float)
    top = centre[2] + half[2]
    for box in stations.obstacles(env.task.key):
        lo, hi = np.asarray(box["min"]), np.asarray(box["max"])
        gap = np.maximum(np.maximum(lo[:2] - (centre[:2] + half[:2]), (centre[:2] - half[:2]) - hi[:2]), 0.0)
        if np.linalg.norm(gap) < reach_m and hi[2] > top + rise_m and lo[2] < top + 0.3:
            return True
    return False


def _placeable(env, name, obj, tcp, station, hint, path=False):
    """Could an object grasped this way be set down at the hint pose from some stance? A flat
    hand on a bottle's top, for one, ends up pushing into the rack slot the bottle lies in."""
    kind = station.get("grasp")
    if kind is None or hint.get("orientation_wxyz") is None:
        return True  # free hand orientation: nothing to check before grasping
    side = station["side"]
    r = stations.hand_rotation(kind, station.get("hand_yaw", station["yaw"]), side)
    palm = np.eye(4)
    palm[:3, :3], palm[:3, 3] = r, np.asarray(tcp, float) - r @ np.asarray(g1.TCP_OFFSET[side])
    relative = np.linalg.inv(palm) @ obj
    goal_p = np.asarray(hint["position"], float) + [0, 0, RELEASE_HEIGHT_M]
    other_free = not any(s in env.held for s in ("left", "right") if s != side)
    # The headings `place` may use, least turning first (as it orders them), at most a few.
    now_q = motion.matrix_pose(obj)["orientation_wxyz"]
    turning = lambda q: abs((_yaw(q) - _yaw(now_q) + math.pi) % (2 * math.pi) - math.pi)
    headings = sorted((_turn(hint["orientation_wxyz"], d) for d in hint.get("yaw_options_deg") or (0,)),
                      key=turning)[:2 if path else 4]  # path probes are costly (a bin took 15 min)
    for goal_q in headings:
        palm_goal = pose_matrix(goal_p, goal_q) @ np.linalg.inv(relative)
        tcp_goal = (palm_goal @ np.append(g1.TCP_OFFSET[side], 1.0))[:3]

        def path_clear(st, goal_q=goal_q):
            # The way in, not just the final pose: reaching into a bin, the forearm of a flat hand
            # lies across the rim. Planned from above the goal (the carrying pose is not known yet).
            return _plan_placing(env, side, name, goal_p + [0, 0, 0.25], goal_p, motion.yaw_only(goal_q), goal_q,
                                 "from_above", None, DEFAULT_SPEED_MPS, None, base=st, probe=True,
                                 relative=relative) is not None

        if stations.plan_station(env.task.key, tcp_goal, sides=(side,), rotation=palm_goal[:3, :3],
                                 prefer_xy=(station["x"], station["y"]), check_free=other_free,
                                 accept=path_clear if path else None, accept_limit=3) is not None:
            return True
    return False


def _turn(quat, degrees):
    half = math.radians(degrees) / 2
    w1, z1 = math.cos(half), math.sin(half)
    w, x, y, z = quat
    return [w1 * w - z1 * z, w1 * x - z1 * y, w1 * y + z1 * x, w1 * z + z1 * w]


def place(env, object, position, orientation_wxyz=None, approach="from_above", via=None,
          speed_mps=DEFAULT_SPEED_MPS, near_target=None, keep_level=True, yaw_options_deg=(0,), yaw_fallback_deg=(), release=True,
          carry_yaw_deg=None, lift_m=None, careful_folds=False, ik_seed=None, handover=None, clears_objects=False):
    """Set the held object down at `position`. `yaw_options_deg` lists headings (offsets
    about world Z from `orientation_wxyz`) that are equally acceptable; the one the
    hand reaches with the least turning is used. `yaw_fallback_deg` (still acceptable,
    but with less margin) are tried after them. With ``release=False``, finish
    the same collision-checked transport while retaining the grasp for tool use.
    With ``clears_objects`` (a task's opt-in ``expert.clear_placed_objects``), carries and
    placing paths clear not only static furniture but movable objects already set down.
    With ``careful_folds`` (off by default), free arms fold carefully from the release on, for the
    rest of the episode: the torso turns back upright only where that keeps the other, folded arm
    out of furniture (see `_waist_turn_clear`), else both arms fold while it turns back (see
    `_torso_back`), else it stays turned; and a hand that cannot fold backs off toward the chest
    before rising (see `_retreat_hand`). With ``ik_seed="commanded"`` (off by default) the final
    carry onto the goal is ``steady`` (see `_carry`). A task's ``place.max_step_rad``
    optionally caps final Cartesian transport independently of pick/carry pacing.
    The task's ``place.empty_speed_mps`` and ``empty_joint_speed_rad_s`` optionally
    pace the post-release retreat and fold when neither hand holds an object.
    With ``carry_yaw_deg``, the object is carried turned by that many degrees about the
    vertical, from the current stance: it turns in place, keeps that heading on the way
    and turns back where the final approach starts; ``lift_m`` then replaces LIFT_M as the
    height above the goal where it turns back and starts down.
    With ``handover`` (a task's opt-in settings, see handover.py), the other hand first takes
    the object over, turned upside down; it is carried as held (not levelled) and set down
    at the goal heading the receiving grasp was planned for."""
    side = next((s for s, (n, _) in env.held.items() if n == object), None)
    if side is None:
        raise SkillFailed(f"{object} is not held")
    retreat_back_m = None
    max_step_rad = getattr(env.task, "spec", {}).get("place", {}).get("max_step_rad")
    if handover:
        if orientation_wxyz is None:  # the receiving hold is defined at the goal pose: no default to fall back on
            raise SkillFailed(f"handover of {object} needs orientation_wxyz (the goal orientation)")
        from .handover import hand_over, settings
        side, yaw_options_deg = hand_over(env, side, object, position, orientation_wxyz,
                                          list(yaw_options_deg) + list(yaw_fallback_deg), handover)
        yaw_fallback_deg, keep_level = (), False
        retreat_back_m, max_step_rad = settings(handover)["retreat_back_m"], settings(handover)["carry_max_step_rad"]
    goal = np.asarray(position, float) + [0, 0, RELEASE_HEIGHT_M]
    # Stand where the hand can reach the pose this grasp needs at the goal.
    _, relative = env.held[side]
    now_q = motion.matrix_pose(env.backend.object_matrix(object))["orientation_wxyz"]
    # Turned edge-on to clear furniture on the way here: set it down the way it was carried before.
    now_q = _turn(now_q, -env.__dict__.get("_carry_turns", {}).pop(object, 0))
    base_q = orientation_wxyz or now_q
    turning = lambda q: abs((_yaw(q) - _yaw(now_q) + math.pi) % (2 * math.pi) - math.pi)
    candidates = (sorted((_turn(base_q, d) for d in yaw_options_deg), key=turning)
                  + sorted((_turn(base_q, d) for d in yaw_fallback_deg), key=turning))
    if carry_yaw_deg:
        points, turn, inward = _place_turned(env, side, object, goal, candidates, float(carry_yaw_deg), approach,
                                             via, speed_mps, near_target, lift_m, clears_objects=clears_objects)
        if release:
            _let_go(env, side, object, points, turn, inward, speed_mps, careful_folds=careful_folds)
        return
    station = None
    walk_placed = _walk_placed_columns(env, object) if clears_objects else ()

    def path_from(goal_q):
        """A stance qualifies only if the object can be carried in from there: next to a
        cabinet, its side wall can be in the way although the goal pose itself is reachable."""
        def accept(st):
            start = motion.base_pose_matrix(st) @ _stance_carry(env, side, object, st, placed=walk_placed)
            start_q = motion.matrix_pose(start)["orientation_wxyz"]
            carry_q = motion.yaw_only(start_q) if keep_level else start_q
            return _plan_placing(env, side, object, start[:3, 3], goal, carry_q, goal_q, approach, via, speed_mps,
                                 near_target, base=st, probe=True, clears_objects=clears_objects) is not None
        return accept

    for goal_q_world in candidates:
        palm_goal = pose_matrix(goal, goal_q_world) @ np.linalg.inv(relative)
        tcp_goal = (palm_goal @ np.append(g1.TCP_OFFSET[side], 1.0))[:3]
        try:
            station = _station(env, tcp_goal, sides=(side,), rotation=palm_goal[:3, :3],
                               fallback=goal_q_world is candidates[-1], accept=path_from(goal_q_world))
            orientation_wxyz = goal_q_world
            break
        except SkillFailed:
            if goal_q_world is candidates[-1]:
                raise
    vetted = None  # where the object sits relative to the body in the stance's vetted placing path
    if any(abs(station[k] - env.base[k]) > 0.02 for k in ("x", "y", "pelvis_z")) or abs(station["yaw"] - env.base["yaw"]) > 0.05:
        walk_speed = min(WALK_SPEED_MPS * 1.5, max(0.12, speed_mps))
        extra_walk = _placed_boxes(env, object) if clears_objects else ()
        vetted = _stance_carry(env, side, object, station, placed=walk_placed)
        _clear_for_stance(env, side, object, station, speed_mps, walk_speed, placed=walk_placed, extra=extra_walk)
        move_base(env, station["x"], station["y"], station["yaw"], station["pelvis_z"], station["pitch"],
                  speed_mps=walk_speed)

    def plan(fallback):
        # Orientation is read after walking: the held object turned with the body.
        current = env.backend.object_matrix(object)
        start_q = motion.matrix_pose(current)["orientation_wxyz"]
        carry_q = motion.yaw_only(start_q) if keep_level else start_q
        return _plan_placing(env, side, object, current[:3, 3], goal, carry_q, orientation_wxyz or start_q, approach,
                             via, speed_mps, near_target, fallback=fallback, clears_objects=clears_objects)

    planned = plan(fallback=vetted is None)
    if planned is None and vetted is not None:
        # The object was raised to clear furniture on the walk; the stance was vetted with it
        # where it was. Bring it back there (if that is clear here) and plan again.
        _restore_carry(env, side, object, vetted, speed_mps,
                       extra=_placed_boxes(env, object) if clears_objects else ())
        planned = plan(fallback=True)
    if planned is None:
        raise SkillFailed(f"no collision-free placing path for {object} around placed objects")
    points, turn, inward, speeds, orientation, joints = planned
    if joints:  # planned around furniture to where the final insertion starts
        _follow_joints(env, joints)
    _carry(env, side, points, speeds, orientation, tolerance=PLACE_TOLERANCE_M, home_in_m=HOME_IN_M,
           steady=ik_seed == "commanded", max_step_rad=max_step_rad)
    if not release:
        return
    _let_go(env, side, object, points, turn, inward, speed_mps, careful_folds=careful_folds,
            retreat_back_m=retreat_back_m)


def _let_go(env, side, object, points, turn, inward, speed_mps, careful_folds=False, retreat_back_m=None):
    env.detach(side)
    _release(env, side, obj=object)
    tcp = np.asarray(env.tcp_pose(side)["position"])
    # Opt-in per object (`release_lift_m`): rise this far before backing out, so fingers that ended
    # beside or over the object (stood up from lying, a cap under a flat hand) do not drag it out.
    lift = float(env.task.config["objects"][object].get("release_lift_m", 0.01))
    if inward is None and retreat_back_m:
        # Opt-in (handover settings): back toward the robot first, out from under what is over the
        # goal (a drawer's inner plate), then rise.
        toward = np.array([env.base["x"], env.base["y"]]) - tcp[:2]
        toward = np.append(toward / (np.linalg.norm(toward) or 1.0), 0.0)
        back = tcp + [0, 0, 0.01] + float(retreat_back_m) * toward
        retreat = [tcp, back, back + [0, 0, 0.12]]
    elif inward is None:
        retreat = [tcp, tcp + [0, 0, 0.08]]
    else:  # back out the way the object went in, then rise
        out = tcp + [0, 0, lift] - np.linalg.norm(points[-1][:2] - points[turn][:2]) * inward
        retreat = [tcp, tcp + [0, 0, lift], out, out + [0, 0, 0.06]]
    release_rotation = (env.backend.link_pose(g1.PALM[side])[:3, :3]
                        if (env.task.config['objects'][object].get('release_keep_orientation', False)
                            or env.task.config['objects'][object].get('fold_joints')) else None)
    # Only empty hands may use task-selected retreat pacing. A load in the
    # opposite hand keeps the original speeds to avoid shaking its grasp.
    pacing = getattr(env.task, "spec", {}).get("place", {}) if not env.held else {}
    empty_speed = max(speed_mps, float(pacing.get("empty_speed_mps", speed_mps)))
    joint_speed = max(1.2, float(pacing.get("empty_joint_speed_rad_s", 1.2)))
    _move_tcp(env, side, retreat, empty_speed, rotation=release_rotation, settle=False)
    if careful_folds:  # for the rest of this episode (the environment, and its __dict__, outlive it)
        env.__dict__["_careful_folds"] = env.recorder
    ready(env, side, joint_speed=joint_speed)


TURN_CHECK_DEG = 3.0
TURN_TRACK_M = 0.01
TURN_HOLD_GAIN = 1.0


def _turn_setting(env, name, default=None):
    """A task's carry-turn setting, from the `carry_turn` block of its config/benchmark.json (`default`
    if unset; every one is off unless the task sets it):
      ik_seed    "commanded": a turned placing plans its turns from where the joint targets hold the
                 object and streams its turns and carries from the joint targets (see _solve), not
                 from the measured joints, which ring with the lightly damped torso under physics
      hold_gain  per-step gain of the turn's hold on the measured object centre (TURN_HOLD_GAIN)
      shape_steps  shape the arm and waist targets (see _Shaper) with this spacing in control steps,
                 from the pick's lift (the expert passes it to the pick) to the end of the turned placing
      shape_order  2 (default) or 3, see _Shaper
      pick_speed_mps  cap on the speed of the pick before a carry turn (the expert applies it)"""
    return getattr(env.task, "spec", {}).get("carry_turn", {}).get(name, default)


def _start_shaping(env, side, spacing):
    """Shape the arm and waist targets from now on (see _Shaper and the task's `carry_turn` settings)."""
    if "_shaper" not in env.__dict__:
        env.__dict__["_shaper"] = _Shaper(env, g1.WAIST + g1.ARM[side], spacing, _turn_setting(env, "shape_order", 2))


def _held_pose(env, side, name, commanded=False):
    """4x4 of the object held by `side`: measured, or (`commanded`) where the joint targets hold it."""
    if not commanded:
        return env.backend.object_matrix(name)
    _, relative = env.held[side]
    return g1.model().fk(_commanded(env), g1.PALM[side], motion.base_pose_matrix(env.base)) @ relative


def _turned_pose(env, name, start, degrees):
    """`start` (object 4x4) turned about the vertical through the object's box centre."""
    offset = np.asarray(env.task.config["objects"][name].get("bounds_offset", [0, 0, 0]), float)
    centre = start[:3, 3] + start[:3, :3] @ offset
    a = math.radians(degrees)
    rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    m = start.copy()
    m[:3, :3] = rz @ start[:3, :3]
    m[:3, 3] = centre - m[:3, :3] @ offset
    return m


def _turn_clear(env, side, name, start, degrees, q):
    """Streaming IK from posture `q` keeps the held object's centre in place through the whole
    turn, with the arm out of furniture: the arm's yaw range decides which way (if any) works."""
    _, relative = env.held[side]
    inverse = np.linalg.inv(relative)
    tcp_local = np.append(g1.TCP_OFFSET[side], 1.0)
    waist = ("right" if side == "left" else "left") not in env.held
    base = motion.base_pose_matrix(env.base)
    tracker = motion.ArmTracker(q)
    steps = max(2, int(math.ceil(abs(degrees) / TURN_CHECK_DEG)))
    for k in range(1, steps + 1):
        palm = _turned_pose(env, name, start, degrees * k / steps) @ inverse
        for _ in range(2):
            _, info = tracker.solve(side, env.base, (palm @ tcp_local)[:3], palm[:3, :3], rotation_weight=0.8,
                                    waist=waist)
        if (info["position_error_m"] > TURN_TRACK_M or info.get("rotation_error_rad", 0) > 0.05
                or not stations.arm_clear(env.task.key, tracker.q, base, side)):
            return None
    return tracker.q


def _turn_held(env, side, name, degrees, commanded=False, hold_gain=TURN_HOLD_GAIN):
    """Turn the held object in place about the vertical through its centre (peak TURN_RATE_RAD_S).
    With `commanded` the turn starts where the joint targets hold the object and streams from them."""
    _, relative = env.held[side]
    inverse = np.linalg.inv(relative)
    tcp_local = np.append(g1.TCP_OFFSET[side], 1.0)
    start = _held_pose(env, side, name, commanded)
    offset = np.asarray(env.task.config["objects"][name].get("bounds_offset", [0, 0, 0]), float)
    centre = lambda m: m[:3, 3] + m[:3, :3] @ offset
    duration = max(0.5, 1.5 * math.radians(abs(degrees)) / TURN_RATE_RAD_S)
    t, shift = 0.0, np.zeros(3)
    while t < duration:
        t = min(duration, t + 1.0 / 30)
        wanted = _turned_pose(env, name, start, degrees * motion.smoothstep(t / duration))
        # The arm lags and the solver trades position for posture: hold the centre where it was.
        shift += hold_gain * (centre(start) - centre(env.backend.object_matrix(name)))
        if np.linalg.norm(shift) > HOME_IN_MAX_M:
            shift *= HOME_IN_MAX_M / np.linalg.norm(shift)
        palm = wanted @ inverse
        joints, info = _solve(env, side, (palm @ tcp_local)[:3] + shift, palm[:3, :3], rotation_weight=0.8,
                              commanded_seed=commanded)
        _tick(env, joints)
    if info["position_error_m"] > 0.01:
        joints, info = _converge(env, side, (palm @ tcp_local)[:3], palm[:3, :3], rotation_weight=0.8,
                                 commanded_seed=commanded)
    if info["position_error_m"] > PLACE_TOLERANCE_M or not _settle(env, side, (palm @ tcp_local)[:3], joints):
        raise SkillFailed(f"could not turn {name} by {degrees:.0f} deg")


def _place_turned(env, side, name, goal, candidates, degrees, approach, via, speed_mps, near_target, lift_m=None,
                  clears_objects=False):
    """Placing with the object carried turned by `degrees`, from the current stance. For a half
    turn either way round counts: the way the arm can follow is used. Returns (points, turn,
    inward) of the path set in, as `_plan_placing` gives them. The task's `carry_turn` settings
    (see _turn_setting) apply here."""
    if _turn_setting(env, "shape_steps"):
        _start_shaping(env, side, _turn_setting(env, "shape_steps"))  # (on since the pick's lift, if passed there)
    try:
        return _turned_placing(env, side, name, goal, candidates, degrees, approach, via, speed_mps, near_target,
                               lift_m, clears_objects=clears_objects)
    finally:
        shaper = env.__dict__.get("_shaper")
        for _ in range(len(shaper.history) if shaper else 0):  # the shaped targets reach the command first
            if env.done:
                break
            _tick(env)
        env.__dict__.pop("_shaper", None)


def _turned_placing(env, side, name, goal, candidates, degrees, approach, via, speed_mps, near_target, lift_m=None,
                    clears_objects=False):
    commanded = _turn_setting(env, "ik_seed") == "commanded"
    hold_gain = _turn_setting(env, "hold_gain", TURN_HOLD_GAIN)
    start = _held_pose(env, side, name, commanded)
    ways = [degrees] + ([-degrees] if abs(abs(degrees) - 180.0) < 1e-6 else [])
    way = next((d for d in ways if _turn_clear(env, side, name, start, d, _commanded(env)) is not None), None)
    if way is None:
        raise SkillFailed(f"the arm cannot turn {name} by {degrees:.0f} deg here")
    _turn_held(env, side, name, way, commanded, hold_gain)
    current = _held_pose(env, side, name, commanded)
    carry_q = motion.yaw_only(motion.matrix_pose(current)["orientation_wxyz"])
    for goal_q in candidates:
        planned = _plan_placing(env, side, name, current[:3, 3], goal, carry_q, _turn(goal_q, way), approach, via,
                                speed_mps, near_target, fallback=False, lift_m=lift_m, clears_objects=clears_objects)
        if planned is None:
            continue
        points, turn, inward, speeds, _, joints = planned
        if joints:
            _follow_joints(env, joints)
        if turn >= 1:
            _carry(env, side, points[:turn + 1], speeds[:turn], lambda s: carry_q, tolerance=PLACE_TOLERANCE_M,
                   commanded_seed=commanded)
        if _turn_clear(env, side, name, _held_pose(env, side, name, commanded), -way, _commanded(env)) is None:
            raise SkillFailed(f"the arm cannot turn {name} back above its goal")
        _turn_held(env, side, name, -way, commanded, hold_gain)
        _carry(env, side, points[turn:], speeds[turn:], lambda s: goal_q, tolerance=PLACE_TOLERANCE_M,
               home_in_m=HOME_IN_M, commanded_seed=commanded)
        return points, turn, inward
    _turn_held(env, side, name, -way, commanded, hold_gain)
    raise SkillFailed(f"no placing path for {name} carried turned by {degrees:.0f} deg")


def _restore_carry(env, side, name, body, speed_mps, samples=10, extra=()):
    """Carry the held object to `body` (its pose relative to the body) if the move and the pose
    stay out of furniture (and `extra` placed objects)."""
    now = env.backend.object_matrix(name)
    there = motion.base_pose_matrix(env.base) @ body
    if np.linalg.norm(there[:3, 3] - now[:3, 3]) < 1e-3:
        return
    for s in np.linspace(0.0, 1.0, samples + 1)[1:]:
        m = now.copy()
        m[:3, 3] = now[:3, 3] + (there[:3, 3] - now[:3, 3]) * s
        if _object_overlap(env, name, m, extra=extra) > PLACE_CLEARANCE_M:
            return
    q = motion.matrix_pose(now)["orientation_wxyz"]
    _carry(env, side, [now[:3, 3], there[:3, 3]], speed_mps, lambda s: q, tolerance=0.04)


def _stance_carry(env, side, name, station, along=None, placed=()):
    """Where the held object should sit relative to the body at `station`: where it is now,
    or raised (and pulled in) if the new stance would otherwise put it inside furniture.
    With `along` (base poses of the walk there), it must also stay clear all the way: carried
    in front at table height, it sweeps through a table the robot walks alongside. `placed`
    (columns of objects already set down, see `_walk_placed_columns`) must be cleared too."""
    now = motion.base_pose_matrix(env.base)
    bases = [motion.base_pose_matrix(p) for p in (along or [])] + [motion.base_pose_matrix(station)]
    body = np.linalg.inv(now) @ env.backend.object_matrix(name)

    def clear(pose):
        return all(_object_overlap(env, name, b @ pose) <= PLACE_CLEARANCE_M
                   and not _meets_boxes(env, name, b @ pose, placed) for b in bases)

    if clear(body):
        return body
    _, relative = env.held[side]
    tcp_local = np.append(g1.TCP_OFFSET[side], 1.0)
    for up in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        for back in (0.0, 0.06, 0.12):
            moved = body.copy()
            moved[:3, 3] += [-back, 0.0, up]
            if not clear(moved):
                continue
            palm = now @ moved @ np.linalg.inv(relative)
            trial = motion.ArmTracker(env.arm.q)
            _, info = trial.solve(side, env.base, (palm @ tcp_local)[:3], palm[:3, :3], 0.8, iterations=80)
            if info["position_error_m"] < 0.01 and info.get("rotation_error_rad", 0) < 0.1:
                return moved
    turned = _turned_carry(env, side, name, body, now, bases, clear)
    return body if turned is None else turned


def _turned_carry(env, side, name, body, now, bases, clear):
    """When raising and pulling the object in a little is not enough: pull it back further or
    lower it (below a shelf the robot stands at), bring it toward the body's midline, or turn it
    a quarter turn about the vertical (a flat garment or a long shoe then passes edge-on, across
    the body's heading instead of sticking out ahead of it). Least change first. The arm
    holding it must stay out of furniture at every base too."""
    _, relative = env.held[side]
    tcp_local = np.append(g1.TCP_OFFSET[side], 1.0)
    inward_sign = -1.0 if side == "left" else 1.0  # body frame: +y is the robot's left
    centre = body[:3, :3] @ np.asarray(env.task.config["objects"][name].get("bounds_offset", [0, 0, 0]), float)
    options = sorted(((turn, up, back, inward) for turn in (0, 90, -90) for up in (-0.20, -0.10, 0.0, 0.10, 0.20, 0.30)
                      for back in (0.0, 0.08, 0.16, 0.24) for inward in (0.0, 0.10)),
                     key=lambda o: (0.2 * abs(o[0]) / 90 + abs(o[1]) + o[2] + o[3], o))
    for turn, up, back, inward in options:
        c, s_ = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
        moved = body.copy()
        moved[:3, :3] = rz @ body[:3, :3]
        # Turn about the object's box centre, then shift.
        moved[:3, 3] = body[:3, 3] + centre - rz @ centre + [-back, inward_sign * inward, up]
        if not clear(moved):
            continue
        palm = now @ moved @ np.linalg.inv(relative)
        trial = motion.ArmTracker(env.arm.q)
        _, info = trial.solve(side, env.base, (palm @ tcp_local)[:3], palm[:3, :3], 0.8, iterations=80)
        if info["position_error_m"] >= 0.01 or info.get("rotation_error_rad", 0) >= 0.1:
            continue
        if all(stations.arm_clear(env.task.key, trial.q, b, side) for b in bases):
            return moved
    return None


def _planned_move(env, side, name, target, extra=()):
    """Joint path that carries the held object from where it is to `target` (world 4x4) at the
    current stance without cutting through furniture (or `extra` placed objects), or None."""
    _, relative = env.held[side]
    other = "right" if side == "left" else "left"
    waist = other not in env.held
    cfg = env.task.config["objects"][name]
    q = _commanded(env)
    now_q = motion.matrix_pose(env.backend.object_matrix(name))["orientation_wxyz"]
    target_q = motion.matrix_pose(target)["orientation_wxyz"]
    other_limit = None
    if waist:
        points = g1.collision_points(q, motion.base_pose_matrix(env.base), (other,))[other]
        other_limit = max(FREE_ARM_CONTACT_M, stations.penetration(env.task.key, points, extra=extra)[0])
    space = planner.Space(env.task.key, side, env.base, q, relative, cfg["size"], cfg.get("bounds_offset", [0, 0, 0]),
                          now_q, target_q, PLACE_CLEARANCE_M, waist=waist, other_limit=other_limit, extra=extra)
    start = space.vector(q)
    if not space.valid(start):
        return None
    palm = target @ np.linalg.inv(relative)
    tcp = (palm @ np.append(g1.TCP_OFFSET[side], 1.0))[:3]
    seed = zlib.crc32(np.round(np.concatenate([target[:3, 3], [env.base["x"], env.base["y"]]]), 3).tobytes())
    seeds = [q, {**q, **g1.HOME}] + [{**q, **p} for p in env.__dict__.get("_seed_postures", [])]
    goals = planner.ik_postures(space, tcp, palm[:3, :3], seeds, random_seeds=6, seed=seed, waist=waist)
    path = planner.rrt_connect(space, start, goals, PLAN_CHECKS, seed=seed)
    return None if path is None else [{n: float(v) for n, v in zip(space.names, x)} for x in path[1:]]


def _clear_for_stance(env, side, name, station, speed_mps, walk_speed_mps, placed=(), extra=()):
    """The held object moves with the body: walking past furniture, crouching or stepping up
    to it can push the object into it before placing starts. Re-pose it before walking if so.
    `placed`: columns of objects already set down, cleared like furniture (see `_stance_carry`)."""
    obj = env.backend.object_matrix(name)
    along = _walk_poses(env, station, walk_speed_mps)
    target = motion.base_pose_matrix(env.base) @ _stance_carry(env, side, name, station, along, placed)
    if np.linalg.norm(target[:3, 3] - obj[:3, 3]) < 1e-3:
        body = np.linalg.inv(motion.base_pose_matrix(env.base)) @ obj
        blocked_placed = any(_meets_boxes(env, name, motion.base_pose_matrix(p) @ body, placed)
                             for p in along + [station])
        if blocked_placed or any(_object_overlap(env, name, motion.base_pose_matrix(p) @ body) > PLACE_CLEARANCE_M
                                 for p in along + [station]):
            env.recorder.event(env.elapsed, "carry_into_furniture", object=name)
        if blocked_placed:
            raise SkillFailed(f"no collision-free carry stance for {name} around placed objects")
        return
    q0 = motion.matrix_pose(obj)["orientation_wxyz"]
    q1 = motion.matrix_pose(target)["orientation_wxyz"]
    turned = round(math.degrees((_yaw(q1) - _yaw(q0) + math.pi) % (2 * math.pi) - math.pi))
    if turned:  # turned edge-on for the walk: `place` turns it back unless given an orientation
        turns = env.__dict__.setdefault("_carry_turns", {})
        turns[name] = turns.get(name, 0) + turned
    straight = all(_object_overlap(env, name, pose_matrix(obj[:3, 3] + (target[:3, 3] - obj[:3, 3]) * f,
                                                          motion.slerp(q0, q1, f)), extra=extra) <= PLACE_CLEARANCE_M
                   for f in np.linspace(0.0, 1.0, 11)[1:])
    if not straight:  # the straight move would cut through furniture: go around it
        joints = _planned_move(env, side, name, target, extra=extra)
        if joints:
            env.recorder.event(env.elapsed, "carry_pose_planned", object=name, waypoints=len(joints))
            _follow_joints(env, joints)
            return
        if extra:
            raise SkillFailed(f"no collision-free carry reposition for {name} around placed objects")
    _carry(env, side, [obj[:3, 3], target[:3, 3]], speed_mps, lambda s: motion.slerp(q0, q1, s), tolerance=0.04)


ACCEPT_LIMIT = 12  # stances whose placing path is planned before settling for the nearest one
PLACE_CLEARANCE_M = 0.004  # a carried object may graze furniture on its way in, not cut into it
PATH_SAMPLE_M = 0.02
INSERT_LIFT_M = 0.015
INSERT_DISTANCES_M = (0.15, 0.25, 0.35)
TURN_RATE_RAD_S = 1.2
PLANNED_JOINT_SPEED = 0.8  # rad/s, fastest joint along a planned path


def _angle(q0, q1):
    return 2 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))


def _dedupe(points):
    out = [np.asarray(points[0], float)]
    for p in points[1:]:
        if np.linalg.norm(np.asarray(p, float) - out[-1]) > 1e-4:
            out.append(np.asarray(p, float))
    return out


def _crossing_height(env, name, q, a, b, margin=0.02, boxes=()):
    """Lowest object height (position z) at which the object, held at orientation `q`,
    clears every collider under the straight horizontal move from `a` to `b`. `boxes`
    add colliders beyond the static scene (objects already set down)."""
    cfg = env.task.config["objects"][name]
    r = quat_to_matrix(q)
    half = np.abs(r) @ (np.asarray(cfg["size"], float) / 2)
    offset = r @ np.asarray(cfg.get("bounds_offset", [0, 0, 0]), float)
    boxes = list(stations.obstacles(env.task.key)) + list(boxes) if boxes else stations.obstacles(env.task.key)
    if not boxes:
        return -np.inf
    lo, hi = np.array([x["min"] for x in boxes]), np.array([x["max"] for x in boxes])
    top = -np.inf
    for f in np.linspace(0, 1, max(2, int(np.linalg.norm(np.subtract(b, a)[:2]) / 0.02))):
        c = (np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * f)[:2] + offset[:2]
        under = np.all((lo[:, :2] < c + half[:2] + margin) & (hi[:, :2] > c - half[:2] - margin), axis=1)
        if under.any():
            top = max(top, float(hi[under, 2].max()))
    return top + half[2] - offset[2] + margin


def _placed_boxes(env, name):
    """Axis-aligned bounds of other movable objects already set down away (> 0.05 m) from their
    initial xy — the cup already placed on the tray is a collider a later carry must clear, while
    untouched staging items stay out of the way."""
    held = {n for n, _ in env.held.values()}
    objects = env.task.config.get("objects", {})
    start = getattr(env, "initial_state", None) or {}
    boxes = []
    for other, state in env.backend.object_state().items():
        if other == name or other in held or other not in objects:
            continue
        cfg = objects[other]
        if (not cfg.get("movable") or "size" not in cfg or not isinstance(state, dict)
                or "position" not in state or "orientation_wxyz" not in state):
            continue
        if other in start:
            s0 = start[other]
            if (not isinstance(s0, dict) or "position" not in s0
                    or np.linalg.norm(np.subtract(state["position"][:2], s0["position"][:2])) <= 0.05):
                continue
        r = quat_to_matrix(state["orientation_wxyz"])
        half = np.abs(r) @ (np.asarray(cfg["size"], float) / 2)
        offset = r @ np.asarray(cfg.get("bounds_offset", [0, 0, 0]), float)
        c = np.asarray(state["position"], float) + offset
        boxes.append({"path": cfg.get("prim_path", f"/World/Objects/{other}"),
                      "min": (c - half).tolist(), "max": (c + half).tolist()})
    return boxes


def _walk_placed_columns(env, name):
    """Full-height xy columns for movable objects already set down away (> 0.05 m) from their
    initial xy: on a crouched, pitched walk the held object sags under physics below its planned
    height, so the walk keeps out of placed objects' footprints while leaving unmoved staging
    objects alone."""
    return [{"path": x["path"], "min": list(x["min"][:2]) + [-np.inf], "max": list(x["max"][:2]) + [np.inf]}
            for x in _placed_boxes(env, name)]


def _meets_boxes(env, name, matrix, boxes, margin=0.02):
    """Whether the object's box at `matrix`, grown by `margin`, intersects any of `boxes`."""
    if not len(boxes):
        return False
    cfg = env.task.config["objects"][name]
    half = np.abs(matrix[:3, :3]) @ (np.asarray(cfg["size"], float) / 2) + margin
    c = matrix[:3, 3] + matrix[:3, :3] @ np.asarray(cfg.get("bounds_offset", [0, 0, 0]), float)
    lo, hi = np.array([x["min"] for x in boxes]), np.array([x["max"] for x in boxes])
    return bool(np.any(np.all((lo < c + half) & (hi > c - half), axis=1)))


def _placing_candidates(env, name, start, goal, carry_q, goal_q, approach, via, base, lift_m=None,
                        clears_objects=False):
    """Object paths to the goal, preferred first: (points, index where the final approach
    starts, horizontal insertion direction or None for a vertical descent)."""
    robot = np.array([base["x"], base["y"]])
    u = goal[:2] - robot
    u = u / (np.linalg.norm(u) or 1.0)
    # Insertion directions: from the robot, along the object's own axes at the goal (a bottle
    # slides into a rack slot along its length), then along the room axes.
    r = quat_to_matrix(goal_q)
    options = [u] + [sign * r[:2, i] for i in range(3) for sign in (1, -1)] + [np.array(a, float) for a in
                                                                             ([1, 0], [-1, 0], [0, 1], [0, -1])]
    directions = []
    for v in options:
        if np.linalg.norm(v) < 0.7:
            continue
        v = v / np.linalg.norm(v)
        if v @ u > -0.2 and all(v @ d[:2] < 0.98 for d in directions):
            directions.append(np.array([v[0], v[1], 0.0]))
    vias = [np.asarray(p, float) for p in (via or [])]

    def through(z, end_xy):
        return [start, [start[0], start[1], z]] + [[p[0], p[1], z] for p in vias] + [[end_xy[0], end_xy[1], z]]

    placed = _placed_boxes(env, name) if clears_objects else ()
    clear = max(_crossing_height(env, name, carry_q, start, goal, boxes=placed),
                _crossing_height(env, name, goal_q, goal, goal, boxes=placed))
    vertical = []
    heights = {max(start[2], goal[2] + LIFT_M), goal[2] + LIFT_M, goal[2] + 0.04}
    if lift_m is not None:  # an object turned above its goal sets the height it turns back at
        heights = {max(start[2], goal[2] + float(lift_m)), goal[2] + float(lift_m), goal[2] + 0.04}
    heights = sorted({round(max(z, clear), 4) for z in heights}, reverse=True)
    for z in heights:
        pts = _dedupe(through(z, goal[:2]) + [goal])
        vertical.append((pts, len(pts) - 2, None))
    sideways = []
    for d in directions:
        for distance in INSERT_DISTANCES_M:
            pre = goal - distance * d + [0, 0, INSERT_LIFT_M]
            over = max(start[2], pre[2] + LIFT_M, _crossing_height(env, name, carry_q, start, pre, boxes=placed))
            for z in (over, pre[2]):  # cross above, or slide in level
                pts = _dedupe(through(z, pre[:2]) + [pre, goal])
                sideways.append((pts, len(pts) - 2, d))
    return sideways + vertical if approach == "from_robot" else vertical + sideways


def _timed_orientation(points, speeds, turn, carry_q, goal_q):
    """Turn from the carrying to the goal orientation after the first segment, finishing
    before the final approach (inside a slot the object must already be aligned).
    Slows the turning segments so the rotation stays under TURN_RATE_RAD_S."""
    speeds = list(speeds)
    durations = motion.segment_durations(points, speeds)
    first = 1 if turn >= 2 else 0  # with no crossing segment, turn on the way in
    last = max(turn, first + 1)
    window = sum(durations[first:last])
    needed = _angle(carry_q, goal_q) / TURN_RATE_RAD_S
    if window < needed:
        scale = window / needed
        speeds[first:last] = [v * scale for v in speeds[first:last]]
        durations = motion.segment_durations(points, speeds)
    total = sum(durations)
    a, b = sum(durations[:first]) / total, sum(durations[:last]) / total

    def orientation(s):
        if s <= a:
            return carry_q
        return motion.slerp(carry_q, goal_q, min(1.0, (s - a) / max(1e-6, b - a)))
    return speeds, orientation


def _sample_poses(points, speeds, orientation):
    durations = motion.segment_durations(points, speeds)
    total = sum(durations)
    length = sum(np.linalg.norm(np.subtract(b, a)) for a, b in zip(points, points[1:]))
    poses = []
    for s in np.linspace(0.0, 1.0, max(3, int(2 * length / PATH_SAMPLE_M))):
        point, _ = motion.interpolate(points, durations, s * total)
        poses.append(pose_matrix(point, orientation(s)))
    return poses


def _object_overlaps(env, name, matrix, extra=()):
    """Overlap (m) of the object's box at `matrix` with each static collider (plus `extra` boxes)."""
    cfg = env.task.config["objects"][name]
    offset = np.asarray(cfg.get("bounds_offset", [0, 0, 0]), float)
    return stations.box_overlap(env.task.key, matrix[:3, 3] + matrix[:3, :3] @ offset, matrix[:3, :3],
                                np.asarray(cfg["size"], float) / 2, extra=extra)


def _object_overlap(env, name, matrix, where=False, beyond=None, extra=()):
    """Deepest overlap of the object's box with a static collider (plus `extra` boxes); with `beyond`
    (per-collider overlaps the object has anyway, at its goal or start), how much deeper than that.
    Boxes approximate curved furniture: a bottle resting in a cradle overlaps the cradle's boxes, and
    lowering it in overlaps other boxes (the rails) by as much, which is no intrusion."""
    depth = _object_overlaps(env, name, matrix, extra=extra)
    if beyond is not None and len(depth):
        depth = depth - beyond
    worst = float(depth.max()) if len(depth) else 0.0
    if where:
        boxes = list(stations.obstacles(env.task.key)) + list(extra) if extra else stations.obstacles(env.task.key)
        return worst, boxes[int(np.argmax(depth))]["path"] if worst > 0 else None
    return worst


def _follow_check(env, side, name, relative, poses, allowance, stance, every=2, beyond=None, q0=None, extra=()):
    """None if the arm can carry the object along the sampled poses with the object and arm
    out of furniture (and `extra` placed objects) and the last pose reached; else why not.
    Checks the object where the arm actually puts it, so lagging behind out-of-reach waypoints is
    judged correctly. `beyond`: per-collider overlaps not counted (see `_object_overlap`). `q0`:
    the posture the arm starts from (default: the current one)."""
    base = motion.base_pose_matrix(stance)
    tracker = motion.ArmTracker(env.arm.q if q0 is None else q0)
    waist = ("right" if side == "left" else "left") not in env.held
    tcp_local = np.append(g1.TCP_OFFSET[side], 1.0)
    inverse = np.linalg.inv(relative)
    model = g1.model()
    samples = poses[::every] + poses[-1:]
    for k, m in enumerate(samples):
        palm = m @ inverse
        _, info = tracker.solve(side, stance, (palm @ tcp_local)[:3], palm[:3, :3], rotation_weight=0.8,
                                waist=waist)
        actual = model.fk(tracker.q, g1.PALM[side], base) @ relative
        depth, where = _object_overlap(env, name, actual, where=True, beyond=beyond, extra=extra)
        if depth > allowance:
            return f"object {depth:.3f} m into {where} at {k}/{len(samples)}"
        if not stations.arm_clear(env.task.key, tracker.q, base, side, extra=extra):
            return f"arm in furniture at {k}/{len(samples)}"
    if info["position_error_m"] > PLACE_TOLERANCE_M:
        # As `_carry` does at the end: re-solve from the stance postures, not only the warm start.
        palm = poses[-1] @ inverse
        seeds = ([stance["q"]] if "q" in stance else []) + list(env.__dict__.get("_seed_postures", []))
        for seed in [{**env.arm.q, **q} for q in seeds] + [{**env.arm.q, **g1.HOME}]:
            if not waist:
                seed = {**seed, **{j: tracker.q.get(j, 0.0) for j in g1.WAIST}}
            trial = motion.ArmTracker(seed)
            _, retry = trial.solve(side, stance, (palm @ tcp_local)[:3], palm[:3, :3], rotation_weight=0.8,
                                   iterations=150, waist=waist)
            if retry["position_error_m"] < info["position_error_m"]:
                info, tracker = retry, trial
        if info["position_error_m"] > PLACE_TOLERANCE_M:
            return f"goal out of reach ({info['position_error_m']:.3f} m)"
        depth, where = _object_overlap(env, name, model.fk(tracker.q, g1.PALM[side], base) @ relative, where=True,
                                       beyond=beyond, extra=extra)
        if depth > allowance or not stations.arm_clear(env.task.key, tracker.q, base, side, extra=extra):
            return f"goal pose in furniture ({where})"
    return None


def _plan_placing(env, side, name, start, goal, carry_q, goal_q, approach, via, speed_mps, near_target,
                  base=None, probe=False, relative=None, fallback=True, lift_m=None, clears_objects=False):
    """Choose the first candidate path along which the held object stays out of furniture
    (and placed objects when `clears_objects` is set) and the arm can follow; descending from
    above is not possible into a cabinet or a rack slot with something over it. Falls back to the
    preferred clear path if none passes every check (with `probe`, or without `fallback`, returns
    None instead). `base`: the stance (default: the current one)."""
    base = base or env.base
    if relative is None:
        _, relative = env.held[side]
    extra = _placed_boxes(env, name) if clears_objects else ()
    at_static = _object_overlaps(env, name, pose_matrix(goal, goal_q))
    at_goal = np.concatenate([at_static, np.zeros(len(extra))]) if extra else at_static
    allowance = PLACE_CLEARANCE_M
    chosen, tried = None, []
    candidates = _placing_candidates(env, name, np.asarray(start, float), goal, carry_q, goal_q, approach, via, base,
                                     lift_m, clears_objects=clears_objects)
    every = candidates
    if probe:  # vetting a stance: the main options only, checked more coarsely
        candidates = [c for c in candidates if c[2] is None or np.linalg.norm(c[0][-1][:2] - c[0][c[1]][:2]) < 0.3][:10]

    def timed(points, turn, inward, joints=None):
        insertion = near_target.get("insertion_m") if near_target else None
        if insertion:
            segment = points[-1] - points[-2]
            length = float(np.linalg.norm(segment))
            if length > insertion:
                boundary = points[-1] - segment * (insertion / length)
                points = list(points[:-1]) + [boundary, points[-1]]
        speeds = [speed_mps] * (len(points) - 1)
        if near_target:
            slow = near_target["max_speed_mps"] / 1.5 * 0.9
            if insertion:
                speeds[-1] = slow
            else:
                speeds = [slow if (np.linalg.norm(b - goal) <= near_target["radius_m"] + 0.03
                                   and (not near_target.get("final_approach_only") or i >= turn)) else v
                          for i, ((a, b), v) in enumerate(zip(zip(points, points[1:]), speeds))]
        if joints is not None:  # planned: the object is already turned to the goal at the first point
            return points, turn, inward, speeds, lambda s: goal_q, joints
        speeds, orientation = _timed_orientation(points, speeds, turn, carry_q, goal_q)
        return points, turn, inward, speeds, orientation, None

    for points, turn, inward in candidates:
        candidate = timed(points, turn, inward)
        chosen = chosen or candidate
        points, speeds, orientation = candidate[0], candidate[3], candidate[4]
        poses = _sample_poses(points, speeds, orientation)
        label = "down" if inward is None else f"in{np.round(inward[:2], 2).tolist()}@{np.linalg.norm(points[-1][:2] - points[turn][:2]):.2f}"
        overlaps = [_object_overlap(env, name, m, where=True, beyond=at_goal, extra=extra) for m in poses]
        k = int(np.argmax([o for o, _ in overlaps]))
        if overlaps[k][0] > allowance:  # cheap screen on the ideal path
            tried.append(f"{label}: object {overlaps[k][0]:.3f} m into {overlaps[k][1]} at {k}/{len(poses)}")
            continue
        blocked = _follow_check(env, side, name, relative, poses, allowance, base, every=4 if probe else 2,
                                beyond=at_goal, extra=extra)
        if blocked:
            tried.append(f"{label}: {blocked}")
            continue
        return candidate
    # None of the fixed paths: plan a joint-space path to where a straight final insertion works.
    started = time.perf_counter()
    planned = _planned_placing(env, side, name, np.asarray(start, float), goal, carry_q, goal_q, every, base,
                               relative, at_goal, allowance, probe, extra=extra)
    stats = env.__dict__.setdefault("_planner_stats", {"calls": 0, "probe_calls": 0, "found": 0, "cpu_s": 0.0})
    stats["probe_calls" if probe else "calls"] += 1
    stats["found"] += planned is not None
    stats["cpu_s"] += time.perf_counter() - started
    if planned is not None:
        points, inward, joints = planned
        if not probe:
            env.recorder.event(env.elapsed, "place_path_planned", object=name, waypoints=len(joints), tried=tried[:12],
                               planner=dict(stats))
        return timed(points, 0, inward, joints)
    if probe or not fallback or extra:
        return None
    env.recorder.event(env.elapsed, "place_path_blocked", object=name,
                       allowance_m=allowance + (float(at_static.max()) if len(at_static) else 0.0), tried=tried[:12],
                       planner=dict(stats))
    return chosen


PLAN_CHECKS = 6000  # state checks the planner may spend when placing (about 10-20 s of CPU)
PROBE_PLAN_CHECKS = 1500  # ... and per stance while vetting stances
PRE_GOAL_HEIGHTS_M = (0.03, 0.06, 0.10)  # short descents onto the goal, besides the fixed paths' own


def _planned_placing(env, side, name, start, goal, carry_q, goal_q, candidates, base, relative, at_goal, allowance,
                     probe, extra=()):
    """A planned way in: (final insertion points, insertion direction or None, joint path as a list of
    postures) from the arm's posture with the object at `start` to a posture with the object at a
    pre-goal, from which the fixed final insertion (straight down or in) passes `_follow_check`.
    None if there is none within the planner's budget."""
    other = "right" if side == "left" else "left"
    waist = other not in env.held
    cfg = env.task.config["objects"][name]
    seed = zlib.crc32(np.round(np.concatenate([start, goal, goal_q, [base["x"], base["y"], base["yaw"]]]), 3).tobytes())
    tcp_local = np.append(g1.TCP_OFFSET[side], 1.0)
    inverse = np.linalg.inv(relative)
    if probe:  # the arm is not at this stance yet: its posture with the object at the start
        palm = pose_matrix(start, carry_q) @ inverse
        tracker = motion.ArmTracker(env.arm.q)
        _, info = tracker.solve(side, base, (palm @ tcp_local)[:3], palm[:3, :3], rotation_weight=0.8, iterations=150,
                                waist=waist)
        if info["position_error_m"] > 0.01:
            return None
        q = tracker.q
    else:
        q = _commanded(env)
    stance = motion.base_pose_matrix(base)
    other_limit = None
    if waist:
        points = g1.collision_points(q, stance, (other,))[other]
        other_limit = max(FREE_ARM_CONTACT_M, stations.penetration(env.task.key, points, extra=extra)[0])
    space = planner.Space(env.task.key, side, base, q, relative, cfg["size"], cfg.get("bounds_offset", [0, 0, 0]),
                          carry_q, goal_q, allowance, beyond=at_goal, waist=waist, other_limit=other_limit,
                          extra=extra)
    start_x = space.vector(q)
    if not space.valid(start_x):
        return None
    # Pre-goals: short descents onto the goal first (they work most often), then where each
    # fixed path's final approach starts.
    pres, goals = [], []
    options = [([goal + [0, 0, h], goal], None) for h in PRE_GOAL_HEIGHTS_M]
    options += [(list(points[turn:]), inward) for points, turn, inward in candidates]
    seeds = [q, {**q, **g1.HOME}] + [{**q, **p} for p in env.__dict__.get("_seed_postures", [])]
    for final, inward in options:
        final = [np.asarray(p, float) for p in final]
        if any(np.linalg.norm(final[0] - p) < 0.01 for p in pres):
            continue
        pres.append(final[0])
        palm = pose_matrix(final[0], goal_q) @ inverse
        postures = planner.ik_postures(space, (palm @ tcp_local)[:3], palm[:3, :3], seeds,
                                       random_seeds=4 if probe else 8, seed=seed + len(pres), waist=waist)
        poses = _sample_poses(final, [APPROACH_SPEED_MPS] * (len(final) - 1), lambda s: goal_q)
        for x in postures:
            if (_tracks_to_end(side, base, poses, inverse, space.q(x), waist)
                    and _follow_check(env, side, name, relative, poses, allowance, base, every=2 if probe else 1,
                                      beyond=at_goal, q0=space.q(x), extra=extra) is None):
                goals.append((x, final, inward))
        if len(goals) >= (2 if probe else 4) or len(pres) >= (4 if probe else 10):
            break
    path = planner.rrt_connect(space, start_x, [g[0] for g in goals], PROBE_PLAN_CHECKS if probe else PLAN_CHECKS,
                               seed=seed)
    if path is None:
        return None
    end = next(g for g in goals if np.allclose(g[0], path[-1]))
    return end[1], end[2], [{n: float(v) for n, v in zip(space.names, x)} for x in path[1:]]


TRACK_END_M = 0.008  # `_carry` re-solves (and may swing the arm to another IK branch) past 0.01 m


def _tracks_to_end(side, base, poses, inverse, q, waist):
    """Streaming IK from posture `q` along the object poses ends at the last one without the
    re-solve `_carry` falls back to: from a posture at a joint limit it can end centimetres off,
    and the re-solve then moves the arm by an unchecked joint interpolation."""
    tracker = motion.ArmTracker(q)
    tcp_local = np.append(g1.TCP_OFFSET[side], 1.0)
    info = {"position_error_m": 0.0}
    for m in poses:
        palm = m @ inverse
        _, info = tracker.solve(side, base, (palm @ tcp_local)[:3], palm[:3, :3], rotation_weight=0.8, waist=waist)
    return info["position_error_m"] <= TRACK_END_M


def _follow_joints(env, joints, joint_speed=PLANNED_JOINT_SPEED):
    """Drive the arm through planned postures (joint-space straight lines between them)."""
    for goal in joints:
        start = {j: env.arm.q.get(j, 0.0) for j in goal}
        jump = max(abs(goal[j] - start[j]) for j in goal)
        steps = max(2, int(math.ceil(30 * jump / joint_speed)))
        for k in range(1, steps + 1):
            _tick(env, {j: start[j] + (goal[j] - start[j]) * k / steps for j in goal})
        env.arm.q.update(goal)


def set_table_height(env, height_m, timeout_s=10.0):
    """Command the lift motor and wait until the surface settles at the height."""
    env.recorder.event(env.elapsed, "table_height_command", height_m=float(height_m))
    env.backend.set_table_height(float(height_m))
    size = env.task.config["objects"]["tabletop"]["size"][2]
    for _ in range(int(timeout_s * 30)):
        _tick(env)
        surface = env.backend.object_matrix("tabletop")[2, 3] + size / 2
        if abs(surface - height_m) < 0.005:
            break
    for _ in range(15):
        _tick(env)


def fold(env, object, folded=True, duration_s=1.5):
    supports = getattr(env.backend, "supports_fold", None)
    if (object not in generic_fold_objects(env.task)
            or not callable(getattr(env.backend, "set_fold", None))
            or (supports is not None and (not callable(supports) or not supports(object)))):
        raise SkillFailed(f"Generic fold/unfold is unsupported for object {object!r} by this adapter")
    env.recorder.event(env.elapsed, "fold_command", object=object, folded=bool(folded))
    env.backend.set_fold(object, folded)
    for _ in range(int(duration_s * 30)):
        _tick(env)


FIXTURE_SPEED = {"revolute": 0.8, "prismatic": 0.15}  # rad/s, m/s
HANDLE_FRACTIONS = (0.9, 0.7, 0.5)
HANDLE_STANDOFF_M = 0.02
HANDLE_TOUCH_REACH_M = 0.06
BLOCKED_LEAD_M = 0.02  # the commanded grasp centre this far ahead of the hand: contact is stopping it
CATCH_UP_S = 0.4  # tracked approach: a hand that lags further and gets no closer for this long is blocked
CATCH_UP_M = 0.003  # ... closer means by at least this much
CATCH_UP_MAX_S = 3.0  # ... and the whole approach waits at most this long in total


HAND_TOUCH_M = 0.01


def _hand_gap(env, side, lo, hi):
    """Distance from the hand's collision geometry to a box (0 when touching or inside)."""
    q = env.backend.joint_positions()
    points = g1.collision_points(q, env.backend.base_pose(), (side,))[side]
    hand = np.array(["hand" in link for link in g1.sample_links(side)])
    gap = np.maximum(np.maximum(lo - points[hand], points[hand] - hi), 0.0)
    return float(np.linalg.norm(gap, axis=1).min())


def _reach_handle(env, side, pre, handle, rotation, speed_mps=APPROACH_SPEED_MPS, touch=None, tracked=False):
    """Final approach to a handle that stops where contact blocks the hand.

    Under physics the open fingers touch the handle or the panel before the grasp
    centre arrives; pushing on only bends the wrist. Stop there, hold the arm where
    it is, and accept the grasp if the hand is within grasp distance (the same
    assist as `pick`), or, with `touch` (fixture box low, high and the farthest the grasp
    centre may be), if the hand touches the fixture that close to the handle.
    With `tracked`, a hand that falls behind is waited for: the grasp centre holds
    still until the hand is close again, and only a hand that gets no closer (contact,
    or the arm at its limits) stops the approach. A torso twisted to its limits sags
    0.03-0.07 rad off its targets with the arm exactly on its own, which leaves the hand
    2-3 cm short without touching anything: from the first lag on, the arm alone closes
    the gap, solved about the torso where it actually is.
    Returns the grasp centre reached."""
    durations = motion.segment_durations([pre, handle], speed_mps)
    t, behind, best, waited = 0.0, 0, np.inf, 0
    while True:
        if not behind:
            t += 1.0 / 30
        point, finished = motion.interpolate([pre, handle], durations, t)
        if waited:
            joints, _ = env.arm.solve(side, env.base, point, rotation, waist=False)
        else:
            joints, _ = _solve(env, side, point, rotation)
        _tick(env, joints)
        tcp = np.asarray(env.tcp_pose(side)["position"])
        if finished:
            _settle(env, side, handle, joints)
            break
        lead = float(np.linalg.norm(point - tcp))
        if lead > BLOCKED_LEAD_M:
            if tracked and waited < CATCH_UP_MAX_S * 30:
                if lead < best - CATCH_UP_M:
                    best, behind = lead, 1
                else:
                    behind += 1
                waited += 1
                if behind <= CATCH_UP_S * 30:
                    continue
            joints, _ = _solve(env, side, tcp, rotation)
            for _ in range(5):
                _tick(env, joints)
            break
        behind, best = 0, np.inf
    tcp = np.asarray(env.tcp_pose(side)["position"])
    gap = float(np.linalg.norm(tcp - handle))
    touching = touch is not None and gap <= touch[2] and _hand_gap(env, side, touch[0], touch[1]) <= HAND_TOUCH_M
    if gap > env.grasp_distance and not touching:
        raise HandleStall(f"{side} hand stopped {gap:.3f} m from the handle at {np.round(handle, 3).tolist()}")
    return tcp


HAND_HALF_WIDTH_M = 0.044  # finger stack half-width of the open G1 hand


def _knob_side_grip(env, model, current):
    """Stance and hand pose beside a knob whose top is covered: a flat hand, fingers along
    the knob's rim, its edge against the knob on the side facing the robot. Returns
    (station, grasp centre, outward direction, hand rotation, exempt point)."""
    lo, hi = model.box(current)
    centre = (lo + hi) / 2
    radius = float(np.max(hi[:2] - lo[:2])) / 2
    toward = np.array([env.base["x"], env.base["y"]]) - centre[:2]
    base_angle = math.atan2(toward[1], toward[0])
    for offset in (0, 30, -30, 60, -60):
        a = base_angle + math.radians(offset)
        u = np.array([math.cos(a), math.sin(a), 0.0])
        # Level with the knob's top: lower, the hand presses on the base the knob sits on.
        point = np.array([*(centre[:2] + u[:2] * (radius + HAND_HALF_WIDTH_M + 0.005)), hi[2] + 0.005])
        for heading in (a + math.pi / 2, a - math.pi / 2):
            for side in ("left", "right"):
                wanted = stations.hand_rotation("palm_down", heading, side)
                try:
                    station = _station(env, point, sides=(side,), rotation=wanted, fallback=False)
                except SkillFailed:
                    continue
                return {**station, "grasp": "palm_down"}, point, u, wanted, None
    raise SkillFailed(f"no collision-free stance reaches the side of the {model.name}")


def _robot_side_handle(model, base, value):
    """The link-box side face pointing horizontally toward the robot.

    Opt-in via the task spec's ``operate.handle = "robot_side"``: a vertical lift's
    default top face can sit under the very stack it carries (a blind's rail under
    its slats), while the face toward the robot is the grasp a person uses.
    """
    lo, hi = model.box(value)
    center = (lo + hi) / 2
    toward = np.array([base["x"] - center[0], base["y"] - center[1]])
    axis = int(np.argmax(np.abs(toward)))
    if abs(toward[axis]) < 1e-9:
        return model.handle(value)
    outward = np.zeros(3)
    outward[axis] = math.copysign(1.0, toward[axis])
    face = center + outward * (hi[axis] - lo[axis]) / 2
    return face, outward


def _reach_through_station_target(model, base, value, normal):
    """Hover point of the robot-side handle at the END of the assisted travel.

    Opt-in via the task spec's ``operate.stance = "reach_through"``: a stance chosen
    at the handle's current value can run out of reach mid-follow on a long travel
    (the hand releases, re-grasps at a stance that only just reaches the release
    point, and never completes), so the stance is planned where the travel ends.
    """
    surface, _ = _robot_side_handle(model, base, value)
    return surface + PALM_DOWN_HOVER_M * normal


OPERATE_STROKES = 4


def _operate_options(env):
    """Opt-in operate behaviour, from the task's config/benchmark.json "operate" section; without it
    the skill behaves as documented below.

      approach  "tracked": the final approach waits for a lagging hand (`_reach_handle`)
      strokes   grasps allowed (default OPERATE_STROKES)
      wrist     "loose": follow the handle position without constraining wrist rotation
      restation {"retries", "step_m"}: a final approach that stalls short of the handle (the
                physics arm stopping short where the kinematic plan reaches) re-measures the
                handle's real pose, plans the stance for a grasp point `step_m` (times the
                attempt) deeper along the handle's outward — reach margin at the grasp point,
                still outside the spec's `keep_out` — and retries, at most `retries` times
    """
    return getattr(env.task, "spec", {}).get("operate", {})


def _follow_rotation(rotation, moved, wrist):
    """A loose wrist follows the handle position without coupling to its rotation."""
    if rotation is None or wrist == "loose":
        return None
    return moved[:3, :3] @ rotation


def operate(env, fixture, value, speed=None, tolerance=None, strokes=None, profile=None):
    """Grasp a fixture's handle and drive its joint to `value` while the hand follows.

    The joint is driven directly (assisted), and only while the hand holds the handle: where the
    arm cannot follow further (a knob turned 270 degrees), the hand lets go, grasps again and goes
    on, up to `strokes` grasps (OPERATE_STROKES unless the task sets it), as a person turns a dial.
    """
    from .process_skills import fixture_motion

    choices = _operate_options(env)
    if profile is None:
        # The task's config/benchmark.json "operate.profile" opts the fixture push into a
        # specific time scaling; without it the historical smoothstep schedule is unchanged.
        profile = choices.get("profile", "smoothstep")
    if strokes is None:
        strokes = int(choices.get("strokes", OPERATE_STROKES))
    restation = choices.get("restation") or {}
    retries, step_m = int(restation.get("retries", 0)), float(restation.get("step_m", 0.0))
    through = choices.get("stance") == "reach_through"
    model = env.task.fixtures.get(fixture)
    if model is None:
        raise SkillFailed(f"unknown fixture {fixture!r}")
    value = float(np.clip(value, min(model.limits), max(model.limits)))
    current = env.backend.fixture_value(fixture)
    tolerance = tolerance if tolerance is not None else (0.01 if model.type == "revolute" else 0.003)
    if abs(value - current) <= tolerance:
        return
    values = fixture_motion(current, value, speed, model.type, profile)
    station, handle, outward, rotation = None, None, None, None
    side_handle = model.type == "prismatic" and choices.get("handle") == "robot_side"
    stall = 0
    while True:
        deeper = stall * step_m  # each retry plans the stance for a grasp point this much further in
        try:
            for fraction in HANDLE_FRACTIONS if model.type == "revolute" and not model.small else (1.0,):
                surface, normal = (_robot_side_handle(model, env.base, current) if side_handle
                                   else model.handle(current, fraction))
                if not model.small and not getattr(model, "one_sided_handle", False) \
                        and normal @ (np.array([env.base["x"], env.base["y"], surface[2]]) - surface) < 0:
                    normal = -normal  # the side facing the robot
                # Hover just off the handle surface: a grasp centre on the surface puts the fingers inside it.
                point = surface + PALM_DOWN_HOVER_M * normal
                # `operate.stance = "reach_through"`: the stance is planned for the handle at
                # the end of the travel, so one stance covers the whole assisted path.
                station_point = (_reach_through_station_target(model, env.base, value, normal)
                                 if side_handle and through else point)
                exempt = surface
                if model.small and stations.penetration(env.task.key, [surface + [0, 0, 0.03]])[0] > 0:
                    # Something sits on the knob (a lamp pole through a dimmer ring): no grasp from above.
                    station, handle, outward, rotation, exempt = _knob_side_grip(env, model, current)
                    break
                if model.small:
                    options = [("palm_down", None)]
                else:
                    # First choice: the palm faces the panel, fingers down, thumb tucked. Approached edge-on
                    # or fingers-first, the hand meets the panel 6-10 cm before its grasp centre arrives.
                    heading = math.atan2(-normal[1], -normal[0])
                    if side_handle:
                        options = [(None, None)]  # a free wrist follows a vertical lift
                    else:
                        options = [("palm_facing", s) for s in ("left", "right")] + [(k, None) for k in (None, "forward", "top_down")]
                        declared = getattr(model, "declared_handle", None) or {}
                        if declared.get("grasp"):
                            # The spec names how its handle is held (a door's pull bar is gripped fingers-first): a palm laid
                            # flat against it from the front leaves the approach point 8 cm out, beyond the arm's reach.
                            options = [(declared["grasp"], None)]
                for kind, hand in options:
                    try:
                        # A stalled approach re-stations with reach margin: the stance is planned for a
                        # grasp point `deeper` along the outward, so the arm over-reaches the handle by
                        # that much (the physics arm runs short of the kinematic plan mid-swing).
                        # The margin is taken at the stance target (`station_point`, the end-of-travel
                        # grasp under `operate.stance = "reach_through"`, else the handle itself).
                        reach_point = station_point if deeper <= 0 or model.small else station_point - deeper * normal
                        if hand is None:
                            station = _station(env, reach_point, kinds=(kind,), exempt=exempt)
                            wanted = None if kind is None else stations.hand_rotation(kind, station["yaw"], station["side"])
                        else:
                            wanted = stations.hand_rotation(kind, heading, hand)
                            station = {**_station(env, reach_point, sides=(hand,), rotation=wanted, fallback=False,
                                                  exempt=exempt), "grasp": kind}
                        handle, outward, rotation = point, normal, wanted
                        break
                    except SkillFailed:
                        station = None
                if station is not None:
                    break
            if station is None:
                raise SkillFailed(f"no collision-free stance reaches the {fixture} handle")
            move_base(env, station["x"], station["y"], station["yaw"], station["pelvis_z"], station["pitch"])
            side = station["side"]
            robot = np.array([env.base["x"], env.base["y"], handle[2]])
            toward = robot - handle
            if outward @ toward < 0:
                outward = -outward  # approach from the side facing the robot
            pre = handle + 0.08 * outward
            start = np.asarray(env.tcp_pose(side)["position"])
            cruise = max(start[2], pre[2]) + 0.03
            flat = station.get("grasp") in ("palm_down", "palm_facing")
            _hand(env, side, 0.0, tuck_thumb=flat)
            _move_tcp(env, side, [start, [start[0], start[1], cruise], [pre[0], pre[1], cruise], pre],
                      DEFAULT_SPEED_MPS, rotation, settle=False)
            # A knob may only be touched from the side; a handle is held once the hand is against the
            # panel next to it (some scenes model the panel around a handle as static geometry).
            touch = (*model.box(current), np.inf if model.small else HANDLE_TOUCH_REACH_M)
            grip = _reach_handle(env, side, pre, handle, rotation, touch=touch,
                                 tracked=choices.get("approach") == "tracked")
            break
        except HandleStall as stalled:
            if stall >= retries:
                raise
            stall += 1
            station = None
            # The handle's real pose now: the door may have settled mid-swing while the hand stalled.
            current = env.backend.fixture_value(fixture)
            values = fixture_motion(current, value, speed, model.type, profile)
            env.recorder.event(env.elapsed, "operate_restation", fixture=fixture, attempt=stall,
                               deeper_m=stall * step_m, reason=str(stalled))
    _hand(env, side, _safe_closure(env, side, 1.0, flat), tuck_thumb=flat)
    env.hold_handle(side, fixture)
    # Follow the handle from where the hand actually holds it, held a little off the panel:
    # under physics the panel is moved directly, and a hand lagging behind it gets shoved.
    standoff = 0.0 if model.small else HANDLE_STANDOFF_M
    local = np.linalg.inv(model.transform(current)) @ np.append(grip + standoff * outward, 1.0)
    holding, reached = True, current
    for v in values:
        point = (model.transform(v) @ local)[:3]
        moved = model.transform(v) @ np.linalg.inv(model.transform(current))
        # The hand keeps its grip on the moving handle: a knob turns the wrist with it.
        joints, info = _solve(env, side, point, _follow_rotation(rotation, moved, choices.get("wrist")),
                              rotation_weight=0.3)
        if info["position_error_m"] > 0.03:
            holding = False
            env.recorder.event(env.elapsed, "release_handle", fixture=fixture, value=reached)
            break
        env.backend.set_fixture(fixture, v)
        reached = v
        _tick(env, joints)
    env.recorder.event(env.elapsed, "operate", fixture=fixture, value=value, held_to_end=holding)
    env.release_handle(side)
    _release(env, side)
    tcp = np.asarray(env.tcp_pose(side)["position"])
    _move_tcp(env, side, [tcp, tcp + 0.08 * (outward if holding else np.array([0, 0, 1.0]))],
              DEFAULT_SPEED_MPS, settle=False)
    if not holding and strokes > 1 and abs(reached - current) > tolerance:
        operate(env, fixture, value, speed, tolerance, strokes - 1, profile)
    measured = float(env.backend.fixture_value(fixture))
    error = abs(measured - value)
    endpoint_ok = math.isfinite(measured) and error <= tolerance
    env.recorder.event(env.elapsed, "fixture_endpoint", fixture=fixture, requested_value=value,
                       measured_value=measured, error=error, tolerance=tolerance, passed=endpoint_ok)
    if not endpoint_ok:
        raise SkillFailed(f"{fixture} measured endpoint {measured:.6g} did not reach {value:.6g} "
                          f"within tolerance {tolerance:.6g}")


SKILLS = {"pick": pick, "place": place, "move_base": move_base, "set_table_height": set_table_height,
          "fold": fold, "unfold": lambda env, object, **kw: fold(env, object, folded=False, **kw),
          "operate": operate}
