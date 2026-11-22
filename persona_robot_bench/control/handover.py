"""Opt-in regrasp: the hand holding an object turns it over and gives it to the other hand.

A flat object picked with the hover grasp (palm on its top face) cannot be set down upside down by
that hand: turned over, the palm is under it. A task's spec enables the regrasp per user and object
(config/benchmark.json "expert": {"handover": {user: {object: {...}}}}); the expert then passes the
settings as `handover` to that object's `place`, which starts here. No other task reaches this code.

  0. The robot steps back from the furniture it picked the object up at (room for the other arm).
  1. The holding hand carries the object in front of the chest and turns it half round about its
     fingers (forearm roll), keeping it level at the end, upside down; the torso straightens meanwhile.
  2. The other hand comes down onto what is now the object's top face, palm down, at the pose the goal
     needs: `receive` lists finger headings (world, at the goal) with the grasp centre's world x, y
     offset from the object's centre there, `receive_hover_m` puts the grasp centre above the top face
     and `receive_closure` caps how far the fingers close (0: they stay straight).
  3. It takes the object over; the first hand lets go, moves away below the object and folds.
  `place` then carries it as held (not levelled); `carry_max_step_rad` spreads any larger joint step of
  that carry over several control periods, and `retreat_back_m` backs the hand toward the robot before
  it rises after letting go.

Everything is planned before the arms move. The turn is a joint trajectory streamed from the
commanded posture (no IK branch switch mid-way); it leaves the torso upright, and the receiving arm,
which runs with the waist locked while the other hand holds the object (skills._solve), is solved
about that torso: a smoothstep joint-space move from its fold to above the object (from the folded,
nearly straight arm, streamed IK cannot raise the hand smoothly), then a straight descent planned
from that posture. If no plan is found, the arms do not move; if the receiving hand ends out of grasp
range, it backs away and the object is turned back before failing, so the expert's put-back finds it
as it was picked.
"""
import itertools
import math

import numpy as np

from ..kinematics import pose_matrix
from . import g1, motion, stations

TURN_RATE_RAD_S = 1.0       # average turning rate of the object (smoothstep timing peaks at 1.5x)
CARRY_SPEED_MPS = 0.15
STEP_JUMP_RAD = 0.10        # largest joint change between two control steps of a planned trajectory
END_ERROR_M = 0.005
END_ROTATION_RAD = 0.06
PRE_M = 0.08                # the receiving hand's last, slow descent onto the object
DESCENT_SPEED_MPS = 0.08
JOINT_SPEED_RAD_S = 1.0     # peak joint speed of the receiving arm's move to above the object
OBJECT_CLEARANCE_M = 0.003  # receiving hand points stay this far outside the object's box until it holds
GIVER_RETREAT_M = 0.06
STEP_BACK_M = (0.35, 0.40, 0.30, 0.45, 0.25)
FORWARD_M = (0.30, 0.26, 0.34)
UP_M = (0.22, 0.18, 0.26)
LATERAL_M = (0.05, 0.0, 0.10)  # toward the receiving hand, from the body's midline
SPIN_DEG = (0, 90, -90)      # extra turn about the vertical while it turns over (mirrored for a left giver)

DEFAULTS = {"receive": None, "receive_hover_m": 0.025, "receive_closure": 0.0, "retreat_back_m": None,
            "carry_max_step_rad": None}


def settings(options):
    """The spec's per-object handover settings over the defaults (`true` or a list entry: defaults)."""
    overrides = {k: v for k, v in options.items() if v is not None} if isinstance(options, dict) else {}
    return {**DEFAULTS, **overrides}


def _skills():
    from . import skills  # skills imports this module lazily; the reverse import is also kept lazy
    return skills


def hand_over(env, side, name, position, orientation_wxyz, yaw_options_deg, options):
    """Turn the object held by `side` over and give it to the other hand. Returns (receiving side, the
    goal headings (offsets of `yaw_options_deg`) the receiving grasp was planned for)."""
    skills = _skills()
    other = "left" if side == "right" else "right"
    if other in env.held:
        raise skills.SkillFailed(f"{other} hand is busy: no handover of {name}")
    opts = settings(options)
    _step_back(env)
    base = motion.base_pose_matrix(env.base)
    q0 = skills._commanded(env)
    grasps = _receiving_grasps(env, other, name, position, orientation_wxyz, yaw_options_deg, opts)
    if not grasps:
        raise skills.SkillFailed(f"no receiving grasp for {name} at its goal")
    stance_ok = {}
    tried = 0
    for turn in _turns(env, side, name, q0, base):
        for yaw, heading, relative, palm_goal in grasps:
            tried += 1
            reach = _reach(env, other, side, name, turn, relative, q0, base, opts)
            if reach is None:
                continue
            key = (yaw, heading)
            if key not in stance_ok:  # the receiving hand must also be able to set it down there
                tcp_goal = (palm_goal @ np.append(g1.TCP_OFFSET[other], 1.0))[:3]
                stance_ok[key] = stations.plan_station(env.task.key, tcp_goal, sides=(other,),
                                                       rotation=palm_goal[:3, :3],
                                                       prefer_xy=(env.base["x"], env.base["y"])) is not None
            if not stance_ok[key]:
                continue
            env.recorder.event(env.elapsed, "handover_planned", object=name, giver=side, receiver=other,
                               goal_yaw_deg=yaw, heading_deg=heading, point=[float(v) for v in turn["point"]],
                               turn_deg=round(math.degrees(turn["angle"])), spin_deg=turn["spin"], candidates=tried)
            _execute(env, side, other, name, turn, reach, relative, opts)
            return other, [yaw]
    raise skills.SkillFailed(f"no handover plan for {name} ({tried} candidates)")


def _step_back(env):
    """Walk straight back from where the object was picked up: the receiving arm hangs folded beside
    the body, and raising it in front sweeps the space the furniture fills next to a pick stance."""
    skills = _skills()
    heading = np.array([math.cos(env.base["yaw"]), math.sin(env.base["yaw"])])
    for back in STEP_BACK_M:
        x, y = np.array([env.base["x"], env.base["y"]]) - back * heading
        if (stations.footprint_clear(env.task.key, x, y, env.base["pelvis_z"])
                and motion.plan_base_path(env.task.key, (env.base["x"], env.base["y"]), (x, y),
                                          env.base["pelvis_z"]) is not None):
            skills.move_base(env, float(x), float(y), env.base["yaw"], env.base["pelvis_z"], env.base.get("pitch", 0.0))
            return back
    return 0.0


def _receiving_grasps(env, other, name, position, orientation_wxyz, yaw_options_deg, opts):
    """(goal yaw offset, finger heading, object pose in the receiving palm frame, palm pose at the goal)
    for every acceptable goal heading the receiving pose is defined for: the palm pose at the goal is
    fixed by the settings (world frame), so each goal heading of the object gives another hold."""
    skills = _skills()
    cfg = env.task.config["objects"][name]
    size = np.asarray(cfg["size"], float)
    offset = np.asarray(cfg.get("bounds_offset", [0, 0, 0]), float)
    holds = opts["receive"] or [{"heading_deg": math.degrees(env.base["yaw"]), "offset_m": [0.0, 0.0]}]
    goal = np.asarray(position, float) + [0, 0, skills.RELEASE_HEIGHT_M]
    out = []
    # Half turns of a symmetric goal come first: they keep the object where the settings put the hand.
    yaws = sorted(set(yaw_options_deg), key=lambda d: (min(abs(d), abs(abs(d) - 180)) > 1e-6, abs(d)))
    for yaw in yaws:
        pose = pose_matrix(goal, skills._turn(orientation_wxyz, yaw))
        center = pose[:3, 3] + pose[:3, :3] @ offset
        half_z = float(np.abs(pose[2, :3]) @ size) / 2
        for hold in holds:
            heading = float(hold["heading_deg"])
            hold_offset = hold.get("offset_m")
            dx, dy = (0.0, 0.0) if hold_offset is None else hold_offset
            tcp = center + [dx, dy, half_z + opts["receive_hover_m"]]
            rotation = stations.hand_rotation("palm_down", math.radians(heading), other)
            palm = np.eye(4)
            palm[:3, :3] = rotation
            palm[:3, 3] = tcp - rotation @ np.asarray(g1.TCP_OFFSET[other])
            out.append((yaw, heading, np.linalg.inv(palm) @ pose, palm))
    return out


def _rotation(axis, angle):
    x, y, z = axis
    c, s, t = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return np.array([[c + x * x * t, x * y * t - z * s, x * z * t + y * s],
                     [y * x * t + z * s, c + y * y * t, y * z * t - x * s],
                     [z * x * t - y * s, z * y * t + x * s, c + z * z * t]])


def _turns(env, side, name, q0, base):
    """Planned turn-overs, preferred first: the object carried to a point in front of the chest while
    turning half round about the holding hand's finger axis (either way round), with no extra turn about
    the vertical first, then a quarter turn either way (which hold the receiving hand can reach depends on
    the object's heading). Each is a list of joint targets, one per control step, from the commanded
    posture. The torso straightens meanwhile (a pick can leave it twisted and leaning at its limits, the
    other arm folded low beside it); the holding arm is solved about it, and the folded arm it swings
    along must stay out of furniture."""
    skills = _skills()
    _, relative = env.held[side]
    inverse = np.linalg.inv(relative)
    tcp_local = np.append(g1.TCP_OFFSET[side], 1.0)
    other = "left" if side == "right" else "right"
    start = env.backend.object_matrix(name)
    palm = env.backend.link_pose(g1.PALM[side])
    axis = palm[:3, 0].copy()
    axis[2] = 0.0
    if np.linalg.norm(axis) < 0.3:
        return
    axis /= np.linalg.norm(axis)
    heading = np.array([math.cos(env.base["yaw"]), math.sin(env.base["yaw"]), 0.0])
    toward_other = np.array([-heading[1], heading[0], 0.0]) * (1.0 if other == "left" else -1.0)
    model = g1.model()
    arm = g1.ARM[side]
    waist = {j: q0.get(j, 0.0) for j in g1.WAIST}
    moving = arm + g1.WAIST
    spins = SPIN_DEG if side == "right" else tuple(-d for d in SPIN_DEG)
    for spin, up, forward, lateral, angle in itertools.product(spins, UP_M, FORWARD_M, LATERAL_M, (math.pi, -math.pi)):
        point = (np.array([env.base["x"], env.base["y"], env.base["pelvis_z"] + up])
                 + forward * heading + lateral * toward_other)
        duration = max(1.0, float(np.linalg.norm(point - start[:3, 3])) / CARRY_SPEED_MPS, abs(angle) / TURN_RATE_RAD_S)
        steps = int(math.ceil(duration * 30))
        tracker = motion.ArmTracker(q0)
        previous = {j: q0.get(j, 0.0) for j in moving}
        joints, ok, info = [], True, None
        for k in range(1, steps + 1):
            s = motion.smoothstep(k / steps)
            m = np.eye(4)
            m[:3, :3] = _rotation((0.0, 0.0, 1.0), math.radians(spin) * s) @ _rotation(axis, angle * s) @ start[:3, :3]
            m[:3, 3] = start[:3, 3] + (point - start[:3, 3]) * s
            p = m @ inverse
            torso = {j: v * (1.0 - s) for j, v in waist.items()}
            tracker.q.update(torso)
            step, info = tracker.solve(side, env.base, (p @ tcp_local)[:3], p[:3, :3], rotation_weight=0.8, waist=False)
            step = {**torso, **step}
            if max(abs(step[j] - previous[j]) for j in moving) > STEP_JUMP_RAD:
                ok = False
                break
            previous = step
            joints.append(step)
            if k % 3 == 0 or k == steps:
                held = model.fk(tracker.q, g1.PALM[side], base) @ relative
                if (not stations.arm_clear(env.task.key, tracker.q, base, side)
                        or not skills._free_arm_clear(env, other, tracker.q)
                        or skills._object_overlap(env, name, held) > skills.PLACE_CLEARANCE_M):
                    ok = False
                    break
        if not ok or info["position_error_m"] > END_ERROR_M or info.get("rotation_error_rad", 0.0) > END_ROTATION_RAD:
            continue
        end = model.fk(tracker.q, g1.PALM[side], base) @ relative
        yield {"joints": joints, "q": dict(tracker.q), "object": end, "point": point, "angle": angle, "spin": spin,
               "start": {j: q0.get(j, 0.0) for j in moving}}


def _hand_q(q, side, closure):
    return {**q, **motion.hand_targets(side, closure), **{j: v for j, v in g1.THUMB_TUCK.items() if j.startswith(side)}}


def _clear_of_object(env, name, matrix, points, margin=OBJECT_CLEARANCE_M):
    cfg = env.task.config["objects"][name]
    half = np.asarray(cfg["size"], float) / 2 + margin
    center = matrix[:3, 3] + matrix[:3, :3] @ np.asarray(cfg.get("bounds_offset", [0, 0, 0]), float)
    local = (np.asarray(points) - center) @ matrix[:3, :3]
    return not np.any(np.all(np.abs(local) < half, axis=1))


def _reach(env, other, side, name, turn, relative, q0, base, opts):
    """The receiving arm's plan for a turn-over and a hold, or None: a joint-space move from its fold
    to 8 cm above the hold (the folded arm hangs nearly straight, where streamed IK cannot raise the
    hand smoothly), then the straight descent onto the hold streamed from there; the waist is held as
    the turn leaves it. Every sample is out of furniture and the arm out of the object's box. Of the
    postures above the hold, the one nearest the fold whose move is clear is used."""
    model = g1.model()
    arm = g1.ARM[other]
    held = turn["object"]
    palm = held @ np.linalg.inv(relative)
    tcp_local = np.append(g1.TCP_OFFSET[other], 1.0)
    tcp = (palm @ tcp_local)[:3]
    q_turned = dict(turn["q"])
    fold = {j: q_turned.get(j, 0.0) for j in arm}
    hand = np.array(["hand" in link for link in g1.sample_links(other)])

    def clear(q, near=False):
        q = _hand_q({**q_turned, **q}, other, 0.0)
        sample = g1.collision_points(q, base, (other,))[other]
        return (stations.arm_clear(env.task.key, q, base, other)
                and _clear_of_object(env, name, held, sample[hand] if near else sample))

    candidates = []
    for seed in (q_turned, {**q_turned, **{j: g1.HOME.get(j, 0.0) for j in arm}},
                 {**q_turned, **g1.FOLDS[other][1]}, {**q_turned, **g1.FOLDS[other][2]}):
        above = motion.ArmTracker(seed)
        _, info = above.solve(other, env.base, tcp + [0, 0, PRE_M], palm[:3, :3], rotation_weight=0.8,
                              iterations=150, waist=False)
        if info["position_error_m"] <= END_ERROR_M and info.get("rotation_error_rad", 0.0) <= END_ROTATION_RAD:
            pre = {j: above.q[j] for j in arm}
            candidates.append((max(abs(pre[j] - fold[j]) for j in arm), pre))
    for jump, pre in sorted(candidates, key=lambda c: c[0]):
        if not all(clear({j: fold[j] + (pre[j] - fold[j]) * f for j in arm})
                   for f in np.linspace(0.0, 1.0, max(8, int(jump / 0.03) + 1))[1:]):
            continue
        steps = max(10, int(math.ceil(PRE_M / DESCENT_SPEED_MPS * 30)))
        tracker = motion.ArmTracker({**q_turned, **pre})
        previous, descent, ok, info = dict(pre), [], True, None
        for k in range(1, steps + 1):
            s = motion.smoothstep(k / steps)
            step, info = tracker.solve(other, env.base, tcp + [0, 0, PRE_M * (1 - s)], palm[:3, :3],
                                       rotation_weight=0.8, waist=False)
            if max(abs(step[j] - previous[j]) for j in arm) > STEP_JUMP_RAD or (
                    (k % 3 == 0 or k == steps) and not clear(step, near=True)):
                ok = False
                break
            previous = step
            descent.append(step)
        if not ok or info["position_error_m"] > END_ERROR_M or info.get("rotation_error_rad", 0.0) > END_ROTATION_RAD:
            continue
        return {"pre": pre, "descent": descent, "tcp": tcp, "palm": palm}
    return None


def _closure(env, other, name, cap):
    """Closure up to `cap`, before the fingers enter the object or reach below its bottom face: in the air
    nothing stops them, and fingers under the object would be set down onto (into) its support."""
    skills = _skills()
    if cap <= 0.0:
        return 0.0
    limit = skills._safe_closure(env, other, cap, True, obj=name)
    center, height = skills._object_box(env, name)
    bottom = center[2] - height / 2
    q = dict(env.backend.joint_positions())
    base = env.backend.base_pose()
    fingers = np.array([any(f in link for f in ("index", "middle")) for link in g1.sample_links(other)])
    best = 0.0
    for c in np.linspace(0.0, limit, 11)[1:]:
        if g1.collision_points(_hand_q(q, other, c), base, (other,))[other][fingers][:, 2].min() < bottom + 0.002:
            break
        best = float(c)
    return best


def _stream(env, joints):
    skills = _skills()
    for step in joints:
        skills._tick(env, step)
    env.arm.q.update(joints[-1])


def _joint_move(env, goal, speed=JOINT_SPEED_RAD_S):
    """Smoothstep joint-space move from the commanded targets (the measured joints lag under physics),
    peak joint speed about `speed`."""
    skills = _skills()
    start = {j: env.targets.get(j, env.arm.q.get(j, 0.0)) for j in goal}
    jump = max(abs(goal[j] - start[j]) for j in goal)
    steps = max(3, int(math.ceil(30 * 1.5 * jump / speed)))
    for k in range(1, steps + 1):
        s = motion.smoothstep(k / steps)
        skills._tick(env, {j: start[j] + (goal[j] - start[j]) * s for j in goal})
    env.arm.q.update(goal)


def _execute(env, side, other, name, turn, reach, relative, opts):
    skills = _skills()
    tcp_local = np.append(g1.TCP_OFFSET[side], 1.0)
    # 1. Turn it over in front of the chest.
    _stream(env, turn["joints"])
    giver_tcp = ((turn["object"] @ np.linalg.inv(env.held[side][1])) @ tcp_local)[:3]
    skills._settle(env, side, giver_tcp, turn["joints"][-1], tolerance=0.01)
    now = env.backend.object_matrix(name)
    env.recorder.event(env.elapsed, "handover_turned", object=name, hand=side, up_z=float(now[2, 2]),
                       position=[float(v) for v in now[:3, 3]])
    # 2. The receiving hand: open, thumb tucked; to above the object; straight down onto it.
    skills._hand(env, other, 0.0, tuck_thumb=True)
    _joint_move(env, reach["pre"])
    _stream(env, reach["descent"])
    skills._settle(env, other, reach["tcp"], reach["descent"][-1])
    skills._hand(env, other, _closure(env, other, name, float(opts["receive_closure"])), tuck_thumb=True)
    tcp = np.asarray(env.tcp_pose(other)["position"])
    distance = env._distance_to_object(name, tcp)
    if distance > env.grasp_distance:
        _back_out(env, side, other, turn, reach)
        raise skills.SkillFailed(f"{other} hand {distance:.3f} m from {name}: no handover")
    # 3. Take it over. Within a centimetre of the planned hold the object is held as planned (the hold
    # was chosen for the goal); farther off, where it is.
    palm = env.backend.link_pose(g1.PALM[other])
    actual = np.linalg.inv(palm) @ env.backend.object_matrix(name)
    planned = np.linalg.norm(actual[:3, 3] - relative[:3, 3]) < 0.01
    env.held.pop(side)
    env.recorder.event(env.elapsed, "detach", object=name, hand=side)
    env.held[other] = (name, relative if planned else actual)
    env.recorder.event(env.elapsed, "attach", object=name, hand=other, distance_m=float(distance))
    env.recorder.event(env.elapsed, "handover", object=name, giver=side, receiver=other, distance_m=float(distance),
                       as_planned=bool(planned))
    # 4. The first hand lets go, moves away below the object and folds.
    skills._release(env, side)
    tcp_g = np.asarray(env.tcp_pose(side)["position"])
    heading = np.array([math.cos(env.base["yaw"]), math.sin(env.base["yaw"]), 0.0])
    down = tcp_g - [0, 0, GIVER_RETREAT_M]
    skills._move_tcp(env, side, [tcp_g, down, down - 0.08 * heading], skills.DEFAULT_SPEED_MPS, settle=False,
                     commanded_seed=True)
    skills.ready(env, side)


def _back_out(env, side, other, turn, reach):
    """Undo a handover that did not take: the receiving hand rises and folds, the object turns back."""
    skills = _skills()
    _stream(env, list(reversed(reach["descent"]))[1:] + [reach["pre"]])
    skills.ready(env, other)
    _stream(env, list(reversed(turn["joints"]))[1:] + [turn["start"]])
