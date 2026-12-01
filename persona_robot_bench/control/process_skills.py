"""Process-aware skill primitives using the normal controller and recorded physics.

These actions never change task checks or write trajectory samples. Fixed-base
placement lets a planner preserve a route constraint after choosing its stance.
"""
import math

import numpy as np

from . import g1, motion, skills, stations


def held_arm_station(env, target, sides, rotation, kinds, exempt, accept):
    """Vet automatic stations with the same fixed waist used during execution."""
    def reachable(station):
        side = station["side"]
        wanted = rotation
        if wanted is None and station.get("grasp") is not None:
            wanted = stations.hand_rotation(station["grasp"], station["yaw"], side)
        seed = {**env.arm.q, **{j: station["q"][j] for j in g1.ARM[side]}}
        trial = motion.ArmTracker(seed)
        _, info = trial.solve(side, station, target, wanted, iterations=150, waist=False)
        if (info["position_error_m"] >= 0.01
                or info.get("rotation_error_rad", 0) >= stations.ROTATION_TOLERANCE_RAD
                or not stations.arm_clear(env.task.key, trial.q, motion.base_pose_matrix(station), side, exempt=exempt)):
            return False
        station["q"] = dict(trial.q)
        return accept is None or accept(station)
    return stations.plan_station(env.task.key, target, sides=sides, rotation=rotation, kinds=kinds,
                                 prefer_xy=(env.base["x"], env.base["y"]), exempt=exempt,
                                 check_free=False, accept=reachable, accept_limit=20)


def fixed_grasp_station(env, target, sides, kind, hand_yaw=None):
    """Find a reachable grasp at the actual posture, including a held other arm."""
    heading = env.base["yaw"] if hand_yaw is None else hand_yaw
    base = motion.base_pose_matrix(env.base)
    for side in sides:
        other = "right" if side == "left" else "left"
        wanted = None if kind is None else stations.hand_rotation(kind, heading, side)
        trial = motion.ArmTracker(env.arm.q)
        _, info = trial.solve(side, env.base, target, wanted, iterations=150, waist=other not in env.held)
        q = trial.q
        if kind == "palm_down":
            q = {**q, **{j: v for j, v in g1.THUMB_TUCK.items() if j.startswith(side)}}
        if (info["position_error_m"] < 0.01
                and info.get("rotation_error_rad", 0) < stations.ROTATION_TOLERANCE_RAD
                and stations.arm_clear(env.task.key, q, base, side)):
            return {**env.base, "side": side, "grasp": kind, "hand_yaw": heading, "q": q}
    raise skills.SkillFailed("no grasp is reachable from the current base and held-arm posture")


def fixture_motion(current, value, speed, joint_type, profile="smoothstep"):
    """Joint samples at 30 Hz; linear motion keeps a requested terminal speed.

    The default exactly preserves ``operate``'s existing smoothstep schedule.
    Linear speed is an upper bound after rounding duration to whole control ticks.
    """
    if profile not in ("smoothstep", "linear", "minimum_jerk"):
        raise skills.SkillFailed("fixture profile must be 'smoothstep', 'linear' or 'minimum_jerk'")
    speed = speed or skills.FIXTURE_SPEED[joint_type]
    if not math.isfinite(speed) or speed <= 0:
        raise skills.SkillFailed("fixture speed must be positive and finite")
    duration = abs(value - current) / speed
    if profile == "smoothstep":
        steps = int(max(1.0, duration) * 30)
        return (current + (value - current) * motion.smoothstep(k / steps)
                for k in range(1, steps + 1))
    if profile == "minimum_jerk":
        # Quintic: zero velocity AND acceleration at both ends, so the hand settles on the
        # handle without the acceleration step a smoothstep leaves at first and last tick.
        steps = int(max(1.0, duration) * 30)
        return (current + (value - current) * motion.minimum_jerk(k / steps)
                for k in range(1, steps + 1))
    steps = max(1, math.ceil(duration * 30))
    return (current + (value - current) * k / steps for k in range(1, steps + 1))


def place_fixed_base(env, object, position, orientation_wxyz=None, approach="from_above", via=None,
                     speed_mps=skills.DEFAULT_SPEED_MPS, near_target=None, keep_level=True,
                     yaw_options_deg=(0,), yaw_fallback_deg=()):
    """Place from the current stance, or fail while keeping the object in hand.

    Unlike ``place``, this action does not select a new stance or move the base.
    It uses the same checked arm/object paths, grasp assist and release controller.
    Yaw options must all be acceptable for the task, as with ordinary placement.
    """
    side = next((s for s, (name, _) in env.held.items() if name == object), None)
    if side is None:
        raise skills.SkillFailed(f"{object} is not held")
    goal = np.asarray(position, float) + [0, 0, skills.RELEASE_HEIGHT_M]
    current = env.backend.object_matrix(object)
    current_q = motion.matrix_pose(current)["orientation_wxyz"]
    carry_q = motion.yaw_only(current_q) if keep_level else current_q
    goal_q = orientation_wxyz or current_q
    turning = lambda q: abs((skills._yaw(q) - skills._yaw(current_q) + math.pi) % (2 * math.pi) - math.pi)
    candidates = (sorted((skills._turn(goal_q, d) for d in yaw_options_deg), key=turning)
                  + sorted((skills._turn(goal_q, d) for d in yaw_fallback_deg), key=turning))
    planned = None
    for candidate in candidates:
        planned = skills._plan_placing(env, side, object, current[:3, 3], goal, carry_q, candidate,
                                       approach, via, speed_mps, near_target, fallback=False)
        if planned is not None:
            break
    if planned is None:
        raise skills.SkillFailed(f"no collision-free placing path for {object} from the current base")
    points, turn, inward, speeds, orientation, joints = planned
    if joints:
        skills._follow_joints(env, joints)
    skills._carry(env, side, points, speeds, orientation,
                  tolerance=skills.PLACE_TOLERANCE_M, home_in_m=skills.HOME_IN_M)
    env.detach(side)
    skills._release(env, side, obj=object)
    tcp = np.asarray(env.tcp_pose(side)["position"])
    if inward is None:
        retreat = [tcp, tcp + [0, 0, 0.08]]
    else:
        out = tcp + [0, 0, 0.01] - np.linalg.norm(points[-1][:2] - points[turn][:2]) * inward
        retreat = [tcp, tcp + [0, 0, 0.01], out, out + [0, 0, 0.06]]
    skills._move_tcp(env, side, retreat, speed_mps, settle=False)
    skills.ready(env, side)


def press_button(env, button, max_duration_s=20.0):
    from .native_skills import press_button as press
    return press(env, button, max_duration_s=max_duration_s)


def operate_handle(env, fixture, value, handle_position, outward, speed=None, profile="smoothstep", strokes=4):
    from .fixture_skills import operate_handle as operate
    return operate(env, fixture, value, handle_position=handle_position, outward=outward,
                   speed=speed, profile=profile, strokes=strokes)


def push_tiles(env, tiles, max_duration_s=30.0):
    from .native_skills import push_tiles as push
    return push(env, tiles, max_duration_s=max_duration_s)


def press_stamp(env, style, max_duration_s=20.0):
    from .native_skills import press_stamp as press
    return press(env, style, max_duration_s=max_duration_s)


def press_shutter(env, wait_for_readiness=False, max_duration_s=30.0):
    from .native_skills import press_shutter as press
    return press(env, wait_for_readiness=wait_for_readiness, max_duration_s=max_duration_s)


def greet(env, style, hold_s=0.6, max_duration_s=40.0):
    from .native_skills import greet as gesture
    return gesture(env, style, hold_s=hold_s, max_duration_s=max_duration_s)


SKILLS = {"place_fixed_base": place_fixed_base, "press_button": press_button, "operate_handle": operate_handle,
          "push_tiles": push_tiles, "press_stamp": press_stamp, "press_shutter": press_shutter, "greet": greet}
