"""Persona task definitions and evaluation; no simulator imports.

Both users want the same final tray; the order in which items reach the tray is the persona check.
"""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.process_task_logic import ProcessTaskLogic
from scripts.task_kit import plan as _plan


class Logic(ProcessTaskLogic):
    pass


_logic = Logic(Path(__file__).resolve().parent)
ROOT, CONFIG, PERSONAS, CRITERIA = _logic.root, _logic.config, _logic.personas, _logic.criteria
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
reference_trajectory = _logic.reference_trajectory
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation


def plan(persona):
    return _plan(_logic, persona)


def _plan_tucked_station(task_key, target, side, rotation, prefer_xy=None, accept=None, accept_limit=6):
    """Orientation-constrained station search with the holding hand's thumb kept tucked.

    `stations.plan_station` tucks the thumb for `palm_down` grasps, whereas a `rotation`
    call tests an open thumb that dips 9 cm below the grasp centre into the counter body
    under thin tableware (fork, knife). All collision margins and fold checks match
    `stations.plan_station`.
    """
    import math
    import numpy as np
    from persona_robot_bench.control import g1, stations

    target = np.asarray(target, dtype=float)
    candidates = []
    for z in (0.79, 0.72, 0.65, 0.58):
        for r in np.arange(0.25, 0.85, 0.05):
            for a in np.radians(np.arange(0, 360, 10)):
                x, y = target[0] - r * math.cos(a), target[1] - r * math.sin(a)
                if not stations.footprint_clear(task_key, x, y, z):
                    continue
                travel = math.dist((x, y), prefer_xy) if prefer_xy is not None else 0.0
                for pitch in (0, 15, 25):
                    cost = round(r, 3) + 0.5 * (g1.STANDING_PELVIS_Z - z) + 0.004 * pitch + 0.1 * travel
                    candidates.append((cost, x, y, a, z, math.radians(pitch)))
    tuck = {j: v for j, v in g1.THUMB_TUCK.items() if j.startswith(side)}
    other = "right" if side == "left" else "left"
    attempts, rejected = 0, []
    for _, x, y, yaw, z, pitch in sorted(candidates):
        if any(math.hypot(x - rx, y - ry) < 0.15 and abs((yaw - ryaw + math.pi) % (2 * math.pi) - math.pi) < 0.5
               for rx, ry, ryaw in rejected):
            continue
        base = stations.base_matrix(x, y, yaw, z, pitch)
        if stations.reach(target, base, side, iterations=25)[1] > 0.05:
            continue
        attempts += 1
        if attempts > 400:
            return None
        q, error, rot_error = stations.reach(target, base, side, rotation)
        q = {**q, **tuck}
        if (error < 0.01 and rot_error < stations.ROTATION_TOLERANCE_RAD
                and stations.arm_clear(task_key, q, base, side)
                and stations.free_fold(task_key, q, base, other) is not None
                and stations._walkable(task_key, prefer_xy, (x, y), z)):
            found = {"x": float(x), "y": float(y), "yaw": float(yaw), "pelvis_z": float(z),
                     "pitch": float(pitch), "side": side, "grasp": "given",
                     "q": {k: float(v) for k, v in q.items()}, "error_m": float(error)}
            if accept is None or accept(found):
                return found
            rejected.append((x, y, yaw))
            accept_limit -= 1
            if accept_limit <= 0:
                return None
    return None


def _tucked_station(env, target, side, rotation, fallback=True, accept=None):
    import numpy as np
    from persona_robot_bench.control import skills, stations

    prefer_xy = (env.base["x"], env.base["y"])
    if accept is not None:
        found = _plan_tucked_station(env.task.key, target, side, rotation, prefer_xy=prefer_xy,
                                     accept=accept, accept_limit=skills.ACCEPT_LIMIT)
        if found is not None:
            seeds = env.__dict__.setdefault("_seed_postures", [])
            seeds.insert(0, found["q"])
            del seeds[4:]
            return found
    cache = env.__dict__.setdefault("_station_cache", {})
    key = (tuple(np.round(np.asarray(target, float), 2)), (side,), tuple(map(str, stations.GRASP_KINDS)),
           tuple(np.round(rotation, 2).ravel()), False, True, True)
    if key not in cache:
        cache[key] = _plan_tucked_station(env.task.key, target, side, rotation, prefer_xy=prefer_xy)
        if cache[key] is None and fallback:
            cache[key] = stations.plan_station(env.task.key, target, sides=(side,),
                                               prefer_xy=prefer_xy, check_free=True)
    if cache[key] is None:
        raise skills.SkillFailed(f"no collision-free stance reaches {np.round(target, 3).tolist()}")
    seeds = env.__dict__.setdefault("_seed_postures", [])
    seeds.insert(0, cache[key]["q"])
    del seeds[4:]
    return cache[key]


def _place(env, object, position, orientation_wxyz=None, approach="from_above", via=None,
           speed_mps=0.30, near_target=None, keep_level=True, yaw_options_deg=(0,),
           yaw_fallback_deg=(), release=True, carry_yaw_deg=None, lift_m=None,
           careful_folds=False, ik_seed=None, handover=None):
    """Place held tableware while counting a palm-down grasp's tucked thumb during stance vetting."""
    import math
    import numpy as np
    from persona_robot_bench.control import g1, motion, skills
    from persona_robot_bench.kinematics import pose_matrix

    held = getattr(env, "held", {})
    side = next((s for s, (n, _) in held.items() if n == object), None)
    if (side is None or handover or carry_yaw_deg
            or any(s in held for s in ("left", "right") if s != side)
            or not skills._thumb_tucked(env, side)):
        return skills.place(
            env, object, position, orientation_wxyz=orientation_wxyz, approach=approach, via=via,
            speed_mps=speed_mps, near_target=near_target, keep_level=keep_level,
            yaw_options_deg=yaw_options_deg, yaw_fallback_deg=yaw_fallback_deg, release=release,
            carry_yaw_deg=carry_yaw_deg, lift_m=lift_m, careful_folds=careful_folds,
            ik_seed=ik_seed, handover=handover,
        )
    goal = np.asarray(position, float) + [0, 0, skills.RELEASE_HEIGHT_M]
    _, relative = env.held[side]
    now_q = motion.matrix_pose(env.backend.object_matrix(object))["orientation_wxyz"]
    now_q = skills._turn(now_q, -env.__dict__.get("_carry_turns", {}).pop(object, 0))
    base_q = orientation_wxyz or now_q
    turning = lambda q: abs((skills._yaw(q) - skills._yaw(now_q) + math.pi) % (2 * math.pi) - math.pi)
    candidates = (sorted((skills._turn(base_q, d) for d in yaw_options_deg), key=turning)
                  + sorted((skills._turn(base_q, d) for d in yaw_fallback_deg), key=turning))
    if not candidates:
        raise skills.SkillFailed("place requires at least one yaw candidate")

    def path_from(goal_q):
        def accept(st):
            start = motion.base_pose_matrix(st) @ skills._stance_carry(env, side, object, st)
            start_q = motion.matrix_pose(start)["orientation_wxyz"]
            carry_q = motion.yaw_only(start_q) if keep_level else start_q
            return skills._plan_placing(env, side, object, start[:3, 3], goal, carry_q, goal_q, approach, via,
                                        speed_mps, near_target, base=st, probe=True) is not None
        return accept

    station = None
    for goal_q_world in candidates:
        palm_goal = pose_matrix(goal, goal_q_world) @ np.linalg.inv(relative)
        tcp_goal = (palm_goal @ np.append(g1.TCP_OFFSET[side], 1.0))[:3]
        try:
            station = _tucked_station(env, tcp_goal, side, palm_goal[:3, :3],
                                      fallback=goal_q_world is candidates[-1],
                                      accept=path_from(goal_q_world))
            orientation_wxyz = goal_q_world
            break
        except skills.SkillFailed:
            if goal_q_world is candidates[-1]:
                raise
    vetted = None
    if (any(abs(station[k] - env.base[k]) > 0.02 for k in ("x", "y", "pelvis_z"))
            or abs(station["yaw"] - env.base["yaw"]) > 0.05):
        walk_speed = min(skills.WALK_SPEED_MPS * 1.5, max(0.12, speed_mps))
        vetted = skills._stance_carry(env, side, object, station)
        skills._clear_for_stance(env, side, object, station, speed_mps, walk_speed)
        skills.move_base(env, station["x"], station["y"], station["yaw"], station["pelvis_z"], station["pitch"],
                         speed_mps=walk_speed)

    def plan_insertion(fallback):
        current = env.backend.object_matrix(object)
        start_q = motion.matrix_pose(current)["orientation_wxyz"]
        carry_q = motion.yaw_only(start_q) if keep_level else start_q
        return skills._plan_placing(env, side, object, current[:3, 3], goal, carry_q, orientation_wxyz or start_q,
                                    approach, via, speed_mps, near_target, fallback=fallback)

    planned = plan_insertion(fallback=vetted is None)
    if planned is None:
        skills._restore_carry(env, side, object, vetted, speed_mps)
        planned = plan_insertion(fallback=True)
    points, turn, inward, speeds, orientation, joints = planned
    if joints:
        skills._follow_joints(env, joints)
    skills._carry(env, side, points, speeds, orientation, tolerance=skills.PLACE_TOLERANCE_M,
                  home_in_m=skills.HOME_IN_M, steady=ik_seed == "commanded")
    if not release:
        return
    skills._let_go(env, side, object, points, turn, inward, speed_mps, careful_folds=careful_folds)


skill_handlers = {"place": _place}
