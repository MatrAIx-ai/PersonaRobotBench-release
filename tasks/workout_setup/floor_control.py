"""Floor pick/place with edge grasps, standing transit and clear approach lanes."""
import math

import numpy as np

from persona_robot_bench.control import g1, motion, skills, stations
from persona_robot_bench.control.process_skills import place_fixed_base
from persona_robot_bench.kinematics import pose_matrix


def _boxes(env):
    held = {name for name, _ in env.held.values()}
    boxes = []
    for name in env.task.movable_objects():
        if name in held:
            continue
        pose = env.backend.object_matrix(name)
        half = np.abs(pose[:3, :3]) @ (np.asarray(env.task.config["objects"][name]["size"]) / 2)
        boxes.append({"min": pose[:3, 3] - half, "max": pose[:3, 3] + half})
    return boxes


def _clear(point, boxes, radius=0.20):
    p = np.asarray(point)
    return all(np.linalg.norm(np.maximum(np.maximum(box["min"][:2] - p, p - box["max"][:2]), 0)) >= radius
               for box in boxes)


_BODY_LINKS = tuple(
    link for link in sorted(g1.model().parent_joint.keys())
    if any(k in link for k in ("pelvis", "torso", "waist", "head", "hip", "knee", "ankle"))
)


def _body_clear(q_full, base_m, side, obj_pos, obj_size, margin=0.01):
    other = "right" if side == "left" else "left"
    half = np.asarray(obj_size, float) / 2.0
    for link, fm in g1.model().fk_many(q_full, _BODY_LINKS, base_m).items():
        rad = 0.10 if any(k in link for k in ("torso", "pelvis", "head")) else 0.06
        if float(np.linalg.norm(np.maximum(np.abs(fm[:3, 3] - obj_pos) - half, 0.0))) - rad < margin:
            return False
    for pt in g1.collision_points(q_full, base_m, (other,))[other]:
        if float(np.linalg.norm(np.maximum(np.abs(pt - obj_pos) - half, 0.0))) - 0.02 < margin:
            return False
    return True


def _vet_floor_hover(env, st, q_reach, side, object, goal, cand_q, relative):
    """Ensure crouched open-floor placement has a body-clear overhead hover on the same IK branch."""
    base_m = stations.base_matrix(st["x"], st["y"], st["yaw"], st["pelvis_z"], st["pitch"])
    other = "right" if side == "left" else "left"
    inv_rel = np.linalg.inv(relative)
    palm_g = pose_matrix(goal, cand_q) @ inv_rel
    tcp_g = (palm_g @ np.append(g1.TCP_OFFSET[side], 1))[:3]
    trg = motion.ArmTracker({**g1.HOME, **skills.READY[other], **q_reach})
    _, infog = trg.solve(side, st, tcp_g, palm_g[:3, :3], rotation_weight=0.8, iterations=80, waist=other not in env.held)
    if infog["position_error_m"] > 0.008:
        return False
    cfg = env.task.config["objects"][object]
    legs = motion.leg_targets(st, g1.HOME)
    if not _body_clear({**g1.HOME, **skills.READY[other], **legs, **trg.q}, base_m, side, goal, cfg["size"]):
        return False
    at_goal = skills._object_overlaps(env, object, pose_matrix(goal, cand_q))
    for lift in (0.24, 0.20, 0.28):
        hover = goal + [0, 0, lift]
        palm_h = pose_matrix(hover, cand_q) @ inv_rel
        tcp_h = (palm_h @ np.append(g1.TCP_OFFSET[side], 1))[:3]
        trh = motion.ArmTracker(trg.q)
        _, infoh = trh.solve(side, st, tcp_h, palm_h[:3, :3], rotation_weight=0.8, iterations=80, waist=other not in env.held)
        if infoh["position_error_m"] >= 0.008 or not stations.arm_clear(env.task.key, trh.q, base_m, side):
            continue
        if not _body_clear({**g1.HOME, **skills.READY[other], **legs, **trh.q}, base_m, side, hover, cfg["size"]):
            continue
        poses = skills._sample_poses([hover, goal], [0.15], lambda _: cand_q)
        if not skills._tracks_to_end(side, st, poses, inv_rel, trh.q, waist=other not in env.held):
            continue
        if skills._follow_check(env, side, object, relative, poses, skills.PLACE_CLEARANCE_M,
                                st, every=2, beyond=at_goal, q0=trh.q) is not None:
            continue
        st["hover_q"] = dict(trh.q)
        st["goal_q"] = dict(trg.q)
        st["hover_object"] = object
        st["hover_goal_pose"] = (goal, cand_q)
        return True
    return False


def _station(env, target, rotation, sides, yaws, q_init=None, accept=None):
    boxes = _boxes(env)
    for yaw in yaws:
        direction = np.array([math.cos(yaw), math.sin(yaw)])
        for radius in (0.40, 0.45, 0.50, 0.55, 0.35, 0.30, 0.60):
            xy = np.asarray(target[:2]) - radius * direction
            if not _clear(xy, boxes) or not _clear(xy + 0.18 * direction, boxes, radius=0.08):
                continue
            for height in (0.79, 0.72, 0.65, 0.50, 0.46, 0.43):
                if not stations.footprint_clear(env.task.key, *xy, height):
                    continue
                for pitch in (0, 15, 25, 35, 40):
                    base = stations.base_matrix(*xy, yaw, height, math.radians(pitch))
                    for side in sides:
                        other = "right" if side == "left" else "left"
                        wanted = rotation(side, yaw) if callable(rotation) else rotation
                        if wanted is None:
                            wanted = stations.hand_rotation("top_down", yaw, side)
                        q, error, rot_error = stations.reach(target, base, side, wanted, q_init=q_init, iterations=150)
                        if (error < 0.008 and rot_error < stations.ROTATION_TOLERANCE_RAD
                                and stations.arm_clear(env.task.key, q, base, side)
                                and (other in getattr(env, "held", {}) or stations.penetration(
                                    env.task.key, g1.collision_points({**q, **skills.READY[other]}, base, (other,))[other],
                                    stations.ARM_MARGIN_M)[0] == 0.0)):
                            st = dict(x=float(xy[0]), y=float(xy[1]), yaw=yaw, pelvis_z=height,
                                      pitch=math.radians(pitch), side=side)
                            if accept is None or accept(st, q):
                                return st
    raise skills.SkillFailed("no clear floor approach reaches the requested pose")


def _shape_and_squat_floor_hover(env, station, speed):
    """Shape the held arm upright (well clear of hips/knees) before squatting to hover above the floor goal."""
    side = station["side"]
    obj = station["hover_object"]
    goal, cand_q = station["hover_goal_pose"]
    _, relative = env.held[side]
    hover_q = station["hover_q"]
    at_goal = skills._object_overlaps(env, obj, pose_matrix(goal, cand_q))
    q_start = skills._commanded(env)
    stand_m = motion.base_pose_matrix(env.base)
    active = list(g1.WAIST) + list(g1.ARM[side])
    model = g1.model()
    for s in np.linspace(0.0, 1.0, 12):
        qi = {**q_start, **{j: q_start.get(j, 0.0) + (hover_q[j] - q_start.get(j, 0.0)) * s for j in active}}
        if not stations.arm_clear(env.task.key, qi, stand_m, side):
            raise skills.SkillFailed(f"arm hit furniture shaping {obj} for floor hover")
        if skills._object_overlap(env, obj, model.fk(qi, g1.PALM[side], stand_m) @ relative,
                                  beyond=at_goal) > skills.PLACE_CLEARANCE_M:
            raise skills.SkillFailed(f"{obj} hit furniture shaping for floor hover")
    for s in np.linspace(0.0, 1.0, 12):
        bs = dict(x=station["x"], y=station["y"], yaw=station["yaw"],
                  pelvis_z=0.79 + (station["pelvis_z"] - 0.79) * s, pitch=station["pitch"] * s)
        bm = motion.base_pose_matrix(bs)
        qi = {**q_start, **motion.leg_targets(bs, g1.HOME), **{j: hover_q[j] for j in active}}
        if not stations.arm_clear(env.task.key, qi, bm, side):
            raise skills.SkillFailed(f"arm hit furniture crouching with {obj}")
        if skills._object_overlap(env, obj, model.fk(qi, g1.PALM[side], bm) @ relative,
                                  beyond=at_goal) > skills.PLACE_CLEARANCE_M:
            raise skills.SkillFailed(f"{obj} hit furniture crouching with {obj}")
    max_jump = max(abs(hover_q[j] - q_start.get(j, 0.0)) for j in active)
    steps = max(10, int(math.ceil(30 * max_jump / 1.0)))
    for k in range(1, steps + 1):
        s = motion.smoothstep(k / steps)
        skills._tick(env, {j: q_start.get(j, 0.0) + (hover_q[j] - q_start.get(j, 0.0)) * s for j in active})
    env.arm.q.update({j: hover_q[j] for j in active})
    env._seed_postures = [dict(hover_q), dict(station["goal_q"])]
    skills.move_base(env, station["x"], station["y"], station["yaw"],
                     station["pelvis_z"], station["pitch"], speed_mps=min(speed, 0.30))
    for _ in range(5):
        skills._tick(env, {})
    env.arm.q.update({j: hover_q[j] for j in active})


def _travel(env, station, speed):
    # Rise before translating. The front aisle and rack's outer side avoid both
    # the initial floor row and the objects already placed beside the mat.
    x, y = env.base["x"], env.base["y"]
    def move(x, y, yaw, pelvis_z=0.79, pitch=0.0):
        goal = dict(x=x, y=y, yaw=yaw, pelvis_z=pelvis_z, pitch=pitch)
        for hand, (name, _) in env.held.items():
            skills._clear_for_stance(env, hand, name, goal, speed, speed)
        skills.move_base(env, x, y, yaw, pelvis_z, pitch, speed_mps=speed)
    move(x, y, env.base["yaw"])
    boxes = _boxes(env)

    def clear_line(start, end):
        return all(_clear(start + f * (end - start), boxes)
                   and stations.footprint_clear(env.task.key, *(start + f * (end - start)))
                   for f in np.linspace(0, 1, max(2, int(np.linalg.norm(end - start) / 0.025))))

    points = []
    if x < -0.70 and y > -0.65:
        points.append((-1.65, y))
        x = -1.65
    points.append((x, -1.85))
    if station["x"] < -0.70 and station["y"] > -0.65:
        points.extend([(-1.65, -1.85), (-1.65, station["y"])])
    else:
        points.append((station["x"], -1.85))
    points.append((station["x"], station["y"]))
    start = np.array([env.base["x"], env.base["y"]])
    end = np.array([station["x"], station["y"]])
    if clear_line(start, end):
        points = [end]
    for point in points:
        end = np.asarray(point)
        if not clear_line(start, end):
            raise skills.SkillFailed("floor objects block the approach lane")
        if np.linalg.norm(end - start) > 0.01:
            move(*point, station["yaw"])
        start = end
    if "hover_q" in station:
        if abs((env.base["yaw"] - station["yaw"] + math.pi) % (2 * math.pi) - math.pi) > 1e-3:
            move(station["x"], station["y"], station["yaw"])
        _shape_and_squat_floor_hover(env, station, speed)
        return
    move(station["x"], station["y"], station["yaw"], station["pelvis_z"], station["pitch"])


def _widen_carry(env, side, object, speed_mps):
    """Hold picked objects slightly outboard of the midline so transit stays clear of the free arm."""
    _, relative = env.held[side]
    current = env.backend.object_matrix(object)
    level_q = motion.yaw_only(motion.matrix_pose(current)["orientation_wxyz"])
    heading = np.array([math.cos(env.base["yaw"]), math.sin(env.base["yaw"])])
    lateral = np.array([-heading[1], heading[0]]) * (1 if side == "left" else -1)
    base_m = motion.base_pose_matrix(env.base)
    for side_offset in (0.24, 0.21):
        xy = np.array([env.base["x"], env.base["y"]]) + 0.30 * heading + side_offset * lateral
        point = np.array([xy[0], xy[1], current[2, 3]])
        palm = pose_matrix(point, level_q) @ np.linalg.inv(relative)
        trial = motion.ArmTracker(env.arm.q)
        _, info = trial.solve(side, env.base, (palm @ np.append(g1.TCP_OFFSET[side], 1))[:3],
                              palm[:3, :3], 0.8, iterations=80,
                              waist=("right" if side == "left" else "left") not in env.held)
        if info["position_error_m"] < 0.01 and stations.arm_clear(env.task.key, trial.q, base_m, side):
            skills._carry(env, side, [current[:3, 3], point], speed_mps, lambda _: level_q, tolerance=0.02)
            return


def pick(env, object, speed_mps=0.30, side=None, fixed_base=False, **kwargs):
    if fixed_base:
        return skills.pick(env, object, speed_mps=speed_mps, side=side, fixed_base=True, **kwargs)
    pose = env.backend.object_matrix(object)
    cfg = env.task.config["objects"][object]
    center = pose @ np.append(cfg.get("grasp_center_local", [0, 0, 0]), 1)
    kind = kwargs.pop("grasp_kind", "palm_down")
    hover = skills.PALM_DOWN_HOVER_M if kind == "palm_down" else 0.03
    target = center[:3] if kind == "forward" else center[:3] + [0, 0, cfg["grasp_height_m"] / 2 + hover]
    heading = math.atan2(pose[1, 0], pose[0, 0]) + math.radians(cfg.get("grasp_yaw_local_deg", 0))
    def rotation(hand, yaw):
        return stations.hand_rotation(kind, heading if "grasp_yaw_local_deg" in cfg else yaw, hand)
    sides = (side,) if side else tuple(hand for hand in ("left", "right") if hand not in env.held)
    yaws = (heading + math.pi / 3, heading + math.pi / 2) if object == "mat" else (math.pi / 2,)
    folded = {**g1.HOME, **g1.FOLDS["left"][0], **g1.FOLDS["right"][0]} if object == "mat" else None
    grasp_q = {}
    station = _station(env, target, rotation, sides, yaws, q_init=folded,
                       accept=lambda st, q: grasp_q.update(q=dict(q)) or True)
    _travel(env, station, min(speed_mps, 0.45))
    if object != "mat" and getattr(env, "arm", None) is not None and "q" in grasp_q:
        # Seed fixed_grasp_station IK (ArmTracker(env.arm.q)) without changing backend joints;
        # skills.pick._hand -> env._apply() restores env.arm.q from backend.joint_positions() before moving.
        other = "right" if station["side"] == "left" else "left"
        warm = (list(g1.WAIST) if other not in env.held else []) + list(g1.ARM[station["side"]])
        env.arm.q.update({j: grasp_q["q"][j] for j in warm if j in grasp_q["q"]})
    kwargs.pop("place_hint", None)
    skills.pick(env, object, speed_mps=min(speed_mps, 0.25), side=station["side"],
                fixed_base=True, grasp_kind=kind, **kwargs)
    if object != "mat" and station["side"] in env.held:
        _widen_carry(env, station["side"], object, min(speed_mps, 0.25))


def place(env, object, position, orientation_wxyz=None, speed_mps=0.30, **kwargs):
    side = next((s for s, (name, _) in env.held.items() if name == object), None)
    if side is None:
        raise skills.SkillFailed(f"{object} is not held")
    current_q = motion.matrix_pose(env.backend.object_matrix(object))["orientation_wxyz"]
    base_q = orientation_wxyz or current_q
    relative = env.held[side][1]
    yaw_opts_in = kwargs.pop("yaw_options_deg", None) or (0,)
    yaw_fb_in = kwargs.pop("yaw_fallback_deg", None) or ()
    kwargs.pop("careful_folds", None)
    kwargs.pop("ik_seed", None)
    raw_opts = list(dict.fromkeys([*yaw_opts_in, *yaw_fb_in]))
    s = 1 if side == "left" else -1
    # Facing 60 deg carries the mat at its goal yaw so its far end never swings over the rack;
    # angled rack stances keep the unoccupied folded arm outside DumbbellRack/Top.
    yaws = ((math.pi / 3, math.pi / 2 - 0.3, math.pi / 2, 0.0) if object == "mat"
            else (math.pi / 2 + 0.35 * s, math.pi / 2 + 0.25 * s, math.pi / 2, 0.0, math.pi / 3, 2 * math.pi / 3) if position[2] > 0.2
            else (math.pi / 2, 0.0, math.pi / 3, 2 * math.pi / 3))
    goal = np.asarray(position, float) + [0, 0, skills.RELEASE_HEIGHT_M]
    open_floor = object != "mat" and position[2] <= 0.2
    station, goal_q = None, base_q
    for yaw_set in (yaws[:3] if object != "mat" else yaws, yaws):
        if station is not None:
            break
        for yaw in yaw_set:
            carried_yaw = skills._yaw(current_q) + (yaw - env.base["yaw"])
            turning = lambda d, cy=carried_yaw: abs((skills._yaw(skills._turn(base_q, d)) - cy + math.pi) % (2 * math.pi) - math.pi)
            for deg in sorted(raw_opts, key=turning):
                cand_q = skills._turn(base_q, deg)
                palm = pose_matrix(goal, cand_q) @ np.linalg.inv(relative)
                target = (palm @ np.append(g1.TCP_OFFSET[side], 1))[:3]
                accept = (lambda st, q, cq=cand_q: _vet_floor_hover(
                    env, st, q, side, object, goal, cq, relative)) if open_floor else None
                try:
                    station = _station(env, target, palm[:3, :3], (side,), (yaw,), accept=accept)
                    goal_q = cand_q
                    break
                except skills.SkillFailed:
                    continue
            if station is not None:
                break
    if station is None:
        raise skills.SkillFailed("no clear floor approach reaches the requested pose")
    _travel(env, station, min(speed_mps, 0.45))
    if object == "mat":
        _place_mat(env, side, object, position, goal_q, min(speed_mps, 0.10),
                   approach=kwargs.get("approach") or "from_above", via=kwargs.get("via"),
                   near_target=kwargs.get("near_target"))
        return
    place_fixed_base(env, object, position, orientation_wxyz=goal_q,
                     speed_mps=min(speed_mps, 0.15 if open_floor else 0.25),
                     yaw_options_deg=(0,), yaw_fallback_deg=(), **kwargs)


def _place_mat(env, side, object, position, goal_q, speed_mps, approach="from_above", via=None, near_target=None):
    goal = np.asarray(position, float) + [0, 0, skills.RELEASE_HEIGHT_M]
    current = env.backend.object_matrix(object)
    current_q = motion.matrix_pose(current)["orientation_wxyz"]
    carry_q = motion.yaw_only(current_q)
    planned = skills._plan_placing(env, side, object, current[:3, 3], goal, carry_q, goal_q,
                                   approach, via, speed_mps, near_target, fallback=False)
    if planned is None:
        raise skills.SkillFailed(f"no collision-free placing path for {object} from the current base")
    points, turn, inward, speeds, orientation, joints = planned
    if joints:
        skills._follow_joints(env, joints)
    skills._carry(env, side, points, speeds, orientation,
                  tolerance=skills.PLACE_TOLERANCE_M, home_in_m=None, steady=True, max_step_rad=0.015)
    for _ in range(6):
        skills._tick(env, {})
    env.detach(side)
    skills._release(env, side, obj=object)
    tcp = np.asarray(env.tcp_pose(side)["position"])
    palm_rot = env.backend.link_pose(g1.PALM[side])[:3, :3]
    skills._move_tcp(env, side, [tcp, tcp + [0, 0, 0.10]], speed_mps,
                     rotation=palm_rot, settle=False, commanded_seed=True)
    skills.ready(env, side)


def expert_plan(persona):
    from persona_robot_bench.task_api import load_task
    task = load_task("workout_setup")
    goal = task.reference_state(persona)
    actions = []
    # Clear the dumbbells before approaching the mat's long front edge. The bottle goes first
    # only when it starts beside the mat's placing stance (A); otherwise the mat is laid first
    # so the long carried mat never sweeps past a placed bottle (B).
    late = "bottle" if goal["mat"]["position"][0] > 0 else "mat"
    for name in ("dumbbell_b", "dumbbell_a", *(n for n in ("mat", "bottle") if n != late), late):
        target = goal[name]
        actions.append(dict(skill="pick", object=name, speed_mps=0.45))
        actions.append(dict(skill="place", object=name, position=target["position"],
                            orientation_wxyz=target["orientation_wxyz"], speed_mps=0.45,
                            yaw_options_deg=task.yaw_options(persona, name)))
    return actions
