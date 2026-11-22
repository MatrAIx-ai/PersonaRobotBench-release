"""Task definitions and geometry-only or measured-runtime scoring."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.setup_task_logic import plan as _plan
from scripts.expansion_task_logic import ExpansionTaskLogic
import math
import numpy as np
_logic = ExpansionTaskLogic(Path(__file__).resolve().parent)
ROOT, CONFIG, PERSONAS, CRITERIA = _logic.root, _logic.config, _logic.personas, _logic.criteria
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation
# The bowls stand on the floor, below every stance the pick skill searches (pelvis 0.58 m and up).
# From the lowest assisted crouch (pelvis 0.50 m, 25 deg lean) a top-down grasp reaches a point that
# sits AHEAD_M in front of one shoulder; the same stance geometry sets a bowl down on the mat.
CROUCH = {"pelvis_z": 0.50, "pitch": math.radians(25)}
AHEAD_M, ASIDE_M = 0.21, 0.17
MAT_STANCE_Y = -0.49  # nearest the body footprint clears the mat's front edge (y -0.30)
MAT_PLACE_Y = -0.125  # nearest row of the mat region (y -0.27..0.07) that holds a bowl at any heading
MAT_ASIDE_M = 0.17  # keep the descending bowl outside the knee
HANDS = {"food": "left", "water": "right"}  # each bowl by the hand on its outer side
BACK_Y, AROUND_X = -1.15, 1.0  # walking lane behind the bowls, and beside the mat and the feeder


def _walk(x, y):
    return {"skill": "move_base", "x": x, "y": y, "yaw": math.pi / 2}


def _beside(name, x, y, aside_m=ASIDE_M):
    """Crouched stance facing the feeder (+Y) with (x, y) ahead of the hand that takes `name`."""
    aside = aside_m if HANDS[name] == "left" else -aside_m
    return {**_walk(x + aside, y), **CROUCH}


def crouch_beside(env, object):
    """Crouch where the bowl's grasp point, as measured now, is in reach of the hand that takes it
    (the reach leaves about 2 cm around that stance; the layout moves a bowl by up to 3 cm)."""
    from persona_robot_bench.control import skills
    point = env.backend.object_matrix(object) @ [*CONFIG["objects"][object]["grasp_tcp_target_local"], 1.0]
    stance = _beside(object, float(point[0]), float(point[1]) - AHEAD_M)
    skills.move_base(env, **{k: v for k, v in stance.items() if k != "skill"})


def floor_pick(env, object, **kwargs):
    """Curl the fingers before a floor approach, then lift outside the shin.

    Other pick modes retain the shared controller. The floor recipe uses its
    ordinary IK, grasp assist, hand drives and recorded physical object motion.
    """
    from persona_robot_bench.control import skills, motion
    from persona_robot_bench.control.process_skills import fixed_grasp_station
    cfg = CONFIG["objects"][object]
    supported = {"fixed_base", "side", "grasp_kind", "speed_mps"}
    if (not kwargs.get("fixed_base") or kwargs.get("grasp_kind") != "top_down"
            or set(kwargs) - supported or env.backend.object_matrix(object)[2, 3] >= 0.2):
        return skills.pick(env, object, **kwargs)
    if object in (name for name, _ in env.held.values()):
        raise skills.SkillFailed(f"{object} is already held")
    side = kwargs.get("side", HANDS[object])
    if side not in ("left", "right") or side in env.held:
        raise skills.SkillFailed("the requested hand must be free")
    speed = kwargs.get("speed_mps", skills.DEFAULT_SPEED_MPS)
    pose = env.backend.object_matrix(object)
    target = (pose @ [*cfg["grasp_tcp_target_local"], 1.0])[:3]
    station = fixed_grasp_station(env, target, (side,), "top_down")
    rotation = skills.stations.hand_rotation("top_down", station["hand_yaw"], side)
    # Open fingers extend into the solid bowl floor when the stretched arm sags.
    # Curl in free space first; the fingers then fit inside the hollow rim.
    skills._hand(env, side, cfg["floor_grasp_closure"])
    start = np.asarray(env.tcp_pose(side)["position"])
    pre = target + [0, 0, 0.10]
    cruise = max(start[2], pre[2]) + 0.03
    skills._move_tcp(env, side, [start, [start[0], start[1], cruise],
                               [pre[0], pre[1], cruise], pre], speed, rotation, settle=False)
    skills._approach(env, side, object, pre, target, min(speed, skills.APPROACH_SPEED_MPS), rotation)
    if env.attach(side) != object:
        if side in env.held:
            env.detach(side)
        skills._release(env, side)
        raise skills.SkillFailed(f"{object} not within grasp distance")
    pose = env.backend.object_matrix(object)
    level = motion.yaw_only(motion.matrix_pose(pose)["orientation_wxyz"])
    lateral = np.array([-math.sin(env.base["yaw"]), math.cos(env.base["yaw"]), 0.0])
    lateral *= 1 if side == "left" else -1
    start = pose[:3, 3].copy()
    lifted = start + [0, 0, 0.005]
    outside = lifted + 0.12 * lateral + [0, 0, 0.025]
    raised = outside + [0, 0, 0.30]
    points = [start, lifted, outside, raised]
    points += skills._carry_pose(env, side, level, raised)
    skills._carry(env, side, points, min(speed, 0.20), lambda _: level, tolerance=0.04)


def place_on_mat(env, object, position):
    """Lower outside the shin, then slide the level bowl onto the mat."""
    from persona_robot_bench.control import skills, motion
    side = next((s for s, (name, _) in env.held.items() if name == object), None)
    if side is None:
        raise skills.SkillFailed(f"{object} is not held")
    current = env.backend.object_matrix(object)
    level = motion.yaw_only(motion.matrix_pose(current)["orientation_wxyz"])
    goal = np.asarray(position, float) + [0, 0, skills.RELEASE_HEIGHT_M]
    outward = np.array([-0.13 if side == "left" else 0.13, -0.10, 0.015])
    pre = goal + outward
    points = [current[:3, 3], pre + [0, 0, 0.30], pre, goal]
    poses = skills._sample_poses(points, [0.15] * 3, lambda _: level)
    at_goal = skills._object_overlaps(env, object, skills.pose_matrix(goal, level))
    blocked = skills._follow_check(env, side, object, env.held[side][1], poses,
                                   skills.PLACE_CLEARANCE_M, env.base, beyond=at_goal)
    if blocked:
        raise skills.SkillFailed(f"no clear mat placing path for {object}: {blocked}")
    skills._carry(env, side, points, 0.15, lambda _: level,
                  tolerance=skills.PLACE_TOLERANCE_M, home_in_m=skills.HOME_IN_M, steady=True)
    skills._let_go(env, side, object, points, len(points) - 2, None, 0.15)


skill_handlers = {"crouch_beside": crouch_beside, "pick": floor_pick,
                  "place_on_mat": place_on_mat}

def expert_plan(persona):
    """Per bowl: crouch beside it, top-down pick without leaving the stance, then set it down
    (on the mat from a crouch at its front edge; on the raised feeder with the ordinary place).
    The base is walked up to a bowl from behind and round the other bowl, never past it: the base
    path keeps clear of furniture only, and a bowl on the floor would be kicked away."""
    goals = read_config("reference_goals.json")[persona]
    actions = []
    for name in ("food", "water"):
        cfg, goal = CONFIG["objects"][name], goals[name]
        behind = _walk(cfg["initial_position"][0] + (ASIDE_M if HANDS[name] == "left" else -ASIDE_M), BACK_Y)
        actions += [behind, {"skill": "crouch_beside", "object": name},
                    {"skill": "pick", "object": name, "side": HANDS[name], "grasp_kind": "top_down",
                     "fixed_base": True}]
        place = {"object": name, "position": goal["position"], "orientation_wxyz": goal["orientation_wxyz"],
                 "approach": "from_above", "keep_level": True, "yaw_options_deg": list(range(-180, 180, 15))}
        if goal["position"][2] < 0.2:  # the floor mat: as low as the bowls started
            place["position"] = [goal["position"][0], MAT_PLACE_Y, goal["position"][2]]
            actions += [_beside(name, goal["position"][0] + cfg["grasp_tcp_target_local"][0], MAT_STANCE_Y, MAT_ASIDE_M),
                        {"skill": "place_on_mat", "object": name, "position": place["position"]}]
        else:  # the feeder is reached from the side of its goal, walking behind the bowl still on the floor
            around = _walk(math.copysign(AROUND_X, goal["position"][0]), BACK_Y)
            actions += [behind, around, {"skill": "place", **place}, around]
    return actions


def plan(persona):
    return _plan(_logic, persona)
