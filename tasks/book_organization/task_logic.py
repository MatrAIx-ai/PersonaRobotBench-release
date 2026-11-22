"""Task definitions and geometry-only or measured-runtime scoring."""
import math
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
import numpy as np
from scripts.setup_task_logic import SetupTaskLogic, plan as _plan
_logic = SetupTaskLogic(Path(__file__).resolve().parent)
ROOT, CONFIG, PERSONAS, CRITERIA = _logic.root, _logic.config, _logic.personas, _logic.criteria
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation
def plan(persona):
    return _plan(_logic, persona)


SHELF_SAG_MARGIN_M = 0.005
LOW_CROUCH_DURATION_S = 2.1


def _pick(env, **kwargs):
    from persona_robot_bench.control import skills
    kwargs["speed_mps"] = min(kwargs.get("speed_mps", skills.DEFAULT_SPEED_MPS), 0.22)
    # Lift clear of neighboring upright books on SortingTable while keeping default lift on shelf re-picks.
    obj = env.task.config["objects"][kwargs["object"]]
    pose = env.backend.object_matrix(kwargs["object"])
    half_height = sum(abs(pose[2, i]) * obj["size"][i] / 2 for i in range(3))
    table = next(f for f in env.task.config["furniture"] if f["name"] == "SortingTable")
    tx, ty = table["position"][0], table["position"][1]
    on_table_xy = (abs(pose[0, 3] - tx) <= table["width"] / 2 + 0.05
                   and abs(pose[1, 3] - ty) <= table["depth"] / 2 + 0.05)
    if on_table_xy and abs(pose[2, 3] - half_height - table["surface"]) < 0.02:
        kwargs["lift_m"] = max(kwargs.get("lift_m") or 0.0, 0.28)
    return skills.pick(env, **kwargs)


def _stage_low_shelf_stance(env, side, name, pos, goal_q_world, speed_mps):
    """Walk upright to the low-shelf x/y/yaw, then crouch while streaming arm IK to keep the
    book level as it descends in front of the low bay. Walking directly into a pitched crouch
    with fixed arm joints tilts the book forward by 25 deg, causing both a single-step wrist
    snap when `_carry(..., keep_level=True)` starts and an RRT fallback around `eyeShelf`."""
    from persona_robot_bench.control import g1, motion, skills
    from persona_robot_bench.kinematics import pose_matrix

    eye = next(f for f in env.task.config["furniture"] if f["name"] == "eyeShelf")
    if pos[2] >= eye["position"][2]:
        return
    goal = np.asarray(pos, float) + [0.0, 0.0, skills.RELEASE_HEIGHT_M]
    _, relative = env.held[side]
    inverse = np.linalg.inv(relative)
    tcp_local = np.append(g1.TCP_OFFSET[side], 1.0)
    palm_goal = pose_matrix(goal, goal_q_world) @ inverse
    tcp_goal = (palm_goal @ tcp_local)[:3]
    near_target = {"radius_m": 0.12, "max_speed_mps": 0.10}

    def accept_low(st):
        pre = np.array([goal[0], st["y"] + 0.30, goal[2] + 0.04])
        return skills._plan_placing(
            env, side, name, pre, goal, goal_q_world, goal_q_world,
            "from_robot", None, speed_mps, near_target, base=st, probe=True,
        ) is not None

    station = skills._station(env, tcp_goal, sides=(side,), rotation=palm_goal[:3, :3], accept=accept_low)
    walk_speed = min(skills.WALK_SPEED_MPS * 1.5, max(0.12, speed_mps))
    upright = {**station, "pelvis_z": g1.STANDING_PELVIS_Z, "pitch": 0.0}
    if (any(abs(upright[k] - env.base[k]) > 0.02 for k in ("x", "y", "pelvis_z"))
            or abs(upright["yaw"] - env.base["yaw"]) > 0.05):
        skills._clear_for_stance(env, side, name, upright, speed_mps, walk_speed)
        skills.move_base(
            env, upright["x"], upright["y"], upright["yaw"],
            upright["pelvis_z"], 0.0, speed_mps=walk_speed,
        )

    cur = skills._held_pose(env, side, name, commanded=True)
    start_pos = cur[:3, 3].copy()
    start_q = motion.matrix_pose(cur)["orientation_wxyz"]
    end_pos = np.array([goal[0], station["y"] + 0.30, goal[2] + 0.04])
    z0, p0 = env.base["pelvis_z"], env.base.get("pitch", 0.0)
    steps = max(30, int(round(LOW_CROUCH_DURATION_S * 30)))
    arm_joints = {}
    for k in range(1, steps + 1):
        s = motion.smoothstep(k / steps)
        b_pose = {
            "x": station["x"],
            "y": station["y"],
            "yaw": station["yaw"],
            "pelvis_z": z0 + (station["pelvis_z"] - z0) * s,
            "pitch": p0 + (station["pitch"] - p0) * s,
        }
        b_joints = env.set_base(b_pose)
        p_book = start_pos + (end_pos - start_pos) * s
        q_book = motion.slerp(start_q, goal_q_world, s)
        palm = pose_matrix(p_book, q_book) @ inverse
        arm_joints, _ = skills._solve(
            env, side, (palm @ tcp_local)[:3], palm[:3, :3],
            rotation_weight=0.8, commanded_seed=True,
        )
        skills._tick(env, {**b_joints, **arm_joints})
    other = "right" if side == "left" else "left"
    skills.ready(env, other)
    for _ in range(4):
        skills._tick(env, arm_joints)


def _place(env, **kwargs):
    from persona_robot_bench.control import skills, stations
    pos = kwargs.get("position")
    in_bookcase = pos is not None and pos[0] > -0.80 and pos[1] > 0.25
    eye = next(f for f in env.task.config["furniture"] if f["name"] == "eyeShelf")
    is_low_shelf = in_bookcase and pos[2] < eye["position"][2]
    speed_cap = 0.20 if is_low_shelf else 0.22
    kwargs.update(
        speed_mps=min(kwargs.get("speed_mps", skills.DEFAULT_SPEED_MPS), speed_cap),
        ik_seed="commanded",
        careful_folds=True,
        near_target=kwargs.get("near_target") or {"radius_m": 0.12, "max_speed_mps": 0.10},
    )
    if in_bookcase:
        pos = [float(pos[0]), float(pos[1]), float(pos[2]) + SHELF_SAG_MARGIN_M]
        kwargs["position"] = pos
        kwargs["approach"] = "from_robot"
        # Order allowed goal yaws relative to the shelf-facing (+Y) palm orientation rather than
        # the pre-walk table stance yaw, avoiding unnecessary torso/wrist twist at the bookcase.
        yaws = list(kwargs.get("yaw_options_deg") or (0,))
        side = next((s for s, (n, _) in env.held.items() if n == kwargs.get("object")), None)
        if side is not None and kwargs.get("orientation_wxyz") is not None:
            if len(yaws) > 1:
                _, relative = env.held[side]
                r_book = stations.hand_rotation("palm_down", math.pi / 2, side) @ relative[:3, :3]
                natural_yaw = math.atan2(r_book[1, 0], r_book[0, 0])
                base_yaw = skills._yaw(kwargs["orientation_wxyz"])
                dist = lambda d: abs((base_yaw + math.radians(d) - natural_yaw + math.pi) % (2 * math.pi) - math.pi)
                ordered = sorted(yaws, key=dist)
                kwargs["yaw_options_deg"] = ordered[:1]
                kwargs["yaw_fallback_deg"] = ordered[1:] + list(kwargs.get("yaw_fallback_deg") or ())
                goal_q_world = skills._turn(kwargs["orientation_wxyz"], ordered[0])
            else:
                goal_q_world = skills._turn(kwargs["orientation_wxyz"], yaws[0])
            _stage_low_shelf_stance(env, side, kwargs["object"], pos, goal_q_world, kwargs["speed_mps"])
    return skills.place(env, **kwargs)


skill_handlers = {"pick": _pick, "place": _place}
