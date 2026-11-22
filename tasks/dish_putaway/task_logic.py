"""Persona task definitions and geometric evaluation; no simulator imports."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit import TaskLogic, plan as _plan
_logic = TaskLogic(Path(__file__).resolve().parent)
ROOT = _logic.root
CONFIG = _logic.config
PERSONAS = _logic.personas
CRITERIA = _logic.criteria
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation

def plan(persona):
    return _plan(_logic, persona)


def expert_plan(persona):
    """Clear the loose cup, then stow the plate before the bowl above it."""
    from persona_robot_bench.task_api import load_task

    task = load_task("dishes")
    goal = task.reference_state(persona)
    fixtures = {name: value["joint_position"] for name, value in task.initial_state().items()
                if name in task.fixture_names}
    actions = []
    for name in (("cup", "plate", "bowl") if persona == "A" else ("bowl", "cup", "plate")):
        target = task.placement_target(goal, name, fixtures)
        actions.extend([
            {"skill": "pick", "object": name, "speed_mps": 0.16,
             "lift_speed_mps": 0.07, **({"lift_m": 0.12} if name in ("plate", "bowl") else {}),
             **({"lift_only": True} if name == "bowl" else {}), "place_hint": {**target, "yaw_free": True},
             "side": "right" if name == "cup" else "left",
             **({"grasp_kind": "palm_down"} if name in ("bowl", "cup") else {})},
            {"skill": "stow_dish" if persona == "A" or name == "bowl" else "place", "object": name, "position": target["position"],
             **({"keep_level": True, "yaw_options_deg": list(range(-180, 180, 15)),
                 "ik_seed": "commanded"} if persona == "B" and name != "bowl" else {})},
        ])
        if persona == "B" and name == "plate":
            actions.append({"skill": "operate", "fixture": "drawer", "value": 0.0})
    actions.append({"skill": "operate", "fixture": "cabinet_door", "value": 0.0})
    return actions


def _raised_insertion(env, side, name, target, extra):
    """Check a front-of-counter raise and horizontal insertion in joint space."""
    import numpy as np
    from persona_robot_bench.control import g1, motion, planner, skills, stations
    from persona_robot_bench.kinematics import pose_matrix, solve_ik

    q = skills._commanded(env)
    relative = env.held[side][1]
    inverse = np.linalg.inv(relative)
    base = motion.base_pose_matrix(env.base)
    current = g1.model().fk(q, g1.PALM[side], base) @ relative
    other = "right" if side == "left" else "left"
    free = g1.collision_points(q, base, (other,))[other]
    space = planner.Space(env.task.key, side, env.base, q, relative,
                          env.task.config["objects"][name]["size"],
                          env.task.config["objects"][name].get("bounds_offset", [0, 0, 0]),
                          motion.matrix_pose(current)["orientation_wxyz"],
                          motion.matrix_pose(target)["orientation_wxyz"], skills.PLACE_CLEARANCE_M,
                          other_limit=max(skills.FREE_ARM_CONTACT_M,
                                          stations.penetration(env.task.key, free, extra=extra)[0]),
                          extra=extra)
    previous = space.vector(q)
    if not space.valid(previous):
        return None
    points = [current[:3, 3].copy()]
    # Raise in the open aisle before crossing the countertop or a cabinet shelf.
    if points[0][2] < target[2, 3] - 0.02:
        points.extend([[points[0][0], min(points[0][1], -0.44), points[0][2]],
                       [points[0][0], min(points[0][1], -0.44), target[2, 3]]])
    points.append(target[:3, 3])
    orientation = motion.matrix_pose(target)["orientation_wxyz"]
    path = []
    for start, end in zip(points, points[1:]):
        start, end = np.asarray(start), np.asarray(end)
        for f in np.linspace(0, 1, max(2, int(np.linalg.norm(end - start) / 0.008) + 1))[1:]:
            palm = pose_matrix(start + (end - start) * f, orientation) @ inverse
            tcp = (palm @ np.append(g1.TCP_OFFSET[side], 1.0))[:3]
            q, info = solve_ik(g1.model(), {g1.PALM[side]: {
                "position": tcp, "offset": g1.TCP_OFFSET[side], "rotation": palm[:3, :3],
                "rotation_weight": 0.8}}, q, space.names, base=base,
                posture_weight=0.0, iterations=120, tolerance=(0.0005, 0.01))
            vector = space.vector(q)
            if info[g1.PALM[side]]["position_error_m"] > 0.003 or not space.edge(previous, vector):
                return None
            path.append({j: float(q[j]) for j in space.names})
            previous = vector
    return path


def _clear_for_stance(env, side, name, station, placed, extra):
    """Reconfigure without switching IK branches under physical tracking lag."""
    import numpy as np
    from persona_robot_bench.control import motion, skills
    from persona_robot_bench.kinematics import pose_matrix

    obj = env.backend.object_matrix(name)
    along = skills._walk_poses(env, station, 0.15)
    target = motion.base_pose_matrix(env.base) @ skills._stance_carry(
        env, side, name, station, along, placed)
    body = np.linalg.inv(motion.base_pose_matrix(env.base)) @ target
    if any(skills._object_overlap(env, name, motion.base_pose_matrix(p) @ body) > 0.004
           or skills._meets_boxes(env, name, motion.base_pose_matrix(p) @ body, placed)
           for p in along + [station]):
        raise skills.SkillFailed(f"no clear transport posture for {name}")
    if np.linalg.norm(target[:3, 3] - obj[:3, 3]) < 0.001:
        return
    q0 = motion.matrix_pose(obj)["orientation_wxyz"]
    q1 = motion.matrix_pose(target)["orientation_wxyz"]
    if all(skills._object_overlap(env, name, pose_matrix(
            obj[:3, 3] + (target[:3, 3] - obj[:3, 3]) * f,
            motion.slerp(q0, q1, f)), extra=extra) <= 0.004
           for f in np.linspace(0, 1, 31)):
        skills._carry(env, side, [obj[:3, 3], target[:3, 3]], 0.07,
                      lambda f: motion.slerp(q0, q1, f), tolerance=0.04,
                      commanded_seed=True, max_step_rad=0.025, steady=True)
    else:
        path = skills._planned_move(env, side, name, target, extra=extra)
        if path is None:
            raise skills.SkillFailed(f"no clear transport reconfiguration for {name}")
        skills._follow_joints(env, path, joint_speed=0.25)


def _descent_points(start, goal):
    """Advance the command reference independently of physical tracking lag."""
    import numpy as np

    start, goal = np.asarray(start, float), np.asarray(goal, float)
    steps = max(1, int(np.ceil(np.linalg.norm(goal - start) / 0.0015)))
    for fraction in np.linspace(0, 1, steps + 1)[1:]:
        yield start + fraction * (goal - start)


def _descent_correction(reference, goal, error):
    """Compensate small tracking bias without pressing down through a support."""
    import numpy as np

    offset = reference + error * min(0.3, 0.0015 / max(np.linalg.norm(error), 1e-9)) - goal
    offset[2] = max(0.0, offset[2])
    offset *= min(1.0, 0.01 / max(np.linalg.norm(offset), 1e-9))
    return goal + offset


def stow_dish(env, object=None, position=None, **unexpected):
    """Insert above the support, then lower using measured dish-position feedback."""
    import numpy as np
    from persona_robot_bench.control import g1, motion, skills
    from persona_robot_bench.kinematics import pose_matrix, solve_ik

    if unexpected or not isinstance(object, str) or object not in ("plate", "bowl", "cup"):
        raise skills.SkillFailed("stow_dish requires one named dish and three finite coordinates")
    try:
        coordinates = np.asarray(position)
        valid = (coordinates.shape == (3,) and coordinates.dtype.kind in "iuf"
                 and all(not isinstance(value, (bool, np.bool_)) for value in position)
                 and np.isfinite(coordinates).all())
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise skills.SkillFailed("stow_dish position must contain three finite numeric coordinates")
    goal = coordinates.astype(float) + [0, 0, 0.008]
    high = goal + [0, 0, 0.06]
    side = next((side for side, (name, _) in env.held.items() if name == object), None)
    if side is None:
        raise skills.SkillFailed(f"{object} is not held")
    _, relative = env.held[side]
    inverse = np.linalg.inv(relative)
    orientation = motion.yaw_only(motion.matrix_pose(env.backend.object_matrix(object))["orientation_wxyz"])

    if object in ("plate", "bowl"):
        current = env.backend.object_matrix(object)[:3, 3].copy()
        raised = current.copy()
        raised[2] = max(current[2], high[2] + 0.03)
        front = raised.copy()
        front[1] = -0.22
        skills._carry(env, side, [current, raised, front], 0.07,
                      lambda _: orientation, tolerance=0.04, commanded_seed=True,
                      max_step_rad=0.025, steady=True)

    def accept(station):
        start = motion.base_pose_matrix(station) @ skills._stance_carry(env, side, object, station)
        carry_q = motion.yaw_only(motion.matrix_pose(start)["orientation_wxyz"])
        return skills._plan_placing(env, side, object, start[:3, 3], high, carry_q, orientation,
                                   "from_robot", None, 0.10, None, base=station, probe=True) is not None

    palm = pose_matrix(high, orientation) @ inverse
    tcp = (palm @ np.append(g1.TCP_OFFSET[side], 1.0))[:3]
    station = skills.stations.plan_station(env.task.key, tcp, sides=(side,), rotation=palm[:3, :3],
                                           radii=np.arange(0.25, 0.85, 0.01),
                                           prefer_xy=(env.base["x"], env.base["y"]), accept=accept, accept_limit=12)
    if station is None:
        raise skills.SkillFailed(f"no reachable high insertion stance for {object}")
    env.__dict__.setdefault("_seed_postures", []).insert(0, station["q"])
    extra = skills._placed_boxes(env, object)
    columns = skills._walk_placed_columns(env, object)
    _clear_for_stance(env, side, object, station, columns, extra)
    skills.move_base(env, station["x"], station["y"], station["yaw"], station["pelvis_z"],
                     station["pitch"], speed_mps=0.15)
    extra = skills._placed_boxes(env, object)
    path = _raised_insertion(env, side, object, pose_matrix(high, orientation), extra)
    if path is None:
        path = skills._planned_move(env, side, object, pose_matrix(high, orientation), extra=extra)
    if path is None:
        raise skills.SkillFailed(f"no collision-free joint insertion for {object}")
    skills._follow_joints(env, path, joint_speed=0.25)
    for _ in range(30):
        skills._tick(env)
    if np.linalg.norm(env.backend.object_matrix(object)[:3, 3] - high) > 0.01:
        raise skills.SkillFailed(f"{object} did not reach its high insertion pose")
    start = env.backend.object_matrix(object)[:3, 3].copy()
    # Keep the heading selected by the collision-checked insertion, rather than spinning above a stack.
    orientation = motion.matrix_pose(env.backend.object_matrix(object))["orientation_wxyz"]
    env.recorder.event(env.elapsed, "dish_descent", object=object, start=start.tolist(), goal=goal.tolist())
    # The plate rim bounds enclose empty space above its centre, where the bowl nests.
    # Keep it as a transfer obstacle; permit contact only during the aligned descent.
    if object == "bowl" and np.linalg.norm(env.backend.object_matrix("plate")[:2, 3] - goal[:2]) < 0.03:
        extra = [box for box in extra if box["path"] != env.task.config["objects"]["plate"]["prim_path"]]
    reference = start.copy()
    descent = iter(_descent_points(start, goal))
    for _ in range(180):
        current = env.backend.object_matrix(object)[:3, 3]
        next_reference = next(descent, None)
        if next_reference is None:
            error = goal - current
            if np.linalg.norm(error) < 0.003:
                break
            # Integrate residual servo error after completing the command trajectory.
            reference = _descent_correction(reference, goal, error)
        else:
            reference = next_reference
        wanted = pose_matrix(reference, orientation)
        if skills._object_overlap(env, object, wanted) > 0.004:
            raise skills.SkillFailed(f"{object} descent is obstructed above its support")
        palm = wanted @ inverse
        tcp = (palm @ np.append(g1.TCP_OFFSET[side], 1.0))[:3]
        active = g1.WAIST + g1.ARM[side]
        q, result = solve_ik(g1.model(), {g1.PALM[side]: {
            "position": tcp, "offset": g1.TCP_OFFSET[side], "rotation": palm[:3, :3],
            "rotation_weight": 0.8}}, skills._commanded(env), active,
            base=motion.base_pose_matrix(env.base), posture_weight=0.0,
            iterations=100, tolerance=(0.0005, 0.01))
        joints, info = {j: q[j] for j in active}, result[g1.PALM[side]]
        actual = g1.model().fk(q, g1.PALM[side], motion.base_pose_matrix(env.base)) @ relative
        if (info["position_error_m"] > 0.004 or actual[2, 2] < 0.97
                or skills._object_overlap(env, object, actual, extra=extra) > 0.004
                or not skills.stations.arm_clear(env.task.key, q, motion.base_pose_matrix(env.base), side)):
            raise skills.SkillFailed(f"{object} has no clear upright descent step: "
                                     f"error={info['position_error_m']:.4f}, up={actual[2,2]:.4f}, "
                                     f"depth={skills._object_overlap(env, object, actual, extra=extra):.4f}")
        skills._spread(env, joints, 0.025)
        skills._tick(env, joints)
    else:
        raise skills.SkillFailed(f"{object} did not track descent: {current.round(4).tolist()} to {goal.round(4).tolist()}")
    if env.backend.object_matrix(object)[2, 2] < 0.97:
        raise skills.SkillFailed(f"{object} is not upright at release")
    # Stop before opening; gravity seats the remaining few millimetres.
    for _ in range(12):
        skills._tick(env)
    skills._let_go(env, side, object, [start, goal], 0, None, 0.10, careful_folds=True)


def pick_dish(env, object, **options):
    """Withdraw a dish below the cabinet before completing an explicit high lift."""
    from persona_robot_bench.control import motion, skills

    lift = options.get("lift_m")
    if object not in ("plate", "bowl") or lift is None or float(lift) <= 0.04:
        return skills.pick(env, object, **options)
    origin = env.backend.object_matrix(object)[:3, 3].copy()
    # The bowl rim has less overhead clearance than the flat plate.
    skills.pick(env, object, **{**options, "lift_m": 0.008 if object == "bowl" else 0.035,
                               "lift_only": True})
    side = next(side for side, (name, _) in env.held.items() if name == object)
    pose = env.backend.object_matrix(object)
    orientation = motion.matrix_pose(pose)["orientation_wxyz"]
    out = pose[:3, 3].copy()
    out[1] = min(out[1], -0.34)
    up = out.copy()
    up[2] = origin[2] + float(lift)
    skills._carry(env, side, [pose[:3, 3], out, up], 0.07, lambda _: orientation,
                  tolerance=0.04, commanded_seed=True, max_step_rad=0.025, steady=True)


skill_handlers = {"stow_dish": stow_dish, "pick": pick_dish}


from persona_robot_bench.native_action_schema import action_schema, choice

external_action_schemas = [action_schema("stow_dish", {
    "object": choice("plate", "bowl", "cup"),
    "position": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
})]

external_action_schemas[0]["description"] = "Carry a held dish level above the chosen position, then lower vertically and release, preserving its yaw."
