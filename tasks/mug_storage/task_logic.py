"""Persona task definitions and evaluation; no simulator imports.

Final-state task: upright in height order with handles right (A) or rim down (B).
"""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit import TaskLogic
from scripts.task_kit import plan as _plan


class Logic(TaskLogic):
    def progress(self, state, bb):
        """Fraction of the mugs resting on the shelf, either way up."""
        mugs = ("tall_mug", "medium_mug", "short_mug")
        return sum(bool(self.predicate({"check": "on_region", "object": name, "region": "shelf_top", "tolerance": 0.012},
                                       state, bb)) for name in mugs)/len(mugs)


_logic = Logic(Path(__file__).resolve().parent)
ROOT, CONFIG, PERSONAS, CRITERIA = _logic.root, _logic.config, _logic.personas, _logic.criteria
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation


def plan(persona):
    return _plan(_logic, persona)


def expert_plan(persona):
    """Store upright mugs right-to-left through the shelf front; invert others via handover."""
    goals = _logic.read_config("reference_goals.json")[persona]
    expert = _logic.read_config("benchmark.json").get("expert", {})
    pick_sides = expert.get("pick_side", {}).get(persona, {})
    place_seeds = expert.get("place_ik_seed", {}).get(persona, {})
    handovers = expert.get("handover", {}).get(persona, {})
    yaws = [0] if persona == "A" else list(range(-180, 180, 15))
    ordered = list(goals.items())
    if persona == "A":
        # Fill the front row from right to left so carries from the left counter do not cross placed mugs.
        ordered.reverse()
    actions = []
    for name, goal in ordered:
        hint = {**goal, "yaw_free": persona == "B", "yaw_options_deg": yaws}
        pick_action = {
            "skill": "pick",
            "object": name,
            "place_hint": hint,
            "grasp_kind": "palm_down",
        }
        if name in pick_sides:
            pick_action["side"] = pick_sides[name]
        actions.append(pick_action)
        place_action = {
            "skill": "place",
            "object": name,
            **goal,
            "yaw_options_deg": yaws,
            "ik_seed": place_seeds.get(name, "commanded"),
            "careful_folds": True,
        }
        if persona == "A":
            place_action["near_target"] = {"radius_m": 0.12, "max_speed_mps": 0.06}
            place_action["approach"] = "from_above" if name == "short_mug" else "from_robot"
        if name in handovers:
            place_action.update(keep_level=False, handover=handovers[name])
        actions.append(place_action)
    return actions


def pick_mug(env, object, **kwargs):
    """Select upright vs turnover grasp yaw from target orientation and pace short_mug lifts."""
    from persona_robot_bench.control import skills
    from persona_robot_bench.kinematics import quat_to_matrix

    cfg = env.task.config["objects"][object]
    yaw = cfg.get("grasp_yaw_local_deg")
    if object == "short_mug":
        kwargs.setdefault("lift_speed_mps", 0.05)
    try:
        hint = kwargs.get("place_hint") or {}
        goal_orientation = hint.get("orientation_wxyz", [1, 0, 0, 0])
        if (goal_orientation is not None and "upright_grasp_yaw_local_deg" in cfg
                and quat_to_matrix(goal_orientation)[2, 2] > 0):
            cfg["grasp_yaw_local_deg"] = cfg["upright_grasp_yaw_local_deg"]
        return skills.pick(env, object, **kwargs)
    finally:
        if yaw is None:
            cfg.pop("grasp_yaw_local_deg", None)
        else:
            cfg["grasp_yaw_local_deg"] = yaw


def place_mug(env, object, **kwargs):
    """Apply placed-object clearance defaults and smooth upright shelf wrist transitions."""
    import numpy as np
    from persona_robot_bench.control import skills
    from persona_robot_bench.kinematics import quat_to_matrix

    kwargs.setdefault("clears_objects", True)
    kwargs.setdefault("careful_folds", True)
    kwargs.setdefault("ik_seed", "commanded")
    side = next((s for s, (name, _) in env.held.items() if name == object), None)
    goal_orientation = kwargs.get("orientation_wxyz")
    upright = (not kwargs.get("handover")
               and (goal_orientation is None or quat_to_matrix(goal_orientation)[2, 2] > 0))
    if upright:
        # Reversing the front insertion clears the stored row before folding.
        kwargs.setdefault("approach", "from_above" if object == "short_mug" else "from_robot")
    elif object == "medium_mug" and kwargs.get("handover"):
        # The receiving hand must clear the medium rim before the next counter pick.
        if kwargs["handover"].get("retreat_back_m") is None:
            kwargs["handover"] = {**kwargs["handover"], "retreat_back_m": 0.12}
    def execute_place():
        staged_release = ((upright and object == "short_mug")
                          or (not upright and object == "medium_mug" and kwargs.get("handover")))
        if not (staged_release and side is not None and kwargs.get("release", True)):
            return skills.place(env, object, **kwargs)
        # Lift the fingers clear before backing: sideways motion beside either
        # the upright rim or inverted receiving grip can tip the released mug.
        result = skills.place(env, object, **{**kwargs, "release": False})
        release_side = next(s for s, (name, _) in env.held.items() if name == object)
        tcp = np.asarray(env.tcp_pose(release_side)["position"])
        outward = np.array([env.base["x"], env.base["y"], tcp[2]]) - tcp
        outward /= np.linalg.norm(outward) or 1.0
        # _let_go reverses this horizontal return corridor after release_lift_m.
        distance = 0.25 if upright else kwargs["handover"]["retreat_back_m"]
        corridor = [tcp + float(distance) * outward, tcp]
        speed = kwargs.get("speed_mps", skills.DEFAULT_SPEED_MPS)
        if upright:
            env.detach(release_side)
            skills._release(env, release_side, obj=object)
            tcp = np.asarray(env.tcp_pose(release_side)["position"])
            lift = float(env.task.config["objects"][object]["release_lift_m"])
            raised = tcp + [0, 0, lift]
            back = raised + float(distance) * outward
            retreat = [tcp, raised, back, back - [0, 0, 0.12]]
            rotation = env.backend.link_pose(skills.g1.PALM[release_side])[:3, :3]
            durations = skills.motion.segment_durations(retreat, speed)
            rim_clear_fraction = durations[0] / sum(durations)
            # Keep fingers vertical through the rim, then let the empty wrist
            # turn: its grasp orientation is unreachable near the chest.
            skills._move_tcp(env, release_side, retreat, speed,
                             rotation=lambda fraction: rotation if fraction <= rim_clear_fraction else None,
                             commanded_seed=True)
            if kwargs["careful_folds"]:
                env.__dict__["_careful_folds"] = env.recorder
            skills.ready(env, release_side)
        else:
            skills._let_go(env, release_side, object, corridor, 0, -outward, speed,
                           careful_folds=kwargs["careful_folds"])
        return result

    cfg = env.task.config["objects"][object]
    full_open = cfg.get("release_full_open")
    if object == "short_mug":
        # The upright rim surrounds the fingers; the inverted base is solid.
        cfg["release_full_open"] = upright
    try:
        if not upright:
            # Closed receiving fingers need a gentle set-down before releasing the rim.
            kwargs.setdefault("near_target", {"radius_m": 0.12, "max_speed_mps": 0.06})
        if not upright or object not in ("short_mug", "tall_mug") or side is None or "_shaper" in env.__dict__:
            return execute_place()
        skills._start_shaping(env, side, 5)
        try:
            return execute_place()
        finally:
            shaper = env.__dict__.get("_shaper")
            try:
                for _ in range(len(shaper.history) if shaper else 0):
                    if env.done:
                        break
                    skills._tick(env)
            finally:
                env.__dict__.pop("_shaper", None)
    finally:
        if full_open is None:
            cfg.pop("release_full_open", None)
        else:
            cfg["release_full_open"] = full_open



skill_handlers = {"pick": pick_mug, "place": place_mug}
