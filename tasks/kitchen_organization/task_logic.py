from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.persona_task_logic import TaskLogic
_logic=TaskLogic(Path(__file__).resolve().parent)
ROOT=_logic.root
CONFIG=_logic.config
PERSONAS=_logic.personas
read_config=_logic.read_config
initial_state=_logic.initial_state
reference_state=_logic.reference_state
make_observation=_logic.make_observation
evaluate=_logic.evaluate
rotation=_logic.rotation


def _transport(env, skill, object, kwargs):
    from copy import deepcopy

    # B keeps the careful schedule. A uses damped brisk motion without the
    # repeated waits needed by B; large IK branch jumps stay interpolated.
    original = env.task.spec
    if kwargs.get("speed_mps", 0.0) >= 0.50:
        env.task.spec = deepcopy(original)
        env.task.spec["control"]["arm_step_onset_rad"] = 0.12 if object == "ladle" else 0.25
        env.task.spec["control"]["avoid_unheld_objects"] = object.startswith("spice_")
        for section in ("carry", "place"):
            env.task.spec[section]["max_step_rad"] = 0.12
    try:
        return skill(env, object, **kwargs)
    finally:
        env.task.spec = original


def _place(env, object, **kwargs):
    from persona_robot_bench.control import skills
    return _transport(env, skills.place, object, kwargs)


def _pick(env, object, **kwargs):
    from persona_robot_bench.control import skills

    # Fold at the starting stance: beside the counter, B's empty left arm
    # can be unable to fold and its subsequent torso sweep can hit basil.
    if (object == "spice_basil" and kwargs.get("side") == "right"
            and env.elapsed == 0 and not env.held):
        if not skills._torso_back(env):
            raise skills.SkillFailed("no collision-free folded posture before basil approach")
    # The drawer-bound spatula stays above its pickup point. Tucking its long
    # head beside the torso can lever the physical grasp out of alignment.
    if object == "spatula" and kwargs.get("carry_orientation_wxyz") is None:
        kwargs["lift_only"] = True
    _transport(env, skills.pick, object, kwargs)


skill_handlers = {"pick": _pick, "place": _place}


def expert_plan(persona):
    """Use brisk transport for A and local precision at each utensil goal."""
    from types import SimpleNamespace
    from persona_robot_bench.experts import SkillExpert
    from persona_robot_bench.task_api import load_task

    task = load_task("kitchen")
    # A local module view avoids re-entering this hook; the generic planner
    # owns persona order, arm choices, goals and orientation constraints.
    task.native = SimpleNamespace(**{k: v for k, v in vars(task.native).items()
                                    if k != "expert_plan"})
    actions = SkillExpert(task, persona).plan({"objects": task.initial_state()})
    for action in actions:
        if action["skill"] == "place" and action["object"] in ("spatula", "ladle"):
            # The open drawer needs precision only at its mouth; the holder
            # uses a short slow insertion zone for persona A.
            action["near_target"] = ({"radius_m": 0.30, "max_speed_mps": 0.12}
                                     if persona == "B" else
                                     {"radius_m": 0.30, "max_speed_mps": 0.12,
                                      "final_approach_only": True, "insertion_m": 0.08})
    return actions
