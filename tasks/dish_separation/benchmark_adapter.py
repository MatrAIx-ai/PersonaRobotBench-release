"""Task-local expert controls for level shelf insertion and same-side cabinet door closing."""
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

_LOGIC_PATH = Path(__file__).resolve().parent / "task_logic.py"
_SPEC = importlib.util.spec_from_file_location("_dish_separation_task_logic", _LOGIC_PATH)
_logic = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_logic)

ROOT = _logic.ROOT
CONFIG = _logic.CONFIG
PERSONAS = _logic.PERSONAS
CRITERIA = _logic.CRITERIA
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation
plan = _logic.plan


PICK_LIFT_M = 0.21


def _nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


def _object_schema(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


external_action_schemas = [
    _object_schema(
        {
            "skill": {"type": "string", "enum": ["close_door"]},
            "fixture": {"type": "string", "enum": ["left_door", "right_door"]},
            "value": {"type": "number"},
            "speed": _nullable({"type": "number", "exclusiveMinimum": 0}),
            "tolerance": _nullable({"type": "number", "exclusiveMinimum": 0}),
            "strokes": _nullable({"type": "integer", "minimum": 1, "maximum": 20}),
            "profile": _nullable({"type": "string", "enum": ["smoothstep", "linear"]}),
        }
    ),
    _object_schema({"skill": {"type": "string", "enum": ["settle_cabinet"]}}),
]


class _SharedPlanView:
    """Hide this adapter's expert hook when requesting the shared plan."""

    def __init__(self, task):
        self._task = task
        self.native = SimpleNamespace()

    def __getattr__(self, name):
        return getattr(self._task, name)


def expert_plan(persona):
    """Insert plates horizontally into the shelf compartment and stage same-side door approaches."""
    from persona_robot_bench.experts import SkillExpert
    from persona_robot_bench.task_api import Task

    shared = SkillExpert(_SharedPlanView(Task("plates")), persona).plan({"objects": initial_state()})
    out = []
    for action in shared:
        if action.get("skill") == "pick":
            obj_name = action.get("object", "")
            if action.get("side") == "right":
                pick_x = 0.04
            elif obj_name.startswith("blue_"):
                pick_x = 0.05
            else:
                pick_x = -0.04
            out.append({"skill": "move_base", "x": pick_x, "y": -0.55, "yaw": math.pi / 2})
            out.append(dict(action, fixed_base=True, grasp_kind="palm_down", lift_m=PICK_LIFT_M))
        elif action.get("skill") == "place":
            out.append(
                dict(
                    action,
                    approach="from_robot",
                    speed_mps=0.22,
                    near_target={"radius_m": 0.28, "max_speed_mps": 0.10},
                    ik_seed="commanded",
                    careful_folds=True,
                )
            )
        elif action.get("skill") == "operate":
            side_x = -0.25 if action.get("fixture") == "left_door" else 0.25
            out.append({"skill": "move_base", "x": side_x, "y": -0.60, "yaw": math.pi / 2})
            out.append(dict(action, skill="close_door"))
        else:
            out.append(action)
    out.append({"skill": "settle_cabinet"})
    return out


def pick_plate(env, **kwargs):
    """Default counter-plate picks to the overhang-clearing lift when omitted by external callers."""
    from persona_robot_bench.control import skills

    if kwargs.get("lift_m") is None:
        kwargs["lift_m"] = PICK_LIFT_M
    return skills.pick(env, **kwargs)


def settle_cabinet(env):
    """Hold joint commands until released plates and door links are quiet for one second."""
    from persona_robot_bench.control.skills import SkillFailed

    quiet = 0
    for _ in range(150):
        env._apply()
        if env.done:
            raise TimeoutError("time limit while settling cabinet")
        quiet = quiet + 1 if all(env.backend.runtime_checks().values()) else 0
        if quiet >= 30:
            return
    raise SkillFailed("cabinet did not become stationary within five seconds")


# The hand on the door's own side swings the open panel in; the other hand, reaching the free edge
# from the cabinet centre, finishes the travel. Left to the stance search, the second grasp picks
# either hand, and the near hand stalls against the half-closed panel.
DOOR_HANDS = {"left_door": ("left", "right"), "right_door": ("right", "left")}
DOOR_HANDOVER_RAD = 0.35


def close_door(env, fixture, value, strokes=None, **options):
    """Close a cabinet door in two grasps with a fixed hand for each."""
    from persona_robot_bench.control import g1, skills

    current = float(env.backend.fixture_value(fixture))
    handover = math.copysign(DOOR_HANDOVER_RAD, current)
    legs = [(DOOR_HANDS[fixture][1], value, None)]
    if abs(current) > DOOR_HANDOVER_RAD + 0.1 and abs(value) < DOOR_HANDOVER_RAD:
        legs.insert(0, (DOOR_HANDS[fixture][0], handover, 1))
    stance = skills._station
    try:
        for side, goal, leg_strokes in legs:
            skills._station = lambda env_, target, sides=None, **kw: stance(env_, target, sides=(side,), **kw)
            try:
                skills.operate(env, fixture, goal, strokes=leg_strokes if leg_strokes is not None else strokes, **options)
            except skills.SkillFailed:
                if goal == value:
                    raise  # the first leg may let go early; the second grasp continues from there
    finally:
        skills._station = stance
    skills.ready(env, legs[-1][0])
    if any(abs(env.arm.q.get(j, 0.0)) >= 0.02 for j in g1.WAIST):
        skills._joint_path(env, [{j: 0.0 for j in g1.WAIST}], 1.2)


skill_handlers = {"pick": pick_plate, "operate": close_door, "settle_cabinet": settle_cabinet, "close_door": close_door}


def seek_grasp_contact(env, side, name, rotation, commanded_seed):
    """Lower the closed hand at 1 cm/s, at most 6 mm, until PhysX reports contact.

    The clear open-hand hover stays unchanged. A dinner plate's recessed bowl
    can sit below the finger sweep at that hover height. This short tactile
    approach reaches the bowl after closure without a pose-assisted attachment.
    """
    import numpy as np
    from persona_robot_bench.control import g1, skills, stations

    start = np.asarray(env.tcp_pose(side)["position"], float)
    base = env.backend.base_pose()
    measured = dict(env.backend.joint_positions())
    hand = np.array(["hand" in link for link in g1.sample_links(side)])
    initial_points = g1.collision_points(measured, base, (side,))[side][hand]
    maximum_penetration = stations.penetration(env.task.key, initial_points)[0] + 0.002
    for step in range(1, 19):
        if env.backend.has_grasp_contact(side, name):
            return
        point = start - [0, 0, step * 0.006 / 18]
        joints, _ = skills._solve(env, side, point, rotation, commanded_seed=commanded_seed)
        candidate = {**env.backend.joint_positions(), **joints}
        points = g1.collision_points(candidate, base, (side,))[side][hand]
        if stations.penetration(env.task.key, points)[0] > maximum_penetration:
            return
        skills._tick(env, joints)
