"""Task-local expert controls for shelf insertion and persona-specific door closing pace."""
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path[:0] = [str(Path(__file__).resolve().parents[2]),
                str(Path(__file__).resolve().parents[1]),
                str(Path(__file__).resolve().parent)]

# Load this task's logic by file under a unique name: a bare `import task_logic` would reuse another task's
# module that a native multi-task run left in sys.modules.
_spec = importlib.util.spec_from_file_location("_cabinet_closing_task_logic", Path(__file__).resolve().parent / "task_logic.py")
_logic = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_logic)

ROOT = _logic.ROOT
CONFIG = _logic.CONFIG
PERSONAS = _logic.PERSONAS
CRITERIA = _logic.CRITERIA
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
reference_trajectory = _logic.reference_trajectory
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation
plan = _logic.plan


class _SharedPlanView:
    """Hide this adapter's expert hook when requesting the shared plan."""

    def __init__(self, task):
        self._task = task
        self.native = SimpleNamespace()

    def __getattr__(self, name):
        return getattr(self._task, name)


def _door_pace(persona):
    """Derive closing speed and profile from each persona's fixture_speed rule."""
    for item in read_config("process_criteria.json")[persona]:
        if item["rule"] == "fixture_speed" and item["fixture"] == "cabinet_door":
            if "max_radps" in item:
                return math.floor(item["max_radps"] / 1.5 * 10) / 10, "smoothstep"
            return math.ceil(item["min_radps"] * 1.3 * 10) / 10, "linear"
    raise KeyError("cabinet_closing: no cabinet_door fixture_speed preference")


def expert_plan(persona):
    """Insert level below the cabinet top, then close at the persona's requested pace."""
    from persona_robot_bench.experts import SkillExpert
    from persona_robot_bench.task_api import Task

    shared = SkillExpert(_SharedPlanView(Task("cabinet_closing")), persona).plan(
        {"objects": initial_state()})
    speed, profile = _door_pace(persona)
    out = []
    for action in shared:
        if action.get("skill") == "operate":
            out.append(dict(action, speed=speed, profile=profile))
        elif action.get("skill") == "place":
            out.append(dict(action, approach="from_robot", speed_mps=0.22,
                            near_target={"radius_m": 0.30, "max_speed_mps": 0.08},
                            ik_seed="commanded", careful_folds=True))
        else:
            out.append(action)
    return out
