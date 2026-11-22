"""Task definitions and geometry-only or measured-runtime scoring."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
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


def expert_plan(persona):
    """Set the low control before reaching up, and tilt before its parent yaw."""
    initial, goal = initial_state(), reference_state(persona)
    return [{"skill": "operate", "fixture": name, "value": goal[name]["joint_position"]}
            for name in ("oscillation", "tilt", "yaw")
            if abs(goal[name]["joint_position"] - initial[name]["joint_position"]) > 1e-3]
