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
    """Keep B's unconstrained heading instead of twisting a flat grasp over the desk."""
    goal = reference_state(persona)["tablet"]
    pick = {"skill": "pick", "object": "tablet", "side": "right" if persona == "A" else "left"}
    place = {"skill": "place", "object": "tablet", **goal}
    if persona == "B":
        place.pop("orientation_wxyz")
    return [pick, place]
