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
    """Use a clear flat placement or regrasp above the upright rack slot."""
    target = dict(reference_state(persona)["magazine"])
    if persona == "A":  # a nearer spot on the same pile: the side stance reaches it without crouching
        target["position"] = read_config("benchmark.json")["expert"]["pile_place_position"]
    place = {"skill": "place", "object": "magazine", **target, "speed_mps": 0.3,
             "yaw_options_deg": [-90] if persona == "A" else [0, 180]}
    if persona == "B":
        place["handover"] = read_config("benchmark.json")["expert"]["handover"]["B"]["magazine"]
    return [{"skill": "pick", "object": "magazine", "side": "left", "speed_mps": 0.3}, place]
