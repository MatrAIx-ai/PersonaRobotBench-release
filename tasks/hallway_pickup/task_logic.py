"""Persona task definitions and evaluation; no simulator imports.

Each roommate's two things go into their own basket; everyone else's things must stay untouched throughout.
"""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.process_task_logic import ProcessTaskLogic
from scripts.task_kit import plan as _plan


class Logic(ProcessTaskLogic):
    def progress(self, state, bb):
        """Items resting in their owner's basket, capped at two, divided by two."""
        count = sum(bool(self.predicate({"check": "inside", "object": name, "region": cfg["owner_basket"], "tolerance": 0.01},
                                        state, bb)) for name, cfg in self.config["objects"].items())
        return min(count, 2)/2


_logic = Logic(Path(__file__).resolve().parent)
ROOT, CONFIG, PERSONAS, CRITERIA = _logic.root, _logic.config, _logic.personas, _logic.criteria
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
reference_trajectory = _logic.reference_trajectory
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation


def plan(persona):
    return _plan(_logic, persona)
