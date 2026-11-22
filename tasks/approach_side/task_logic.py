"""Persona task definitions and evaluation; no simulator imports.

Both users want the bottle on the same coaster; where the robot walks relative to the user is the persona check.
"""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.process_task_logic import ProcessTaskLogic
from scripts.task_kit import plan as _plan


class Logic(ProcessTaskLogic):
    def progress(self, state, bb):
        """1 when the bottle stands on the coaster, 0.5 when it stands upright anywhere on the side table."""
        upright = self.predicate({"check": "axis", "object": "water_bottle", "axis": "Z", "direction": [0, 0, 1],
                                  "min_cos": 0.95}, state, bb)
        if not upright:
            return 0.0
        if self.predicate({"check": "center_inside", "object": "water_bottle", "region": "coaster", "tolerance": 0.0}, state, bb):
            return 1.0
        return 0.5 if self.predicate({"check": "on_region", "object": "water_bottle", "region": "side_table",
                                      "tolerance": 0.015}, state, bb) else 0.0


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
