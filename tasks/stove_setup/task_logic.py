"""Persona task definitions and evaluation; no simulator imports.

Final-state task with three users: burners and the saucepan handle direction encode the user.
"""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit import TaskLogic
from scripts.task_kit import plan as _plan


class Logic(TaskLogic):
    def progress(self, state, bb):
        """Fraction of the two pots standing upright on any burner."""
        burners = [r for r in self.config["regions"] if r.startswith("burner_")]
        done = 0
        for name in ("stock_pot", "saucepan"):
            upright = self.predicate({"check": "axis", "object": name, "axis": "Z", "direction": [0, 0, 1], "min_cos": 0.95}, state, bb)
            done += upright and any(self.predicate({"check": "center_inside", "object": name, "region": r, "tolerance": 0.0},
                                                   state, bb) for r in burners)
        return done/2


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
