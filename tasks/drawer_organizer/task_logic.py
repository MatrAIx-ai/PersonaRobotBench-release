from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.persona_task_logic import TaskLogic

_logic = TaskLogic(Path(__file__).resolve().parent)
ROOT = _logic.root
CONFIG = _logic.config
PERSONAS = _logic.personas
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation
