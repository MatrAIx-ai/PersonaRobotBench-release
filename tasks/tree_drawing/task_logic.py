"""Document task API with explicit temporal evidence requirements."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.behavior_task_logic import BehaviorLogic
_logic = BehaviorLogic(Path(__file__).resolve().parent)
ROOT, CONFIG, PERSONAS = _logic.root, _logic.config, _logic.personas
read_config, initial_state, reference_state = _logic.read_config, _logic.initial_state, _logic.reference_state
make_observation, evaluate, rotation = _logic.make_observation, _logic.evaluate, _logic.rotation
plan = _logic.plan
