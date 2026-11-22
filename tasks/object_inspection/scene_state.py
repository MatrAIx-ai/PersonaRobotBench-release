from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit import state_from_stage as _read
from task_logic import CONFIG
def state_from_stage(stage): return _read(stage, CONFIG)
