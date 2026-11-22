"""Read object poses and fixture joint values from a USD stage."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit import state_from_stage as _state_from_stage, local_corners, world_corners, fold_angle, joint_value
from task_logic import CONFIG

def state_from_stage(stage):
    return _state_from_stage(stage, CONFIG)
