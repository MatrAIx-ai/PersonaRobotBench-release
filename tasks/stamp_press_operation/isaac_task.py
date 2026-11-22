"""Standard-runner adapter: records the state history and scores it with task_logic."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from stamp_press_operation._support.runner_adapter import TrajectoryTask


class PersonalizedTask(TrajectoryTask):
    def __init__(self, persona="A"):
        super().__init__(HERE, persona)
