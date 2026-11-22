"""G1 joint actions and actual pose/contact capture for the cup-grasp transfer task."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.transfer_task_isaac import TransferTask, as_numpy


class PersonalizedTask(TransferTask):
    def __init__(self, persona="A"):
        super().__init__(Path(__file__).resolve().parent, persona)
