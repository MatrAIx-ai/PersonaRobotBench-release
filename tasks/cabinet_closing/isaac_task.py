"""Physical task adapter: G1 joint actions; records the simulator trajectory the persona check needs."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.process_task_isaac import ProcessTask
from scripts.task_kit_isaac import as_numpy
from task_logic import ROOT, _logic


class PersonalizedTask(ProcessTask):
    def __init__(self, persona="A"):
        super().__init__(ROOT, persona, logic=_logic)
