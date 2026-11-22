"""G1 joint-action adapter with measured object/fixture velocities."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.setup_task_isaac import SetupPersonalizedTask
from task_logic import ROOT
from scripts.expansion_task_logic import ExpansionTaskLogic
class PersonalizedTask(SetupPersonalizedTask):
    def __init__(self, persona="A"):
        super().__init__(ROOT, persona)
        self.logic = ExpansionTaskLogic(ROOT)
        self.config = self.logic.config
