"""Physical task adapter: robot actions drive joints; observations read simulator state."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_isaac import PersonalizedTask as _PersonalizedTask, as_numpy
from task_logic import ROOT

class PersonalizedTask(_PersonalizedTask):
    def __init__(self, persona="A"):
        super().__init__(ROOT, persona)
        self.links.update(self.fixture_links)
