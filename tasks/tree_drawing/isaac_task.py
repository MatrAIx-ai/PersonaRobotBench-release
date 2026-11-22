from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.behavior_task_isaac import BehaviorTask
class PersonalizedTask(BehaviorTask):
    def __init__(self, persona="A"): super().__init__(Path(__file__).resolve().parent, persona)
