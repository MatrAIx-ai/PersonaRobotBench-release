"""Task package entry point; Isaac execution remains unvalidated."""
from pathlib import Path
import sys
# Packages live in tasks/; import this package by name and the repository scripts by root.
_TASKS = Path(__file__).resolve().parents[1]
if str(_TASKS) not in sys.path:
    sys.path[:0] = [str(_TASKS.parent), str(_TASKS)]
from whiteboard_reset._support.runtime import MeasuredTask, as_numpy

class PersonalizedTask(MeasuredTask):
    def __init__(self, persona="A"):
        super().__init__("whiteboard_reset", persona)
