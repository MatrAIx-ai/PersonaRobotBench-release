"""Run with python -m whiteboard_reset.validate (USD Python)."""
from pathlib import Path
import sys
# Packages live in tasks/; import this package by name and the repository scripts by root.
_TASKS = Path(__file__).resolve().parents[1]
if str(_TASKS) not in sys.path:
    sys.path[:0] = [str(_TASKS.parent), str(_TASKS)]
from whiteboard_reset._support.validation import validate_package
if __name__ == "__main__":
    validate_package('whiteboard_reset')
