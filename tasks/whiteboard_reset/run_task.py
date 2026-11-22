"""Task package entry point; Isaac execution remains unvalidated."""
from pathlib import Path
import sys
# Packages live in tasks/; import this package by name and the repository scripts by root.
_TASKS = Path(__file__).resolve().parents[1]
if str(_TASKS) not in sys.path:
    sys.path[:0] = [str(_TASKS.parent), str(_TASKS)]
from whiteboard_reset._support.runner import main, parser_for

def parse_args(argv=None):
    return parser_for("whiteboard_reset", argv)

if __name__ == "__main__":
    main("whiteboard_reset")
