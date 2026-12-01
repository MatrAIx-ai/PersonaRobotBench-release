"""Offline USD builder; run as python -m whiteboard_reset.build_scene."""
from pathlib import Path
import sys
# Packages live in tasks/; import this package by name and the repository scripts by root.
_TASKS = Path(__file__).resolve().parents[1]
if str(_TASKS) not in sys.path:
    sys.path[:0] = [str(_TASKS.parent), str(_TASKS)]
from pathlib import Path
from whiteboard_reset._support.scenes import build
if __name__ == "__main__":
    from scripts.task_context_rooms import ensure_task_context
    build(Path(__file__).resolve().parent)
    ensure_task_context(Path(__file__).resolve().parent)

    from scripts.bind_display_colors import bind_paths
    bind_paths(sorted((Path(__file__).resolve().parent / "scenes").glob("*whiteboard_reset*.usda")))
