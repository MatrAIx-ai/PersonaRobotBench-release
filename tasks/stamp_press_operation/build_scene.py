"""Build the environment, the G1 initial scene and the preview-only goal layers."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from stamp_press_operation._support.scene_builder import apply_reference as _apply_reference, build_task


def apply_reference(stage, persona):
    """Place fixtures at the persona's reference travel in the session layer (preview only)."""
    _apply_reference(HERE, stage, persona)


if __name__ == "__main__":
    from scripts.task_context_rooms import ensure_task_context
    build_task(HERE)
    ensure_task_context(HERE)

    from scripts.bind_display_colors import bind_paths
    bind_paths(sorted((Path(__file__).resolve().parent / "scenes").glob("*stamp_press_operation*.usda")))
