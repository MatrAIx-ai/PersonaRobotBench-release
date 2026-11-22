"""Build the task's shared initial scene and direct persona reference layouts."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.expansion_task_scene import ExpansionBuilder
HERE = Path(__file__).resolve().parent
builder = ExpansionBuilder(HERE)
apply_reference = builder.apply_reference
if __name__ == "__main__":
    from scripts.task_context_rooms import ensure_task_context
    builder.build()
    ensure_task_context(HERE)
