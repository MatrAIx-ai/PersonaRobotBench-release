"""Build and validate all PDF setup packages using an available USD Python."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.setup_task_generate import ROOT, PACKAGES, specifications
from scripts.setup_task_scene import SetupBuilder
from scripts.setup_task_validate import validate


if __name__ == "__main__":
    specifications()
    for spec in PACKAGES:
        SetupBuilder(ROOT / "tasks" / spec.folder).build()
        validate(ROOT / "tasks" / spec.folder)
