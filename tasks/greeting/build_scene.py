"""Regenerate common initial and explicitly labelled reference USD scenes."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.behavior_task_scene import BehaviorBuilder
builder = BehaviorBuilder(Path(__file__).resolve().parent)
apply_reference = builder.apply_reference
if __name__ == "__main__": builder.build(builder.scene)
