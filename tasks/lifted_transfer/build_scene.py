"""Build the physical task scene, G1 composition, and identical endpoint previews."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.transfer_task_scene import TransferBuilder
builder = TransferBuilder(Path(__file__).resolve().parent)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build()
