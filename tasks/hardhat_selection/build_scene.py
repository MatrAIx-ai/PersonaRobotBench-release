"""Build the task's shared initial scene and direct persona reference layouts."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.industrial_worksite_scene import ElectricalWorksiteBuilder
HERE = Path(__file__).resolve().parent
builder = ElectricalWorksiteBuilder(HERE)
apply_reference = builder.apply_reference
if __name__ == "__main__":
    builder.build()
