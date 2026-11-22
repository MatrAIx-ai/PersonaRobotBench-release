"""Record a Task 87 physical policy episode and independently scored evidence."""
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from painter_speaker_volume.runtime import main

if __name__ == "__main__":
    main()
