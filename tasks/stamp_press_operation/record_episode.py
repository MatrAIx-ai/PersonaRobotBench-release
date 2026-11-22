"""Record one integrity-checked physical episode (dense trace, native contacts, RTX video).

This is the evidence recorder behind records/ and runtime_report.json. The common
launcher entry point is run_task.py; GPU-pinned convenience launch:
    python3 -B stamp_press_operation/launch.py --gpu 1 stamp_press_operation/record_episode.py --persona A --seed 0 --out <fresh-dir>
"""
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from stamp_press_operation._support.runtime import main

if __name__ == "__main__":
    main(Path(__file__).resolve().parent)
