"""Validate this new package without invoking any original task validator."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT.parent), str(ROOT)]
from stamp_press_operation._support.validation import main

if __name__ == "__main__":
    raise SystemExit(main(["--task", "stamp_press_operation", *sys.argv[1:]]))
