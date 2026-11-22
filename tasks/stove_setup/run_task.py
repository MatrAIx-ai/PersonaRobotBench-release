"""Inspect a scene or run an external manipulation policy in Isaac Sim."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.persona_task_runner import main

if __name__ == "__main__":
    main()
