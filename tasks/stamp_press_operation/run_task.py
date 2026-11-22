"""Common PersonaRobotBench runner (inspect / reference / simulate, --policy, --report, --capture).

Integrity-checked evidence episodes with video are recorded by record_episode.py.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]

from scripts.persona_task_runner import main


if __name__ == "__main__":
    main()
