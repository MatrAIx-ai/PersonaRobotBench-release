from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.task_kit_validate import validate
from scripts.process_task_validate import validate_process

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    validate_process(root, validate(root))
