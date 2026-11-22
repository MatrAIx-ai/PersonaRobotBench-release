from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.validate_expansion_tasks import validate_package
if __name__ == "__main__":
    validate_package(Path(__file__).resolve().parent)
