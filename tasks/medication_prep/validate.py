from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from robobench_support.validate_persona_task import validate
if __name__=="__main__": validate(Path(__file__).resolve().parent)
