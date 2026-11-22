from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from robobench_support.persona_scene_builder import configure, build, apply_reference
configure(Path(__file__).resolve().parent)
if __name__=="__main__": build(Path(__file__).resolve().parent)
