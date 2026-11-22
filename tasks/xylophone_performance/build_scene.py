"""Build or inspect this task's USD draft scenes."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.draft_scene_builder import build
from scripts import persona_scene_builder

def apply_reference(stage, persona):
    persona_scene_builder.configure(ROOT)
    persona_scene_builder.apply_reference(stage, persona)

if __name__ == "__main__": build(ROOT)
