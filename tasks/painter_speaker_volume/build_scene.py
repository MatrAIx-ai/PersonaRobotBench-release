"""Rebuild Task 87's portable USD environment and preview-only goal layers."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from painter_speaker_volume.scene import build, apply_reference

if __name__ == "__main__":
    build(ROOT)

    from scripts.bind_display_colors import bind_paths
    bind_paths(sorted((ROOT / "scenes").glob("*painter_speaker_volume*.usda")))
