"""Re-apply the visual post-steps to a task after its scene is rebuilt.

A rebuild rewrites the base scene, so anything layered on afterwards has to be applied again:
bound materials for displayColor-only geometry, real surfaces for a legacy flat Looks block,
library models over box furniture (``config/visual_models.json``), the visual room layer and
plaster on the walls. Each step is idempotent and none touches physics.

  /home/robot/.venvs/amazon-litellm/bin/python -m scripts.finish_scene wine_bottle [...]
"""
import argparse
from pathlib import Path

from scripts.bind_display_colors import bind_paths
from scripts.swap_visual_models import swap_task
from scripts.task_context_rooms import ensure_task_context
from scripts.texture_walls import texture_task
from scripts.upgrade_legacy_looks import upgrade_paths

ROOT = Path(__file__).resolve().parents[1]


def finish(name):
    package = ROOT / "tasks" / name
    scene = package / "scenes" / (name + ".usda")
    bound = bind_paths([scene])[0]
    looks = upgrade_paths([scene])[0]
    models = swap_task(name)
    ensure_task_context(package)
    texture_task(name)
    return bound[1:], looks[1:], len(models)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tasks", nargs="+")
    for name in parser.parse_args().tasks:
        bound, looks, models = finish(name)
        print(f"{name}: displayColor bound {bound}, looks upgraded {looks}, {models} models, room layer attached")


if __name__ == "__main__":
    main()
