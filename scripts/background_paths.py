"""Resolve task scenes and optional furnished backgrounds without a simulator."""
from pathlib import Path
from home_backgrounds.task_scope import BACKGROUND_EXCLUSIONS
from scripts.repository_paths import repository_path


def background_directory(task_root):
    """Locate shared backgrounds for repository tasks or standalone packages."""
    task_root = Path(task_root)
    for parent in task_root.parents:
        if parent.name in ("tasks", "backup_tasks", "retired_tasks"):
            return parent.parent / "home_backgrounds"
    return task_root.parent / "home_backgrounds"


def scene_path(task_root, layout="initial", *, home=False, scene_name=None):
    """Return an existing layout; report missing backgrounds before Isaac starts.

    Persona availability remains the caller's responsibility, using that task's
    configuration. Background availability comes from the delivered USD files,
    so newly built tasks do not need a second registry or a viewer whitelist.
    """
    task_root = Path(task_root)
    if layout not in ("initial", "A", "B", "C", "D", "environment", "desk"):
        raise ValueError(f"Unknown scene layout: {layout}")
    if home:
        if task_root.name in BACKGROUND_EXCLUSIONS:
            raise ValueError(BACKGROUND_EXCLUSIONS[task_root.name] + " Open the task without --home.")
        if layout in ("environment", "desk"):
            raise ValueError("--home supports persona scenes and the initial scene")
        backgrounds = background_directory(task_root)
        path = repository_path(backgrounds / f"{task_root.name}_home_{layout}.usda", backgrounds.parent)
    else:
        stem = scene_name or task_root.name
        filename = (f"{stem}_g1.usda" if layout == "initial" else
                    f"{stem}.usda" if layout in ("environment", "desk") else
                    f"goal_{layout}.usda")
        path = task_root / "scenes" / filename
    if not path.is_file():
        kind = "Furnished background" if home else "Task scene"
        raise FileNotFoundError(f"{kind} is unavailable for {task_root.name}, layout {layout}: {path}")
    return path
