"""Build expansion packages included in the public benchmark release."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.expansion_catalog import TASKS as EXPANSION_TASKS
from scripts.task_registry import ALL_TASKS, resolve_task


def select_tasks(selectors=None):
    public = {folder for _, _, folder in ALL_TASKS}
    tasks = [entry for entry in EXPANSION_TASKS if entry[2] in public]
    if not selectors:
        return tasks
    folders = set()
    for value in selectors:
        try:
            folder = resolve_task(value)
        except KeyError:
            raise ValueError(f"Unknown task: {value}") from None
        if folder not in {entry[2] for entry in tasks}:
            raise ValueError(f"{value} is not an expansion task package")
        folders.add(folder)
    return [entry for entry in tasks if entry[2] in folders]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", nargs="+")
    parser.add_argument("--generate", action="store_true", help="Regenerate selected package source/config from the catalog first")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    try:
        tasks = select_tasks(args.task)
    except ValueError as exc:
        parser.error(str(exc))
    if args.generate:
        from scripts.expansion_catalog import specifications
        from scripts.expansion_task_support import write_specs
        selected = {folder for _, _, folder in tasks}
        write_specs([spec for spec in specifications() if spec.folder in selected])
    for number, _, folder in tasks:
        print(f"Building {number}: {folder}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "tasks" / folder / "build_scene.py")], cwd=ROOT, check=True)
    if args.validate:
        from scripts.validate_expansion_tasks import validate
        validate(tasks)


if __name__ == "__main__":
    main()
