"""Build the tasks marked 'To be built' in the supplied 2026-10-03 table."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.task_registry import DOCUMENT_TASKS, resolve_task


def select_tasks(selectors=None):
    if not selectors:
        return DOCUMENT_TASKS
    folders = set()
    for value in selectors:
        try:
            folder = resolve_task(value)
        except KeyError:
            raise ValueError(f"Unknown task: {value}") from None
        if folder not in {entry[2] for entry in DOCUMENT_TASKS}:
            raise ValueError(f"{value} is outside the retained document-task cohort")
        folders.add(folder)
    return [entry for entry in DOCUMENT_TASKS if entry[2] in folders]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", nargs="+", help="One or more public aliases or task numbers; default: all retained document tasks")
    parser.add_argument("--validate", action="store_true", help="Validate generated USD composition and task APIs")
    args = parser.parse_args()
    try:
        tasks = select_tasks(args.task)
    except ValueError as exc:
        parser.error(str(exc))
    for number, alias, folder in tasks:
        print(f"Building {number}: {alias}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "tasks" / folder / "build_scene.py")], cwd=ROOT, check=True)
    if args.validate:
        from scripts.validate_document_tasks import validate
        validate(tasks)


if __name__ == "__main__":
    main()
