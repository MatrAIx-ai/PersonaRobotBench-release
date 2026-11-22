"""Opt-in shared runner bootstrap for every registered task, including old runners."""
import argparse
from pathlib import Path
import sys


def main(argv=None):
    # Loading an existing task for preflight must not create files in its package.
    sys.dont_write_bytecode = True
    repository = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repository))
    from scripts.task_registry import resolve_task

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--task", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args, remaining = parser.parse_known_args(argv)
    try:
        folder = resolve_task(args.task)
    except KeyError:
        parser.error("Unknown registered task: " + args.task)
    if not any(value == "--instruction-file" or value.startswith("--instruction-file=") for value in remaining) and not any(value in ("--help", "-h") for value in remaining):
        parser.error("This opt-in runner requires --instruction-file; use run_task.sh for legacy execution")
    # Bare task_logic / isaac_task imports must resolve to the selected package.
    sys.path.insert(0, str(repository / "tasks" / folder))
    from scripts.persona_task_runner import main as run

    return run(remaining, preflight_only=args.validate_only)


if __name__ == "__main__":
    main()
