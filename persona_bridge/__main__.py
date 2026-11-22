"""Command line and local HTTP access to the instruction bridge."""
import argparse
import importlib
import json
from pathlib import Path
import sys

from .catalog import export_case, load_task, task_catalog
from .instructions import personalize_instruction
from .profiles import load_profile


def _write(value, path=None):
    body = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    else:
        sys.stdout.write(body)


def _callable(value):
    module, separator, name = value.partition(":")
    if not separator or not module or not name:
        raise ValueError("--resolver must be an importable module:function")
    function = getattr(importlib.import_module(module), name)
    if not callable(function):
        raise ValueError("--resolver must identify a callable")
    return function


def validate_catalog():
    results = []
    for task in task_catalog():
        for case in task["cases"]:
            compiled = personalize_instruction(task["raw_instruction"], export_case(task["id"], case), task=task["id"])
            valid = compiled["status"] == "ready" and compiled["evaluation_binding"]["case_id"] == case
            results.append({"task_id": task["id"], "case_id": case, "valid": valid,
                            "status": compiled["status"], "compiler": compiled["provenance"]["compiler"]})
    return {"scope": "instruction compilation and evaluation binding only; no robot execution",
            "task_count": len(task_catalog()), "case_count": len(results),
            "passed": sum(item["valid"] for item in results), "results": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    compile_parser = sub.add_parser("compile", help="MatrAIx/profile + raw instruction → instruction JSON")
    compile_parser.add_argument("--task", required=True, help="Registered task number, alias or folder")
    compile_parser.add_argument("--profile", required=True, help="JSON or YAML persona file")
    compile_parser.add_argument("--raw-instruction", help="Defaults to the task's shared instruction; does not change scoring")
    compile_parser.add_argument("--mappings", help="Explicit native-attribute → task-preference mapping JSON")
    compile_parser.add_argument("--resolver", help="Optional trusted module:function inference plugin")
    compile_parser.add_argument("--output")
    export = sub.add_parser("export-case", help="Export a namespaced existing preference/history baseline")
    export.add_argument("--task", required=True)
    export.add_argument("--case", required=True)
    export.add_argument("--output")
    catalog = sub.add_parser("catalog", help="List registered task instructions and case IDs")
    catalog.add_argument("--output")
    validate = sub.add_parser("validate-catalog", help="Compile and bind every registered case on CPU")
    validate.add_argument("--output")
    server = sub.add_parser("serve", help="Run the local JSON HTTP interface")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    try:
        if args.command == "compile":
            spec = load_task(args.task)
            mapping = json.loads(Path(args.mappings).read_text(encoding="utf-8")) if args.mappings else None
            result = personalize_instruction(args.raw_instruction if args.raw_instruction is not None else spec.instruction,
                                             load_profile(args.profile), task=spec,
                                             mappings=mapping,
                                             resolver=_callable(args.resolver) if args.resolver else None)
            _write(result, args.output)
            return 0 if result["status"] == "ready" else 2
        if args.command == "export-case":
            _write(export_case(args.task, args.case), args.output)
        elif args.command == "catalog":
            _write(task_catalog(), args.output)
        elif args.command == "validate-catalog":
            report = validate_catalog()
            _write(report, args.output)
            return 0 if report["passed"] == report["case_count"] else 1
        elif args.command == "serve":
            from .server import serve
            serve(args.host, args.port)
        return 0
    except (ValueError, TypeError, KeyError, OSError, ImportError, AttributeError) as error:
        parser.exit(2, f"persona_bridge: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
