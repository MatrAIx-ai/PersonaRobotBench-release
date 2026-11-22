"""One entrypoint for the legacy synthetic and real-human V2D workflows.

The name ``task100`` selects the legacy synthetic track, not task ID 100.
Mappings, native runtime scores, and source-persona scores stay separate.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import uuid


ROOT = Path(__file__).resolve().parents[1]
OUTCOME_FIELDS = (
    "task_success", "persona_success", "physical_quality",
    "personalized_goal_state_success",
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subtask", choices=("task100", "v2d"), default="task100",
                        help="Legacy synthetic track (default) or real-human V2D")
    parser.add_argument("--task", default="1", help="Synthetic registered task ID/alias; separate from a V2D source clip ID")
    parser.add_argument("--clip-id", "--clip", type=int, dest="clip_id")
    parser.add_argument("--output", "--out", type=Path, dest="output", help="Fresh run directory; generated when omitted")
    parser.add_argument("--backend", choices=("codex", "rules", "api"), default=os.environ.get("PRB_ASTRA_BACKEND", "codex"),
                        help="codex uses the existing authenticated local Astra workflow; unsupported track/backend combinations fail explicitly")
    parser.add_argument("--api-key-env", default=os.environ.get("PRB_ASTRA_API_KEY_ENV", "OPENAI_API_KEY"),
                        help="Name of the API key environment variable; never pass a secret value")
    parser.add_argument("--api-base-url-env", default=os.environ.get("PRB_ASTRA_API_BASE_URL_ENV", "OPENAI_BASE_URL"),
                        help="Name of the HTTPS Responses API base URL environment variable")
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument("--reasoning-effort", "--effort", dest="reasoning_effort", default="medium")
    parser.add_argument("--seed", type=int, help="Reserved until a track wires a real simulation reset seed; currently rejected")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare requests/configuration without model or simulator execution")
    parser.add_argument("--evidence", type=Path, help="Haodi public profile/memory evidence JSON (Task 1 mapper)")
    parser.add_argument("--profile", type=Path, help="Explicit synthetic task-preference profile JSON")
    parser.add_argument("--policy", help="Legacy synthetic robot policy module:factory; omitted means mapping only")
    parser.add_argument("--instruction", help="Optional raw instruction override for the synthetic track")
    parser.add_argument("--authored-persona", choices=("A", "B"), default="A",
                        help="V2D contact fixture case, separate from dataset-derived persona")
    parser.add_argument("--staging-root", type=Path, default=os.environ.get("PRB_DATA_ROOT"),
                        help="Dataset root containing data/; defaults to PRB_DATA_ROOT, then this checkout")
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--profile-handoff", type=Path)
    parser.add_argument("--contract", type=Path, help="V2D sign task contract")
    parser.add_argument("--source-persona-criteria", type=Path, help="Frozen dataset-persona criterion document")
    parser.add_argument("--prepared-scene", type=Path, help="Exact source-specific ARCTIC prepared scene/candidate directory")
    parser.add_argument("--controls-manifest", type=Path, help="Existing passing physical positive/negative control evidence")
    parser.add_argument("--runtime-files-manifest", type=Path, help="Native ARCTIC runtime bootstrap file inventory")
    parser.add_argument("--embodiment", choices=("fixture", "g1"), default="g1")
    parser.add_argument("--implementation", choices=("current", "b05"), default="current")
    parser.add_argument("--render", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--mapper-timeout", type=float, default=180)
    parser.add_argument("--codex-binary")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--max-mapper-launches", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1200, help="Synthetic policy physics-step limit")
    parser.add_argument("--cameras", default="/World/Cameras/Overview")
    parser.add_argument("--camera-resolution", default="640x400")
    return parser


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def code_identity():
    try:
        return {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "working_tree_dirty": bool(subprocess.check_output(
                    ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=ROOT))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "working_tree_dirty": None}


def dispatch(args):
    if args.subtask == "v2d":
        from .v2d_run import run
        from .v2d_backend import environment
        with environment(args):
            return run(args)
    else:
        from .synthetic_run import run
    return run(args)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seed is not None:
        parser.error("--seed is not wired to either runtime reset; omit it rather than report a fictitious seeded trial")
    if args.subtask == "v2d" and args.clip_id is None:
        parser.error("--subtask v2d requires --clip-id")
    if args.subtask == "task100" and args.clip_id is not None:
        parser.error("--clip-id belongs to --subtask v2d; --task selects a synthetic task")
    if args.evidence and args.profile:
        parser.error("Choose --evidence for memory inference or --profile for explicit preferences")
    if (not math.isfinite(args.timeout) or not math.isfinite(args.mapper_timeout)
            or args.timeout <= 0 or args.mapper_timeout <= 0 or args.steps <= 0 or args.max_mapper_launches <= 0):
        parser.error("Timeouts, steps, and mapper launch limit must be positive")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.output = (args.output or ROOT / "outputs/persona_bridge_runs" / (stamp + "-" + uuid.uuid4().hex[:8])).expanduser().resolve()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output must be a fresh or empty directory; previous evidence is preserved: " + str(args.output))
    for name in ("evidence", "profile", "runtime_root", "staging_root", "profile_handoff", "contract", "source_persona_criteria", "cache_dir", "prepared_scene", "controls_manifest", "runtime_files_manifest"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.expanduser().resolve())
    identity = code_identity()
    try:
        report = dispatch(args)
        if not isinstance(report, dict):
            raise ValueError("Track adapter must return a result dictionary")
        for field in OUTCOME_FIELDS:
            value = report.setdefault(field, None)
            if value is not None and type(value) is not bool:
                raise ValueError(field + " must be true, false, or null")
    except Exception as exc:
        report = {"status": "BLOCKED", "execution_status": "ERROR",
                  "reason": str(exc), "error_type": type(exc).__name__,
                  **{field: None for field in OUTCOME_FIELDS}, "valid_executions": 0}
    report.setdefault("schema_version", "1.0")
    report.setdefault("subtask", args.subtask)
    report.setdefault("task_id", args.task if args.subtask == "task100" else None)
    report.setdefault("clip_id", args.clip_id)
    report.setdefault("code", identity)
    report.setdefault("metrics", {})
    report.setdefault("evidence", {})
    report["output_dir"] = str(args.output)
    write_json(args.output / "run.json", report)
    write_json(args.output / "metrics.json", {
        "schema_version": report["schema_version"], "subtask": args.subtask,
        "status": report.get("status"), "execution_status": report.get("execution_status"),
        **{field: report[field] for field in OUTCOME_FIELDS},
        "valid_executions": report.get("valid_executions", 0),
        "metrics": report["metrics"], "evidence": report["evidence"],
    })
    print(json.dumps({"status": report.get("status"), "execution_status": report.get("execution_status"),
                      **{field: report[field] for field in OUTCOME_FIELDS},
                      "run": str(args.output / "run.json"), "metrics": str(args.output / "metrics.json")}, indent=2))
    return 1 if report.get("status") in ("BLOCKED", "ERROR", "ABORTED") else 0


if __name__ == "__main__":
    sys.exit(main())
