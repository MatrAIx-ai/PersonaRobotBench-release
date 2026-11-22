#!/usr/bin/env python3
"""Versioned offline analysis of an immutable V2D action/evidence archive.

No inference, simulator or source-data lookup is performed. A compatible checker
reads the saved measurements, not just the commanded actions. Unsupported evidence
is NOT_EVALUABLE. Use a fresh --out for each criterion/analysis revision.

Custom checker contract: module:function(materialized_run: Path, manifest: dict,
options: dict) -> dict. Return status and separate task_success,
persona_constraint_success, persona_success (bool or None). options['criteria']
is an optional explicitly supplied JSON object. Plugins are trusted local code.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import platform
import sys
import tempfile

from v2d_action_archive import load_archive

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "v2d.offline_archive_analysis.v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def not_evaluable(reason):
    return dict(status="NOT_EVALUABLE", reason=reason, task_success=None,
                persona_constraint_success=None, persona_success=None)


def static_gesture(run, manifest, options):
    """Recompute task and frozen support-persona predicates from measured poses.

    This adapter matches the existing native G1 gesture runner's whole-episode
    feature window. It applies only to that fixture, not arbitrary sign episodes.
    """
    from v2d_g1_gesture_acceptance import evaluate_directory, VERSION
    import v2d_persona_contract as persona

    evidence = run / "native/run/job/evidence"
    if not (evidence / "verification.json").is_file():
        return not_evaluable("This adapter requires native G1 gesture verification and measured trace")
    verification = json.loads((evidence / "verification.json").read_text())
    if verification.get("scope") != "FIXED_BASE_ZERO_GRAVITY_G1_DUAL_SHARPA_JOINT_ACTIONS":
        return not_evaluable("Unsupported embodiment/measurement contract for static-gesture adapter")
    if verification.get("clip") != manifest["clip_id"]:
        raise ValueError("Archived verification clip does not match archive binding")
    try:
        task = evaluate_directory(evidence)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        return not_evaluable(str(exc))
    task_ok = task["aligned_task_success"]
    if task_ok is None:
        return dict(not_evaluable("Task measurement is unsupported or incomplete"), task=task)
    criterion_path = run / "native/persona/criteria.private.json"
    criteria = options.get("criteria")
    if criteria is None and criterion_path.is_file():
        criteria = json.loads(criterion_path.read_text())
    result = dict(status="EVALUATED", checker_version=VERSION, task_success=task_ok,
                  persona_constraint_success=None, persona_success=None, task=task,
                  physics_scope=verification["scope"],
                  persona_scope="Independent same-user support consistency, not identity recognition")
    if criteria is None:
        result["persona_reason"] = "No archived or explicitly supplied source-persona criterion"
        return result
    if criteria.get("schema") != "v2d_persona_criteria.v2":
        raise ValueError("Unsupported persona criterion schema")
    original = json.loads(criterion_path.read_text()) if criterion_path.is_file() else None
    if original and criteria.get("binding") != original.get("binding"):
        raise ValueError("New criteria must retain this sample's original source-user binding")
    # Native v2d_g1_gesture_run uses NEUTRAL_RESULT.ready_s=0.0, saved in criteria.
    start = criteria.get("neutral", {}).get("start_s")
    if start != 0.0:
        result["persona_reason"] = "No compatible frozen whole-episode feature window"
        return result
    measured = persona.score(criteria, evidence, {"metrics": {"ready_s": start}}, task_ok)
    checks = measured.get("checks", [])
    known = bool(checks) and all(c.get("status") in ("PASS", "FAIL") for c in checks)
    constraint = all(c["status"] == "PASS" for c in checks) if known else None
    result.update(persona=measured, persona_constraint_success=constraint,
                  persona_success=(bool(task_ok and constraint) if constraint is not None else None))
    return result


def _source_hashes(checker):
    paths = {Path(__file__).resolve()}
    source = inspect.getsourcefile(checker)
    if source:
        paths.add(Path(source).resolve())
    # Capture the repo-local dependency versions actually loaded for the analysis.
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name:
            path = Path(name).resolve()
            if path.is_relative_to(ROOT) and path.suffix == ".py":
                paths.add(path)
    return {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): sha(p.read_bytes())
            for p in sorted(paths) if p.is_file()}


def analyze(archive_path, out, checker_name="static-gesture", criteria_path=None):
    archive_path, out = Path(archive_path).resolve(), Path(out).resolve()
    if out == archive_path or out.is_relative_to(archive_path):
        raise ValueError("Analysis must be outside the immutable attempt archive")
    if out.exists():
        raise FileExistsError("Use a fresh analysis directory; prior analyses are immutable")
    archive = load_archive(archive_path)
    options, criterion_bytes = {}, None
    if criteria_path:
        criterion_bytes = Path(criteria_path).read_bytes()
        options["criteria"] = json.loads(criterion_bytes)
    if checker_name == "static-gesture":
        checker = static_gesture
    else:
        module, separator, function = checker_name.partition(":")
        if not separator:
            raise ValueError("Checker must be static-gesture or module:function")
        checker = getattr(importlib.import_module(module), function)
        if not callable(checker):
            raise ValueError("Checker must be callable")
    manifest = archive.manifest
    if type(manifest.get("valid_executions")) is not int or manifest.get("valid_executions") != 1 or manifest.get("execution_status") != "EXECUTED":
        scored = not_evaluable("No valid executed trial; partial actions remain available for analysis")
    else:
        with tempfile.TemporaryDirectory(prefix="prb-v2d-rescore-") as temporary:
            run = Path(temporary)
            for name in archive.files:
                path = run / name
                if not path.resolve().is_relative_to(run):
                    raise ValueError("Archive source path escapes materialized run")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read_bytes(name, decoded=False))
            try:
                scored = checker(run, manifest, options)
            except (FileNotFoundError, KeyError) as exc:
                scored = not_evaluable("Required saved measurement/configuration missing: " + str(exc))
            # Replace transient extraction paths with stable archive-relative references.
            scored = json.loads(json.dumps(scored, allow_nan=False).replace(str(run), "archive-source:"))
    if not isinstance(scored, dict) or scored.get("status") not in {"EVALUATED", "NOT_EVALUABLE"}:
        raise ValueError("Checker must return an explicit EVALUATED or NOT_EVALUABLE status")
    for key in ("task_success", "persona_constraint_success", "persona_success"):
        if scored.get(key) is not None and type(scored[key]) is not bool:
            raise ValueError(key + " must be boolean or null")
        if scored["status"] == "NOT_EVALUABLE" and scored.get(key) is not None:
            raise ValueError("NOT_EVALUABLE must not report task/persona outcomes")
    if scored.get("persona_success") is True and not (
            scored.get("task_success") is True and scored.get("persona_constraint_success") is True):
        raise ValueError("Persona success requires both task and persona constraint success")
    result = dict(schema=SCHEMA, created_utc=datetime.now(timezone.utc).isoformat(),
                  archive_path=str(archive_path),
                  archive_manifest_sha256=sha((archive_path / "manifest.json").read_bytes()),
                  api_id=manifest["api_id"], clip_id=manifest["clip_id"],
                  provider=manifest["provider"], checker=checker_name,
                  checker_source_sha256=_source_hashes(checker), python=platform.python_version(),
                  original_outcomes={k: manifest.get(k) for k in (
                      "task_success", "persona_success", "physical_quality", "valid_executions")},
                  criteria_override_sha256=sha(criterion_bytes) if criterion_bytes else None,
                  new_model_calls=0, new_simulator_runs=0, result=scored)
    raw = (json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    out.mkdir(parents=True, exist_ok=False)
    if criterion_bytes is not None:
        (out / "criteria.json").write_bytes(criterion_bytes)
    (out / "analysis.json").write_bytes(raw)
    (out / "analysis.sha256").write_text(sha(raw) + "  analysis.json\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checker", default="static-gesture")
    parser.add_argument("--criteria", type=Path, help="Explicit alternate criterion JSON; stored as a new analysis")
    args = parser.parse_args()
    result = analyze(args.archive, args.out, args.checker, args.criteria)
    print(json.dumps({k: result[k] for k in ("clip_id", "checker", "new_model_calls", "new_simulator_runs")} |
                     {"analysis": str(args.out / "analysis.json"), "status": result["result"]["status"]}, indent=2))


if __name__ == "__main__":
    main()
