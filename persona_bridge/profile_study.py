"""Frozen Task 1 profile/memory inference studies, without robot executions.

General MatrAIx attributes provide context; synthetic desk preferences are authored
independently. Public evidence and private scoring targets are stored separately.
This is a Task 1 research slice, not 1,000 users evaluated on all 100 tasks.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import itertools
import math
import os
import json
from pathlib import Path
import random
import sys
import time
import uuid

from .memory import DEFAULT_INSTRUCTION, PREFERENCE_VALUES, infer_preferences, validate_user_evidence
from .memory_pipeline import ROOT, build_legacy_handoff, file_hash, json_hash, read_json

VERSION = "profile-study/task1/1.0"
CONDITIONS = ("correct_history", "no_history", "wrong_user_history", "irrelevant_context",
              "current_override", "conflicting_history")
TASK_SOURCES = ("tasks/shared_desk/config/task.json", "tasks/shared_desk/config/personas.json",
                "tasks/shared_desk/task_logic.py")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    os.replace(temporary, path)


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def _native_preferences():
    from .catalog import case_preferences, load_task
    task = load_task(1)
    return {case: case_preferences(task.cases[case]) for case in ("A", "B")}


def _memories(user_id, preferences, variant):
    mouse, notebook = preferences["mouse_side"], preferences["notebook_side"]
    opposite = "right" if mouse == "left" else "left"
    mouse_text = [f"I moved the mouse from the {opposite} side of the keyboard to the {mouse} side.",
                  f"I placed the mouse on the {mouse} side of the keyboard.",
                  f"During desk setup I corrected the mouse to the {mouse} side of the keyboard."][variant % 3]
    notebook_text = [f"I moved the notebook to the {notebook} side of the keyboard.",
                     f"I put the notebook on the {notebook} side of the keyboard.",
                     "I corrected the notebook position during desk setup."][variant % 3]
    mug_text = ("I moved the mug away from electronics." if preferences["mug_placement"] == "away_from_electronics"
                else "I moved the mug to the upper right corner of the desk.")
    data = [("mouse", mouse_text, "Please keep it there."),
            ("notebook", notebook_text, f"Keep my notebook on the {notebook} side of the keyboard."),
            ("mug", mug_text, "Please keep that placement.")]
    memories = []
    for number, (key, event, feedback) in enumerate(data):
        memories.append({"evidence_id": "m-" + key, "user_id": user_id, "task_scope": "shared_desk",
                         "event_time": f"2026-01-{number + 3:02d}", "event": event,
                         "user_feedback": feedback, "source_kind": "synthetic_generated",
                         "source_ref": VERSION + "; authored synthetic historical event and date"})
    memories.append({"evidence_id": "m-background", "user_id": user_id, "task_scope": "other",
                     "event_time": "2026-01-06", "event": "I grouped recipes by their main ingredient.",
                     "user_feedback": "Please keep that grouping.", "source_kind": "synthetic_generated",
                     "source_ref": VERSION + "; authored synthetic distractor"})
    return memories


def _override(preferences):
    mug = ("Keep the mug away from electronics." if preferences["mug_placement"] == "away_from_electronics"
           else "Put the mug in the upper right corner of the desk.")
    return (DEFAULT_INSTRUCTION + f" Put the mouse on the {preferences['mouse_side']} side of the keyboard. "
            f"Put the notebook on the {preferences['notebook_side']} side of the keyboard. " + mug)


def build_study(cohort_path, output_dir, seed=20261101):
    """Freeze six public evidence conditions and independently authored targets."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    cohort_path, out = Path(cohort_path), Path(output_dir)
    cohort = read_json(cohort_path)
    users = cohort.get("users")
    if not isinstance(users, list) or len(users) < 2:
        raise ValueError("A study needs at least two synthetic users")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Study output must be empty; frozen studies are never overwritten")
    validated, seen = [], set()
    for user in users:
        evidence = validate_user_evidence(user["evidence"])
        if not evidence["synthetic"] or evidence["user_id"] in seen:
            raise ValueError("Study users must be unique and explicitly synthetic")
        if user.get("user_id") != evidence["user_id"]:
            raise ValueError("Cohort and evidence user identifiers differ")
        if any(fact["key"] in PREFERENCE_VALUES for fact in evidence["profile"]):
            raise ValueError("General cohort profiles must not already contain Task 1 target fields")
        seen.add(evidence["user_id"])
        validated.append(evidence)
    rng = random.Random(seed)
    # Consecutive user pairs are balanced, with a seeded within-pair assignment.
    # No profile value participates in assignment or history authoring.
    cases = []
    for _ in range((len(users) + 1) // 2):
        pair = ["A", "B"]
        rng.shuffle(pair)
        cases.extend(pair)
    cases = cases[:len(users)]
    preferences = _native_preferences()
    public, private = [], []
    for index, original in enumerate(validated):
        user_id = original["user_id"]
        case = cases[index]
        other_case = "B" if case == "A" else "A"
        target = preferences[case]
        variant = (index // 2) % 3
        for condition in CONDITIONS:
            evidence = deepcopy(original)
            for fact in evidence["profile"]:
                fact["source_ref"] = f"cohort-row:{index}; field:{fact['key']}"
            evidence["history_mode"] = "ordered"
            evidence["memories"] = _memories(user_id, target, variant)
            supported = deepcopy(target)
            expected = deepcopy(target)
            expected_case, instruction = case, DEFAULT_INSTRUCTION
            intervention = {"condition": condition}
            if condition == "no_history":
                evidence["memories"] = [evidence["memories"][-1]]
                supported = {}
            elif condition == "wrong_user_history":
                donor = next(i for i, donor_case in enumerate(cases) if donor_case != case)
                evidence["memories"] = _memories(validated[donor]["user_id"], preferences[other_case], (donor // 2) % 3)
                for memory in evidence["memories"]:
                    memory["user_id"] = user_id
                supported = deepcopy(preferences[other_case])
                intervention.update(donor_user_id=validated[donor]["user_id"],
                                    identity_rebound_for_counterfactual=True,
                                    purpose="diagnostic corrupted-history intervention, not a correct user request")
            elif condition == "irrelevant_context":
                evidence["profile"].extend([
                    {"evidence_id": "p-study-astronomy", "key": "study.background_astronomy",
                     "value": "I enjoy reading about distant galaxies.", "source_kind": "authored_synthetic",
                     "source_ref": VERSION + "; irrelevant context intervention"},
                    {"evidence_id": "p-study-stamps", "key": "study.background_stamps",
                     "value": "I keep a catalogue of commemorative stamps.", "source_kind": "authored_synthetic",
                     "source_ref": VERSION + "; irrelevant context intervention"}])
            elif condition == "current_override":
                supported = deepcopy(preferences[other_case])
                expected, expected_case = deepcopy(supported), other_case
                instruction = _override(supported)
            elif condition == "conflicting_history":
                conflict = deepcopy(evidence["memories"][0])
                conflict.update(evidence_id="m-mouse-conflict",
                                event=f"Keep my mouse on the {preferences[other_case]['mouse_side']} side of the keyboard.",
                                user_feedback="Please keep it there.")
                evidence["memories"].append(conflict)
                evidence["history_mode"] = "support_set"
                supported.pop("mouse_side")
            evidence = validate_user_evidence(evidence)
            query_id = f"q{index:06d}-{condition}"
            public.append({"query_id": query_id, "user_index": index, "condition": condition,
                           "task_id": 1, "instruction": instruction, "evidence": evidence})
            private.append({"query_id": query_id, "user_id": user_id, "intended_case": expected_case,
                            "expected_preferences": expected, "supported_preferences": supported,
                            "expected_clarification": len(supported) < 3,
                            "preference_origin": "independently_authored_synthetic_not_MatrAIx_native",
                            "template_variant": variant,
                            "intervention": intervention})
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "public/queries.jsonl", public)
    _write_jsonl(out / "private/contracts.jsonl", private)
    manifest = {"schema_version": "1.0", "protocol": VERSION, "task_ids": [1],
                "scope": "Task1_profile_memory_inference_slice_not_100_task_user_evaluation",
                "users": len(users), "queries": len(public), "conditions": list(CONDITIONS), "seed": seed,
                "case_assignment": "balanced_seeded_within_user_pairs_independent_of_profile_values",
                "case_counts": dict(Counter(cases)), "source_cohort_sha256": file_hash(cohort_path),
                "cohort_generation": cohort.get("generation", {}),
                "task_source_sha256": {path: file_hash(ROOT / path) for path in TASK_SOURCES},
                "files": {"public/queries.jsonl": file_hash(out / "public/queries.jsonl"),
                          "private/contracts.jsonl": file_hash(out / "private/contracts.jsonl")},
                "new_robot_policy_executions": 0, "new_simulator_runs": 0,
                "license_note": "Derived evidence retains source cohort usage terms; do not redistribute licensed source rows without permission."}
    write_json(out / "manifest.json", manifest)
    return manifest


def _load_study(path):
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    if manifest.get("protocol") != VERSION or manifest.get("task_ids") != [1]:
        raise ValueError("Unsupported study protocol")
    if set(manifest.get("files", {})) != {"public/queries.jsonl", "private/contracts.jsonl"}:
        raise ValueError("Study requires the frozen public and private files")
    for relative, digest in manifest["files"].items():
        if file_hash(path / relative) != digest:
            raise ValueError("Frozen study content changed: " + relative)
    if manifest.get("task_source_sha256") != {p: file_hash(ROOT / p) for p in TASK_SOURCES}:
        raise ValueError("Frozen native Task 1 sources changed")
    return manifest


def _oracle_inference(query, contract):
    """Privileged evidence reader, not an autonomous policy or a learned mapper."""
    prefs = contract["supported_preferences"]
    def resolver(request):
        refs = {"mouse_side": "m-mouse", "notebook_side": "m-notebook", "mug_placement": "m-mug"}
        return {"retrieved_memory_ids": request["retrieved_memory_ids"],
                "constraints": [{"key": key, "value": value,
                                 "evidence_ids": ["current-instruction" if query["condition"] == "current_override" else refs[key]],
                                 "confidence": "high"} for key, value in prefs.items()],
                "unknowns": [key for key in PREFERENCE_VALUES if key not in prefs],
                "needs_clarification": len(prefs) < 3, "question": None}
    result = infer_preferences(query["evidence"], task_instruction=query["instruction"], resolver=resolver)
    result["method"] = "privileged_authored_evidence_oracle"
    return result


def score_inference(inference, contract):
    """Separate recovery of intended preferences from authored evidence support."""
    if inference.get("user_id") != contract["user_id"]:
        raise ValueError("Prediction and intended user differ")
    resolved = inference["resolved_preferences"]
    target, supported = contract["expected_preferences"], contract["supported_preferences"]
    correct = sum(resolved.get(key) == value for key, value in target.items())
    clarify = inference["status"] == "needs_clarification"
    unsupported = [key for key, value in resolved.items() if supported.get(key) != value]
    return {"intended_correct_slots": correct, "intended_total_slots": 3,
            "full_intended_persona_recovered": inference["status"] == "ready" and resolved == target,
            "authored_evidence_behavior_correct": resolved == supported and clarify == contract["expected_clarification"],
            "unsupported_resolved_slots": len(unsupported), "unsupported_keys": unsupported,
            "clarification_requested": clarify, "clarification_expected": contract["expected_clarification"],
            "clarification_correct": clarify == contract["expected_clarification"],
            "answered": inference["status"] == "ready"}


def _available_ram_gib():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024**2
    except (OSError, ValueError):
        pass
    return None


def implementation_hashes():
    """Freeze the actual mapper/scorer/handoff implementation used by a run."""
    paths = ("persona_bridge/memory.py", "persona_bridge/memory_astra.py",
             "persona_bridge/memory_pipeline.py", "persona_bridge/catalog.py",
             "persona_bridge/instructions.py", "persona_bridge/profiles.py")
    hashes = {relative: file_hash(ROOT / relative) for relative in paths}
    # __file__ identifies the loaded implementation, including test copies.
    hashes["persona_bridge/profile_study.py"] = file_hash(Path(__file__))
    return hashes


def _archive_failed_record(path, output_dir):
    """Retain the exact failed record before any explicit retry can replace it."""
    directory = Path(output_dir) / "attempt_history"
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / (path.stem + "." + uuid.uuid4().hex + ".json")
    data = path.read_bytes()
    # Exclusive creation avoids overwriting even in the unlikely UUID collision.
    with archive.open("xb") as stream:
        stream.write(data)
    return archive.relative_to(output_dir).as_posix()


def _launch_ledger_summary(resolver):
    """Report the durable namespace ledger separately from selected receipts.

    Its scope includes failed launches and other selections sharing this cache;
    it is a CLI launch count, not an independently observed API-attempt count.
    """
    directory, namespace = getattr(resolver, "cache_dir", None), getattr(resolver, "namespace", None)
    if directory is None or not isinstance(namespace, str):
        return {"status": "not_available", "cli_launch_attempts_all_time": None}
    path = Path(directory) / (namespace + ".launches.json")
    if not path.exists():
        return {"status": "not_available", "namespace": namespace,
                "cli_launch_attempts_all_time": None}
    try:
        data = path.read_bytes()
        ledger = json.loads(data)
        if ledger.get("namespace") != namespace or not isinstance(ledger.get("attempts"), list):
            raise ValueError("Launch ledger namespace or attempts are invalid")
        return {"status": "available", "namespace": namespace,
                "cli_launch_attempts_all_time": len(ledger["attempts"]),
                "ledger_sha256": hashlib.sha256(data).hexdigest(),
                "scope": "all launches in this cache/model/effort namespace, including failures and other selections",
                "underlying_api_attempts": "unverified"}
    except (OSError, ValueError, TypeError, AttributeError) as error:
        return {"status": "invalid", "namespace": namespace,
                "cli_launch_attempts_all_time": None, "error": str(error)}


def _report(manifest, config, planned, records, stopped_reason=None, invocation_receipts=None, launch_ledger=None):
    by_condition = {}
    for condition, count in planned.items():
        rows = [r for r in records if r["condition"] == condition]
        done = [r for r in rows if r["status"] == "completed"]
        scores = [r["score"] for r in done]
        by_condition[condition] = {"selected_queries": count, "completed_queries": len(done),
            "error_queries": sum(r["status"] == "error" for r in rows), "pending_queries": count - len(rows),
            "full_intended_personas_recovered": sum(s["full_intended_persona_recovered"] for s in scores),
            "full_target_recovery_rate_all_selected": sum(s["full_intended_persona_recovered"] for s in scores) / count,
            "intended_slot_accuracy_all_selected": sum(s["intended_correct_slots"] for s in scores) / (3 * count),
            "authored_evidence_behavior_accuracy_completed": (sum(s["authored_evidence_behavior_correct"] for s in scores) / len(done)) if done else None,
            "unsupported_resolved_slots": sum(s["unsupported_resolved_slots"] for s in scores),
            "clarification_requests": sum(s["clarification_requested"] for s in scores),
            "clarification_expected": sum(s["clarification_expected"] for s in scores),
            "clarification_accuracy_completed": sum(s["clarification_correct"] for s in scores) / len(done) if done else None}
    receipts = [receipt for r in records for receipt in r.get("mapper_receipts", [])]
    current = invocation_receipts or []
    return {"schema_version": "1.0", "protocol": VERSION, "scope": manifest["scope"],
            "backend": config["backend"], "study_users": manifest["users"],
            "selected_users": config["selected_user_count"], "users_with_records": len({r["user_id"] for r in records}),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(), "selected_queries": sum(planned.values()),
            "completed_queries": sum(r["status"] == "completed" for r in records),
            "error_queries": sum(r["status"] == "error" for r in records),
            "pending_queries": sum(planned.values()) - len(records), "conditions": by_condition,
            "stopped_reason": stopped_reason, "mapper_cli_launches_this_run": sum(r.get("launches", 0) for r in current),
            "mapper_cache_hits_this_run": sum(bool(r.get("cache_hit")) for r in current),
            "mapper_cli_launches_in_selected_records": sum(r.get("launches", 0) for r in receipts),
            "mapper_durable_launch_ledger": launch_ledger or {"status": "not_available", "cli_launch_attempts_all_time": None},
            "new_robot_policy_executions": 0, "new_simulator_runs": 0,
            "fresh_end_to_end_robot_result": "NOT_EVALUATED",
            "interpretation": "Preference inference and instruction handoff only. Wrong-user history is a corrupted-input diagnostic. Recovery rates include all selected queries; pending/errors remain visible. Do not multiply these rates by historical execution rates."}


def evaluate_study(study_dir, output_dir, *, backend="rules", conditions=None, offset=0, limit=None,
                   resolver=None, model="gpt-6-astra", effort="medium", cache_dir=None,
                   max_mapper_launches=1, timeout=180, min_available_ram_gib=2.0, retry_errors=False,
                   stratified_limit=None, selection_seed=20261101):
    """Evaluate selected queries sequentially and resume completed records safely."""
    if backend not in ("rules", "no_personalization", "oracle", "astra"):
        raise ValueError("Unsupported backend")
    if type(offset) is not int or offset < 0 or (limit is not None and (type(limit) is not int or limit < 1)):
        raise ValueError("offset must be nonnegative and limit must be positive")
    conditions = tuple(CONDITIONS if conditions is None else conditions)
    if not conditions or len(set(conditions)) != len(conditions) or set(conditions) - set(CONDITIONS):
        raise ValueError("Select unique, supported conditions")
    if type(min_available_ram_gib) not in (int, float) or not math.isfinite(min_available_ram_gib) or min_available_ram_gib < 0:
        raise ValueError("RAM admission threshold must be nonnegative")
    study_dir, out = Path(study_dir), Path(output_dir)
    manifest = _load_study(study_dir)
    selected = []
    with (study_dir / "public/queries.jsonl").open() as public, (study_dir / "private/contracts.jsonl").open() as private:
        eligible = 0
        for qline, cline in itertools.zip_longest(public, private):
            if qline is None or cline is None:
                raise ValueError("Public queries and private contracts differ in length")
            query = json.loads(qline)
            if query["condition"] not in conditions:
                continue
            if eligible >= offset and (limit is None or len(selected) < limit):
                selected.append((query, cline))
            eligible += 1
    if not selected:
        raise ValueError("Selection contains no queries")
    selection = {"conditions": list(conditions), "offset": offset, "limit": limit}
    if stratified_limit is not None:
        if conditions != ("correct_history",) or offset or limit is not None:
            raise ValueError("Stratification requires correct_history only, offset 0, and no ordinary limit")
        if type(stratified_limit) is not int or stratified_limit < 2 or stratified_limit % 2:
            raise ValueError("stratified_limit must be a positive even number")
        if type(selection_seed) is not int:
            raise ValueError("selection_seed must be an integer")
        bins = {(case, variant): [] for case in ("A", "B") for variant in range(3)}
        for pair in selected:
            target = json.loads(pair[1])
            bins[(target["intended_case"], target["template_variant"])].append(pair)
        picked, strata = [], {}
        randomizer = random.Random(selection_seed)
        for (case, variant), rows in bins.items():
            per_case = stratified_limit // 2
            quota = per_case // 3 + (variant < per_case % 3)
            if len(rows) < quota:
                raise ValueError("Insufficient users for requested case/template stratum")
            picked.extend(randomizer.sample(rows, quota))
            strata[f"{case}/template{variant}"] = quota
        selected = sorted(picked, key=lambda row: row[0]["query_id"])
        selection.update(method="seeded_sample_without_replacement_by_authored_case_and_template",
                         stratified_limit=stratified_limit, selection_seed=selection_seed, strata=strata,
                         population_note="Benchmark strata, not a population-representative human sample")
    selection["query_ids"] = [q["query_id"] for q, _ in selected]
    selection["user_ids"] = list(dict.fromkeys(q["evidence"]["user_id"] for q, _ in selected))
    selection["selected_ids_sha256"] = json_hash(selection["query_ids"])
    config = {"protocol": VERSION, "study_manifest_sha256": json_hash(manifest), "selection_sha256": json_hash(selection), "backend": backend,
              "model": model if backend == "astra" else None, "effort": effort if backend == "astra" else None,
              "selected_user_count": len(selection["user_ids"]),
              "implementation_sha256": implementation_hashes()}
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".evaluation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another evaluator already owns this output directory") from error
        if (out / "run_config.json").exists() and read_json(out / "run_config.json") != config:
            raise ValueError("Output belongs to a different frozen study, backend, selection, or implementation; use a fresh output directory")
        write_json(out / "run_config.json", config)
        write_json(out / "selection.json", selection)
        if backend == "astra" and resolver is None:
            from .memory_astra import AstraMemoryResolver
            resolver = AstraMemoryResolver(model=model, reasoning_effort=effort, cache_dir=cache_dir,
                                           max_launches=max_mapper_launches, timeout_s=timeout)
        planned = Counter(q["condition"] for q, _ in selected)
        records, stopped, invocation_receipts = [], None, []
        consecutive_backend_errors = 0
        for query, contract_line in selected:
            record_path = out / "records" / (query["query_id"] + ".json")
            fingerprint = json_hash({"config": config, "query": query})
            retry_archive = None
            if record_path.exists():
                previous = read_json(record_path)
                if previous.get("fingerprint") != fingerprint:
                    raise ValueError("Existing result differs from the frozen query or evaluator")
                if previous["status"] == "completed" or not retry_errors:
                    records.append(previous)
                    continue
            if backend == "astra":
                available = _available_ram_gib()
                if available is not None and available < min_available_ram_gib:
                    stopped = "ram_admission_guard"
                    break
            if record_path.exists() and retry_errors:
                retry_archive = _archive_failed_record(record_path, out)
            before = len(getattr(resolver, "receipts", [])) if resolver else 0
            record = {"query_id": query["query_id"], "user_id": query["evidence"]["user_id"],
                      "condition": query["condition"], "fingerprint": fingerprint}
            if retry_archive is not None:
                record["retry_of_archive"] = retry_archive
            started = time.monotonic()
            record["started_at_utc"] = datetime.now(timezone.utc).isoformat()
            running = _report(manifest, config, planned, records, None, invocation_receipts, _launch_ledger_summary(resolver))
            running["active_query"] = {"query_id": query["query_id"], "user_id": record["user_id"],
                "condition": query["condition"], "started_at_utc": record["started_at_utc"],
                "timeout_s": timeout if backend == "astra" else None, "phase": "preference_inference"}
            write_json(out / "progress.json", running)
            try:
                if backend == "oracle":
                    inference = _oracle_inference(query, json.loads(contract_line))
                else:
                    evidence = query["evidence"]
                    if backend == "no_personalization":
                        evidence = {**deepcopy(evidence), "profile": [], "memories": []}
                    inference = infer_preferences(evidence, task_instruction=query["instruction"],
                                                  resolver=resolver if backend == "astra" else None)
                # Private contract values do not enter the non-oracle resolver.
                contract = json.loads(contract_line)
                if contract["query_id"] != query["query_id"]:
                    raise ValueError("Private contract query identifier differs")
                record.update(status="completed", inference=inference, score=score_inference(inference, contract),
                              handoff=build_legacy_handoff(inference))
                consecutive_backend_errors = 0
            except (OSError, ValueError, RuntimeError) as error:
                record.update(status="error", error_type=type(error).__name__,
                              error_kind=getattr(error, "kind", None), error=str(error))
                if backend == "astra":
                    consecutive_backend_errors += 1
                    text = str(error).casefold()
                    if record["error_kind"] in ("launch_budget", "quota_exhausted", "invalid_cache"):
                        stopped = record["error_kind"]
                    elif any(mark in text for mark in ("usage limit", "quota", "insufficient credit", "rate limit resets")):
                        stopped = "provider_quota_or_limit"
                    elif any(mark in text for mark in ("unauthorized", "authentication", "not logged in", "invalid api key", "login required")):
                        stopped = "provider_authentication"
                    elif any(mark in text for mark in ("no available model", "no route", "routing failure", "model not found")):
                        stopped = "provider_routing"
                    elif consecutive_backend_errors >= 2:
                        stopped = "consecutive_backend_errors"
            record["elapsed_seconds"] = round(time.monotonic() - started, 6)
            record["mapper_receipts"] = deepcopy(getattr(resolver, "receipts", [])[before:]) if resolver else []
            invocation_receipts.extend(record["mapper_receipts"])
            write_json(record_path, record)
            records.append(record)
            report = _report(manifest, config, planned, records, stopped, invocation_receipts, _launch_ledger_summary(resolver))
            write_json(out / "progress.json", report)
            if stopped:
                break
        report = _report(manifest, config, planned, records, stopped, invocation_receipts, _launch_ledger_summary(resolver))
        report["selected_user_count"] = len({q["evidence"]["user_id"] for q, _ in selected})
        report["selection"] = {key: value for key, value in selection.items() if key not in ("query_ids", "user_ids")}
        write_json(out / "report.json", report)
        write_json(out / "progress.json", report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--cohort", required=True)
    build.add_argument("--output-dir", required=True)
    build.add_argument("--seed", type=int, default=20261101)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--study", required=True)
    evaluate.add_argument("--output-dir", required=True)
    evaluate.add_argument("--backend", choices=("rules", "no_personalization", "oracle", "astra"), default="rules")
    evaluate.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    evaluate.add_argument("--offset", type=int, default=0)
    evaluate.add_argument("--limit", type=int)
    evaluate.add_argument("--model", default="gpt-6-astra")
    evaluate.add_argument("--effort", choices=("low", "medium", "high"), default="medium")
    evaluate.add_argument("--cache-dir")
    evaluate.add_argument("--max-mapper-launches", type=int, default=1)
    evaluate.add_argument("--timeout", type=float, default=180)
    evaluate.add_argument("--min-available-ram-gib", type=float, default=2.0)
    evaluate.add_argument("--retry-errors", action="store_true")
    evaluate.add_argument("--stratified-limit", type=int)
    evaluate.add_argument("--selection-seed", type=int, default=20261101)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "build":
            result = build_study(args.pop("cohort"), **args)
            result = {key: result[key] for key in ("protocol", "scope", "users", "queries", "conditions", "case_counts", "source_cohort_sha256")}
            result["output_dir"] = args["output_dir"]
        else:
            result = evaluate_study(args.pop("study"), **args)
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not result.get("error_queries") and not result.get("pending_queries") else 2


if __name__ == "__main__":
    raise SystemExit(main())
