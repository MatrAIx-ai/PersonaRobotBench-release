"""Freeze model-edited user evidence before running a separate persona mapper.

No robot policy or simulator is launched here. The reference editor is an
authored fixture for offline checks; it is never reported as model inference.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import json
import math
from pathlib import Path
import time

from .context_study import _load_study, _select, score_inference
from .memory import build_inference_request, infer_preferences
from .memory_pipeline import build_legacy_handoff, file_hash, json_hash, read_json
from .profile_editor import CONDITIONS, apply_edit, create_recipe, reference_response
from .study_analysis import bootstrap_mean, exact_mcnemar, benjamini_hochberg

VERSION = "model-edited-profile-study/1.0"
ALL_CONDITIONS = ("reference",) + tuple(CONDITIONS)
PLANNED_COMPARISONS = ("background_noise", "scoped_contradiction", "temporal_revision")
RETRYABLE_EDITOR_ERRORS = {"cli_failed", "network_error", "timeout", "provider_unavailable",
    "authentication", "rate_limit", "quota_exhausted", "launch_budget", "missing_credentials",
    "routing", "io_error", "http_error"}
REJECTED_EDITOR_OUTPUTS = {"invalid_response", "incomplete_response", "refusal", "tool_response",
    "response_mismatch", "incomplete_turn", "missing_response", "response_limit"}


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))


def implementation_hashes():
    root = Path(__file__).parent
    names = ("editor_study.py", "profile_editor.py", "profile_editor_model.py", "profile_editor_astra.py",
             "memory.py", "memory_astra.py", "memory_pipeline.py", "context_study.py",
             "study_analysis.py")
    return {name: file_hash(root / name) for name in names}


def _ram_guard(threshold):
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("RAM threshold must be finite and nonnegative")
    path = Path("/proc/meminfo")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 ** 2) >= threshold
    return True


def _lock(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    stream = (path / ".study.lock").open("a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise ValueError("Another process owns this study directory") from None
    return stream


def prepare(source_study, output_dir, *, selection_size=8, seed=20261105, conditions=ALL_CONDITIONS):
    """Select users before predictions; publish only editor-visible requests."""
    if type(seed) is not int:
        raise ValueError("Seed must be an integer")
    conditions = tuple(conditions)
    if not conditions or len(set(conditions)) != len(conditions) or set(conditions) - set(ALL_CONDITIONS):
        raise ValueError("Unknown or repeated condition")
    source_manifest, pairs = _load_study(source_study)
    selected, selection = _select(pairs, selection_size, seed, 0, 1, ("context_default",))
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Preparation output must be empty")
    requests, inputs = [], []
    for base, contract in selected:
        for condition in conditions:
            identifier = base["query_id"].rsplit("-", 1)[0] + "-editor-" + condition
            recipe = None if condition == "reference" else create_recipe(base, condition)
            inputs.append({"query_id": identifier, "condition": condition, "base_query": base,
                           "base_contract": contract, "recipe": recipe})
            if recipe is not None:
                requests.append({"query_id": identifier, "editor_request": recipe})
    _write_rows(out / "public/editor_requests.jsonl", requests)
    _write_rows(out / "private/inputs.jsonl", inputs)
    manifest = {"protocol": VERSION, "conditions": list(conditions), "selection": selection,
                "source_manifest_sha256": json_hash(source_manifest), "seed": seed,
                "planned_queries": len(inputs), "planned_editor_requests": len(requests),
                "users": len(selected), "implementation_sha256": implementation_hashes(),
                "selection_rule": "Frozen before editor or mapper outputs; retain every valid proposal",
                "planned_comparisons_vs_reference": list(PLANNED_COMPARISONS),
                "input_modality": "text", "new_robot_executions": 0,
                "files": {name: file_hash(out / name) for name in
                          ("public/editor_requests.jsonl", "private/inputs.jsonl")}}
    _write(out / "manifest.json", manifest)
    return manifest


def _load_prepared(study_dir):
    root = Path(study_dir)
    manifest = read_json(root / "manifest.json")
    if manifest.get("protocol") != VERSION or manifest["implementation_sha256"] != implementation_hashes():
        raise ValueError("Study protocol or frozen implementation changed; create a new study")
    expected = {"public/editor_requests.jsonl", "private/inputs.jsonl"}
    if set(manifest["files"]) != expected:
        raise ValueError("Unexpected prepared files")
    for name, digest in manifest["files"].items():
        if file_hash(root / name) != digest:
            raise ValueError("Prepared input changed: " + name)
    rows = _rows(root / "private/inputs.jsonl")
    if len(rows) != manifest["planned_queries"] or len({r["query_id"] for r in rows}) != len(rows):
        raise ValueError("Prepared query count or identities changed")
    return root, manifest, rows


def _identity(resolver, label):
    return {"label": label, "class": type(resolver).__name__ if resolver else None,
            "model": getattr(resolver, "model", None), "effort": getattr(resolver, "reasoning_effort", None),
            "namespace": getattr(resolver, "namespace", None)}


def _stop(error):
    kind = getattr(error, "kind", "")
    if kind in ("launch_budget", "quota_exhausted", "invalid_cache", "authentication", "routing", "rate_limit", "missing_credentials", "configuration"):
        return kind
    # Do not retain raw provider text in public progress or report artifacts.
    message = str(error).lower()
    if any(s in message for s in ("usage limit", "quota", "unauthorized", "authentication", "not logged in", "model not found")):
        return "provider_unavailable"
    return None


def generate(study_dir, *, editor=None, editor_label="authored_reference_fixture", min_available_ram_gib=2,
             retry_errors=False):
    """One proposal per request, no outcome-based selection or repair retries."""
    root, manifest, inputs = _load_prepared(study_dir)
    if (root / "frozen/manifest.json").exists():
        raise ValueError("Generation is closed after freezing")
    config = {"protocol": VERSION, "manifest_sha256": json_hash(manifest),
              "editor": _identity(editor, editor_label), "reference_fixture": editor is None}
    with _lock(root):
        path = root / "private/editor_config.json"
        if path.exists() and read_json(path) != config:
            raise ValueError("Editor configuration changed; prepare a separate study")
        _write(path, config)
        records, stopped, failures = [], None, 0
        for item in inputs:
            path = root / "private/generations" / (item["query_id"] + ".json")
            fingerprint = json_hash({"config": config, "input": item})
            if path.exists():
                record = read_json(path)
                if record.get("fingerprint") != fingerprint:
                    raise ValueError("Generation record fingerprint differs")
                if (record["status"] != "error" or not retry_errors or
                        record.get("error_kind") not in RETRYABLE_EDITOR_ERRORS):
                    records.append(record)
                    continue
                # Only unanswered transport/process attempts can be retried.
                # Completed or rejected proposals never receive resampling.
                archive = root / "private/generation_attempt_history" / (item["query_id"] + "-" + json_hash(record) + ".json")
                if archive.exists() and read_json(archive) != record:
                    raise ValueError("Archived transport attempt changed")
                _write(archive, record)
            if not _ram_guard(min_available_ram_gib):
                stopped = "ram_admission_guard"
                break
            record = {"query_id": item["query_id"], "condition": item["condition"],
                      "fingerprint": fingerprint, "editor_label": editor_label}
            before = len(getattr(editor, "receipts", [])) if editor else 0
            _write(root / "generation_progress.json", {"active_query": item["query_id"], "attempted": len(records),
                                                       "planned": len(inputs), "phase": "profile_editing"})
            try:
                if item["condition"] == "reference":
                    query, contract = deepcopy(item["base_query"]), deepcopy(item["base_contract"])
                    audit = {"reference_unchanged": True, "generation_kind": "no_edit"}
                else:
                    response = reference_response(item["recipe"]) if editor is None else editor(deepcopy(item["recipe"]))
                    record["editor_response"] = response
                    query, contract, audit = apply_edit(item["base_query"], item["base_contract"], response,
                                                        editor_model=editor_label if editor else "offline-reference")
                request = build_inference_request(query["evidence"], query["instruction"])
                record.update(status="accepted", query=query, contract=contract, audit=audit,
                              assembled_mapper_request=request, mapper_request_sha256=json_hash(request))
                failures = 0
            except (ValueError, OSError, RuntimeError) as error:
                # Invalid editor content is a generation rejection, never a mapper error.
                record.update(status="rejected" if "editor_response" in record or
                              getattr(error, "kind", None) in REJECTED_EDITOR_OUTPUTS else "error",
                              error_type=type(error).__name__, error_kind=getattr(error, "kind", None))
                if record["status"] == "rejected":
                    record["rejection_reason"] = str(error)[:500]
                failures += 1
                stopped = _stop(error)
                if not stopped and record["status"] == "error" and failures >= 2:
                    stopped = "consecutive_editor_errors"
            record["receipts"] = deepcopy(getattr(editor, "receipts", [])[before:]) if editor else []
            _write(path, record)
            records.append(record)
            if stopped:
                break
        counts = Counter(r["status"] for r in records)
        report = {"planned": len(inputs), "attempted": len(records), "pending": len(inputs) - len(records),
                  "accepted": counts["accepted"], "rejected": counts["rejected"], "errors": counts["error"],
                  "stopped_reason": stopped, "reference_fixture": editor is None,
                  "editor": config["editor"], "mapper_calls": 0, "new_robot_executions": 0}
        report["retained_transport_failures"] = counts["error"] + len(list((root / "private/generation_attempt_history").glob("*.json")))
        _write(root / "generation_progress.json", report)
        return report


def freeze(study_dir):
    """Close generation and hash every accepted/rejected candidate before mapping."""
    root, manifest, inputs = _load_prepared(study_dir)
    with _lock(root):
        output = root / "frozen"
        if (output / "manifest.json").exists():
            return _load_frozen(root)[1]
        config = read_json(root / "private/editor_config.json")
        accepted, summaries, hashes = [], [], {}
        by_id = {item["query_id"]: item for item in inputs}
        history = list((root / "private/generation_attempt_history").glob("*.json"))
        for path in history:
            record = read_json(path)
            item = by_id.get(record.get("query_id"))
            if (item is None or record.get("status") != "error" or
                    record.get("fingerprint") != json_hash({"config": config, "input": item})):
                raise ValueError("Invalid archived transport attempt")
            hashes[str(path.relative_to(root))] = file_hash(path)
        for item in inputs:
            path = root / "private/generations" / (item["query_id"] + ".json")
            if not path.exists():
                raise ValueError("Cannot freeze while generation requests are pending")
            record = read_json(path)
            if record.get("fingerprint") != json_hash({"config": config, "input": item}):
                raise ValueError("Generation fingerprint differs")
            # A transport failure remains pending for research purposes. It cannot
            # silently remove users from a fixed study through a freeze operation.
            if record["status"] == "error":
                raise ValueError("Editor transport errors need a separate replacement study before freezing")
            if record["status"] == "accepted":
                accepted.append(record)
            summaries.append({k: record[k] for k in ("query_id", "condition", "status")})
            hashes[str(path.relative_to(root))] = file_hash(path)
        _write_rows(output / "private/accepted.jsonl", accepted)
        _write_rows(output / "public/generation_audit.jsonl", summaries)
        counts = Counter(r["status"] for r in summaries)
        edited = [r for r in summaries if r["condition"] != "reference"]
        frozen = {"protocol": VERSION, "prepared_manifest_sha256": json_hash(manifest),
                  "implementation_sha256": implementation_hashes(), "editor_config": config,
                  "conditions": manifest["conditions"], "accepted_queries": len(accepted),
                  "planned_queries": len(inputs), "rejected_queries": counts["rejected"],
                  "retained_transport_failures": len(history),
                  "edited_candidates": len(edited), "accepted_edits": sum(r["status"] == "accepted" for r in edited),
                  "generation_acceptance_rate": sum(r["status"] == "accepted" for r in edited) / len(edited) if edited else None,
                  "selection": manifest["selection"], "frozen_before_mapper_inference": True,
                  "generation_records_sha256": hashes,
                  "files": {p: file_hash(output / p) for p in ("private/accepted.jsonl", "public/generation_audit.jsonl")},
                  "input_modality": "text", "new_robot_executions": 0}
        _write(output / "manifest.json", frozen)
        return frozen


def _load_frozen(root):
    root = Path(root)
    frozen = read_json(root / "frozen/manifest.json")
    if frozen.get("protocol") != VERSION or frozen["implementation_sha256"] != implementation_hashes():
        raise ValueError("Frozen implementation changed")
    _, prepared, _ = _load_prepared(root)
    if frozen["prepared_manifest_sha256"] != json_hash(prepared):
        raise ValueError("Frozen source changed")
    if set(frozen["files"]) != {"private/accepted.jsonl", "public/generation_audit.jsonl"}:
        raise ValueError("Invalid frozen file list")
    for name, digest in frozen["files"].items():
        if file_hash(root / "frozen" / name) != digest:
            raise ValueError("Frozen data changed")
    for name, digest in frozen["generation_records_sha256"].items():
        if name.startswith("/") or ".." in Path(name).parts or file_hash(root / name) != digest:
            raise ValueError("Frozen generation changed")
    rows = _rows(root / "frozen/private/accepted.jsonl")
    if len(rows) != frozen["accepted_queries"] or len({r["query_id"] for r in rows}) != len(rows):
        raise ValueError("Frozen accepted count differs")
    return root, frozen, rows


def _report(frozen, inputs, records, config, stopped=None):
    indexed = {r["query_id"]: r for r in records}
    summaries = {}
    recomputed = {}
    for item in inputs:
        record = indexed.get(item["query_id"])
        if record and record["status"] == "completed":
            recomputed[item["query_id"]] = score_inference(record["inference"], item["contract"])
    for condition in frozen["conditions"]:
        selected = [i for i in inputs if i["condition"] == condition]
        completed = [recomputed[i["query_id"]] for i in selected if i["query_id"] in recomputed]
        targets = [s for s in completed if s["intended_target_evaluable"]]
        ambiguous = [s for s in completed if not s["intended_target_evaluable"]]
        answerable = sum(i["contract"]["expected_preferences"] is not None for i in selected)
        summaries[condition] = {"accepted": len(selected), "completed": len(completed),
            "errors": sum(indexed.get(i["query_id"], {}).get("status") == "error" for i in selected),
            "pending": sum(i["query_id"] not in indexed for i in selected),
            "supported_evidence_agreement_completed": sum(s["authored_evidence_behavior_correct"] for s in completed) / len(completed) if completed else None,
            "complete_persona_accuracy_completed": sum(s["full_intended_persona_recovered"] for s in targets) / len(targets) if targets else None,
            "complete_persona_recovered_fraction_all_accepted_answerable": sum(s["full_intended_persona_recovered"] for s in targets) / answerable if answerable else None,
            "answerable_accepted": answerable,
            "answerable_completed": len(targets), "ambiguous_completed": len(ambiguous),
            "correct_clarification_ambiguous": sum(s["clarification_correct"] for s in ambiguous),
            "unsupported_resolved_fields": sum(s["unsupported_resolved_slots"] for s in completed)}
    pairs = []
    for condition in PLANNED_COMPARISONS:
        if condition not in frozen["conditions"] or "reference" not in frozen["conditions"]:
            continue
        by_condition = {}
        for item in inputs:
            if item["condition"] in ("reference", condition) and item["query_id"] in recomputed:
                by_condition.setdefault(item["contract"]["user_id"], {})[item["condition"]] = (recomputed[item["query_id"]], item["contract"])
        matched = [v for v in by_condition.values() if len(v) == 2]
        a = [v["reference"][0]["full_intended_persona_recovered"] for v in matched]
        b = [v[condition][0]["full_intended_persona_recovered"] for v in matched]
        strata = [v["reference"][1]["axis"] + "/" + v["reference"][1]["default_case"] for v in matched]
        test = exact_mcnemar(a, b)
        test.update(condition=condition,
                    paired_accuracy_delta=bootstrap_mean([int(y)-int(x) for x,y in zip(a,b)], strata=strata) if matched else None)
        pairs.append(test)
    for row, adjusted in zip(pairs, benjamini_hochberg([r["p_two_sided_exact"] for r in pairs])):
        row["p_bh"] = adjusted
    return {"protocol": VERSION, "run_config": config, "conditions": summaries,
            "planned_queries": frozen["planned_queries"], "accepted_queries": len(inputs),
            "generation_rejections": frozen["rejected_queries"], "generation_acceptance_rate": frozen["generation_acceptance_rate"],
            "retained_editor_transport_failures": frozen.get("retained_transport_failures", 0),
            "completed": len(recomputed), "errors": sum(r["status"] == "error" for r in records),
            "pending": len(inputs)-len(records), "stopped_reason": stopped,
            "paired_comparisons": pairs, "new_robot_executions": 0,
            "result_scope": "Text-based preference inference; separate ambiguity response agreement; no physical rollouts"}


def evaluate(study_dir, output_dir, *, resolver=None, mapper_label="deterministic_rules", min_available_ram_gib=2,
             retry_errors=False):
    root, frozen, inputs = _load_frozen(study_dir)
    out = Path(output_dir)
    if out.resolve() == root.resolve():
        raise ValueError("Use a separate mapper output directory")
    config = {"protocol": VERSION, "frozen_manifest_sha256": json_hash(frozen),
              "mapper": _identity(resolver, mapper_label), "reference_fixture": frozen["editor_config"]["reference_fixture"]}
    with _lock(out):
        path = out / "run_config.json"
        if path.exists() and read_json(path) != config:
            raise ValueError("Mapper configuration or frozen input changed")
        _write(path, config)
        valid_inputs = {item["query_id"]: item for item in inputs}
        for path in (out / "attempt_history").glob("*.json"):
            old = read_json(path)
            item = valid_inputs.get(old.get("query_id"))
            if (item is None or old.get("status") != "error" or
                    old.get("fingerprint") != json_hash({"config": config, "item": item})):
                raise ValueError("Invalid archived mapper attempt")
        records, stopped, failures = [], None, 0
        for item in inputs:
            path = out / "records" / (item["query_id"] + ".json")
            fingerprint = json_hash({"config": config, "item": item})
            if path.exists():
                record = read_json(path)
                if record.get("fingerprint") != fingerprint:
                    raise ValueError("Mapper record fingerprint differs")
                if (record["status"] != "error" or not retry_errors or
                        record.get("error_kind") not in RETRYABLE_EDITOR_ERRORS):
                    records.append(record)
                    continue
                archive = out / "attempt_history" / (item["query_id"] + "-" + json_hash(record) + ".json")
                if archive.exists() and read_json(archive) != record:
                    raise ValueError("Archived mapper attempt changed")
                _write(archive, record)
            if not _ram_guard(min_available_ram_gib):
                stopped = "ram_admission_guard"
                break
            record = {"query_id": item["query_id"], "user_id": item["contract"]["user_id"],
                      "condition": item["condition"], "fingerprint": fingerprint}
            _write(out / "progress.json", {"active_query": item["query_id"], "completed_or_error": len(records),
                                           "accepted_queries": len(inputs), "phase": "persona_mapping"})
            before = len(getattr(resolver, "receipts", [])) if resolver else 0
            start = time.monotonic()
            try:
                query = item["query"]
                request = build_inference_request(query["evidence"], query["instruction"])
                if json_hash(request) != item["mapper_request_sha256"]:
                    raise ValueError("Assembled mapper input changed after freezing")
                inference = infer_preferences(query["evidence"], task_instruction=query["instruction"], resolver=resolver)
                record.update(status="completed", inference=inference,
                              score=score_inference(inference, item["contract"]), handoff=build_legacy_handoff(inference))
                failures = 0
            except (ValueError, RuntimeError, OSError) as error:
                record.update(status="error", error_type=type(error).__name__, error_kind=getattr(error, "kind", None))
                failures += 1
                stopped = _stop(error) or ("consecutive_mapper_errors" if failures >= 2 else None)
            record["elapsed_seconds"] = round(time.monotonic() - start, 4)
            record["mapper_receipts"] = deepcopy(getattr(resolver, "receipts", [])[before:]) if resolver else []
            _write(path, record)
            records.append(record)
            _write(out / "progress.json", _report(frozen, inputs, records, config, stopped))
            if stopped:
                break
        report = _report(frozen, inputs, records, config, stopped)
        report["retained_mapper_transport_failures"] = len(list((out / "attempt_history").glob("*.json")))
        _write(out / "report.json", report)
        _write(out / "progress.json", report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-study")
    source.add_argument("--demo-users", type=int)
    p.add_argument("--output", required=True)
    p.add_argument("--users", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261105)
    p = sub.add_parser("generate")
    p.add_argument("--study", required=True)
    p.add_argument("--backend", choices=("reference", "http", "astra"), required=True)
    p.add_argument("--model")
    p.add_argument("--effort", default="high")
    p.add_argument("--endpoint")
    p.add_argument("--key-env")
    p.add_argument("--auth-header", default="Authorization")
    p.add_argument("--auth-scheme", default="Bearer")
    p.add_argument("--cache")
    p.add_argument("--max-editor-launches", type=int)
    p.add_argument("--retry-errors", action="store_true",
                   help="Archive and retry transport errors; never resample accepted or rejected proposals")
    p.add_argument("--min-ram-gib", type=float, default=2)
    p = sub.add_parser("freeze")
    p.add_argument("--study", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--study", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--backend", choices=("rules", "astra"), required=True)
    p.add_argument("--model", default="gpt-6-astra")
    p.add_argument("--effort", default="medium")
    p.add_argument("--cache")
    p.add_argument("--max-mapper-launches", type=int)
    p.add_argument("--retry-errors", action="store_true",
                   help="Archive and retry failed transport attempts; completed predictions are retained")
    p.add_argument("--min-ram-gib", type=float, default=2)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        source = args.source_study
        if args.demo_users is not None:
            from .general_profiles import generate_cohort
            from .context_study import build_study
            source = str(Path(args.output).with_name(Path(args.output).name + "_authored_demo_source"))
            if Path(source).exists():
                parser.error("Demo source already exists; select a new output name")
            cohort = str(Path(source).with_suffix(".cohort.json"))
            _write(cohort, generate_cohort(args.demo_users, seed=args.seed))
            build_study(cohort, source, seed=args.seed)
        report = prepare(source, args.output, selection_size=args.users, seed=args.seed)
    elif args.command == "generate":
        editor = None
        if args.backend == "astra":
            from .profile_editor_astra import AstraProfileEditor
            if not all((args.model, args.cache, args.max_editor_launches)):
                parser.error("Astra editor requires explicit model, cache and max-editor-launches")
            editor = AstraProfileEditor(model=args.model, reasoning_effort=args.effort,
                cache_dir=args.cache, max_launches=args.max_editor_launches)
        if args.backend == "http":
            from .profile_editor_model import ProfileEditorClient
            if not all((args.model, args.endpoint, args.key_env, args.cache, args.max_editor_launches)):
                parser.error("HTTP editor requires explicit model, endpoint, key-env, cache and max-editor-launches")
            editor = ProfileEditorClient(model=args.model, endpoint=args.endpoint, key_env=args.key_env,
                cache_dir=args.cache, max_launches=args.max_editor_launches,
                auth_header=args.auth_header, auth_scheme=args.auth_scheme)
        report = generate(args.study, editor=editor, editor_label=args.model if editor else "authored_reference_fixture",
                          min_available_ram_gib=args.min_ram_gib, retry_errors=args.retry_errors)
    elif args.command == "freeze":
        report = freeze(args.study)
    else:
        resolver = None
        if args.backend == "astra":
            from .memory_astra import AstraMemoryResolver
            if not args.cache or not args.max_mapper_launches:
                parser.error("Astra requires a separate cache and explicit max-mapper-launches")
            resolver = AstraMemoryResolver(model=args.model, reasoning_effort=args.effort,
                cache_dir=args.cache, max_launches=args.max_mapper_launches)
        report = evaluate(args.study, args.output, resolver=resolver,
            mapper_label=args.model if resolver else "deterministic_rules", min_available_ram_gib=args.min_ram_gib,
            retry_errors=args.retry_errors)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
