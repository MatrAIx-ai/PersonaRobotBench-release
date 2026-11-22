"""Frozen-label classification under activity-cue corruption, with a small pilot.

All profiles are authored offline before inference. The pilot sends 32 anonymous
plain profiles with the same public native A/B alternatives to actual Astra LOW.
Frozen-label recovery, public answerability and clarification are separate metrics.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import time

from . import information_study as old
from .context_study import _select
from .editor_study import _lock, _ram_guard, _rows, _write, _write_rows
from .memory_pipeline import file_hash, json_hash, read_json

VERSION = "task1-cue-corruption-study/1.0"
REVIEW_VERSION = "cue-corruption-review/1.0"
MODEL, EFFORT = "gpt-6-astra", "low"
FILES = ("public/profiles.jsonl", "public/mapper_requests.jsonl", "private/contracts.jsonl",
         "private/authoring_audits.jsonl", "private/pilot_selection.json")


def implementation_hashes():
    root = Path(__file__).parent
    names = ("cue_corruption_study.py", "cue_astra.py", "profile_cue_corruption.py", "persona_label_freeze.py", "implicit_profiles.py")
    return {name: file_hash(root / name) for name in names}


def _fresh(path, value):
    if Path(path).exists():
        raise ValueError("Refusing to overwrite frozen artifact: " + str(path))
    _write(path, value)


def _exclusions(paths, user_ids):
    if isinstance(user_ids, str):
        raise ValueError("Excluded IDs must be a collection")
    users, pins = set(user_ids), []
    for name in paths:
        selection = read_json(name)
        selected = selection.get("global_user_ids", selection.get("user_ids"))
        if not isinstance(selected, list):
            raise ValueError("Prior selection requires global_user_ids or user_ids")
        users.update(selected)
        pins.append(file_hash(name))
    if any(not isinstance(user, str) or not user for user in users):
        raise ValueError("Excluded IDs must be nonempty strings")
    return users, pins


def prepare(gold_snapshot, output_dir, *, seed=20261106, exclude_selection_paths=(), exclude_user_ids=()):
    """Author all four conditions for the frozen cohort; select eight fresh pilot users."""
    from .persona_label_freeze import load_freeze
    from .profile_cue_corruption import CONDITIONS, compile_corrupted_profile, derive_public_support
    from .cue_astra import validate_request
    if type(seed) is not int:
        raise ValueError("Selection seed must be an integer")
    root, gold = Path(output_dir), Path(gold_snapshot).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("Preparation output must be empty")
    gold_manifest, labels, options = load_freeze(gold)
    excluded, exclusion_pins = _exclusions(exclude_selection_paths, exclude_user_ids)
    originals = {row["query_id"]: row for row in _rows(gold / "private/source_queries.jsonl")
                 if row.get("condition") == "context_default"}
    canonical = _rows(gold / "private/canonical_contracts.jsonl")
    pairs = [(originals[c["query_id"]], c) for c in canonical]
    eligible = [(q, c) for q, c in pairs if c["user_id"] not in excluded]
    selected, selection = _select(eligible, 8, seed, 0, 1, ("context_default",))
    pilot_users = {c["user_id"] for _, c in selected}
    if len(pilot_users) != 8 or pilot_users & excluded:
        raise ValueError("Pilot users must be eight distinct new sources")
    queries, requests, contracts, audits, pilot_ids = [], [], [], [], []
    for index, (original, source_contract) in enumerate(pairs):
        label = labels[source_contract["user_id"]]
        for condition in CONDITIONS:
            public, contract, audit = compile_corrupted_profile(original, source_contract, condition=condition, variant=index % 8)
            if any(contract.get(key) != value for key, value in source_contract.items()):
                raise ValueError("Corruption changed an original frozen contract field")
            if (contract["frozen_label"] != label["frozen_persona"]
                    or contract["frozen_preferences"] != label["frozen_preferences"]
                    or len(audit.get("native_source_facts", [])) != 20):
                raise ValueError("Corruption changed frozen gold or lost native provenance")
            request = validate_request({**public, "case_options": options})
            identifier = "q-" + json_hash({"public": public, "ordinal": len(queries), "seed": seed})[:24]
            contract["corruption_query_id"] = identifier
            support = derive_public_support(public, options)
            if support["supported_case_labels"] != contract["supported_case_labels"]:
                raise ValueError("Private public-support annotation differs")
            queries.append({"query_id": identifier, "profile": public})
            requests.append({"query_id": identifier, "request": request, "request_sha256": json_hash(request)})
            contracts.append(contract)
            audits.append({"query_id": identifier, "audit": audit})
            if source_contract["user_id"] in pilot_users:
                pilot_ids.append(identifier)
    selection.update(pilot_query_ids=pilot_ids, excluded_user_ids=sorted(excluded), exclusion_selection_pins=exclusion_pins)
    for name, rows in zip(FILES[:4], (queries, requests, contracts, audits)):
        _write_rows(root / name, rows)
    _write(root / FILES[4], selection)
    manifest = {"protocol": VERSION, "authored_before_inference": True, "users": len(labels),
                "queries": len(queries), "conditions": list(CONDITIONS), "seed": seed,
                "pilot_users": 8, "pilot_queries": 32, "excluded_users": len(excluded),
                "gold_snapshot": str(gold), "gold_manifest_sha256": file_hash(gold / "manifest.json"),
                "frozen_label_file_sha256": gold_manifest["files"]["private/canonical_labels.jsonl"],
                "gold_source_manifest_sha256": gold_manifest["source_manifest_sha256"],
                "case_options": options, "case_options_sha256": json_hash(options), "labels_changed": 0,
                "implementation_sha256": implementation_hashes(), "base_implementation_sha256": old.implementation_hashes(),
                "files": {name: file_hash(root / name) for name in FILES},
                "primary_metric": "Frozen-label top-1 recovery across all four conditions",
                "interpretation": "Ambiguous-label disagreements are not automatically reasoning failures; public support and clarification are separate.",
                "new_robot_executions": 0, "new_simulator_runs": 0}
    _fresh(root / "manifest.json", manifest)
    return manifest


def _load(study_dir):
    from .persona_label_freeze import load_freeze
    from .profile_cue_corruption import derive_public_support
    from .cue_astra import validate_request
    root = Path(study_dir)
    manifest = read_json(root / "manifest.json")
    if (manifest.get("protocol") != VERSION or manifest.get("implementation_sha256") != implementation_hashes()
            or manifest.get("base_implementation_sha256") != old.implementation_hashes()):
        raise ValueError("Frozen study implementation changed")
    if set(manifest["files"]) != set(FILES) or any(file_hash(root / name) != digest for name, digest in manifest["files"].items()):
        raise ValueError("Frozen study file changed")
    gold = Path(manifest["gold_snapshot"])
    gold_manifest, labels, options = load_freeze(gold)
    if (file_hash(gold / "manifest.json") != manifest["gold_manifest_sha256"]
            or gold_manifest["files"]["private/canonical_labels.jsonl"] != manifest["frozen_label_file_sha256"]
            or options != manifest["case_options"]):
        raise ValueError("Frozen source gold or public alternatives changed")
    originals = {row["user_id"]: row for row in _rows(gold / "private/canonical_contracts.jsonl")}
    queries, requests, contracts = (_rows(root / name) for name in FILES[:3])
    if not len(queries) == len(requests) == len(contracts) == manifest["queries"] == 4 * len(labels):
        raise ValueError("Frozen full-cohort query counts differ")
    pairs, seen = [], set()
    for query, item, contract in zip(queries, requests, contracts):
        identifier = query["query_id"]
        request = validate_request({**query["profile"], "case_options": options})
        label = labels[contract["user_id"]]
        support = derive_public_support(query["profile"], options)
        if (any(contract.get(key) != value for key, value in originals[contract["user_id"]].items())
                or identifier in seen or contract["corruption_query_id"] != identifier or item["query_id"] != identifier
                or item["request"] != request or item["request_sha256"] != json_hash(request)
                or contract["frozen_label"] != label["frozen_persona"]
                or contract["frozen_preferences"] != label["frozen_preferences"]
                or contract["supported_case_labels"] != support["supported_case_labels"]
                or contract["public_target_identifiable"] != support["answerable"]
                or contract["public_expected_clarification"] != support["expected_clarification"]
                or contract["public_supported_task_fields"] != support["supported_task_fields"]):
            raise ValueError("Frozen public input, gold or support binding differs")
        seen.add(identifier)
        pairs.append((query, contract))
    selection = read_json(root / FILES[4])
    users = set(selection["global_user_ids"])
    pilot = [(q, c) for q, c in pairs if q["query_id"] in selection["pilot_query_ids"]]
    if (len(users) != 8 or users & set(selection["excluded_user_ids"]) or len(pilot) != 32
            or {c["user_id"] for _, c in pilot} != users
            or Counter(c["corruption_condition"] for _, c in pilot) != {condition: 8 for condition in manifest["conditions"]}):
        raise ValueError("Frozen pilot selection differs")
    return manifest, pairs, pilot


def _public_review(manifest, pilot):
    return {"protocol": REVIEW_VERSION, "study_manifest_sha256": json_hash(manifest),
            "case_options": manifest["case_options"],
            "items": sorted(({"query_id": q["query_id"], **q["profile"]} for q, _ in pilot), key=lambda item: item["query_id"])}


def inspect(study_dir, *, public_review_path=None):
    manifest, _, pilot = _load(study_dir)
    if public_review_path is not None:
        _fresh(public_review_path, _public_review(manifest, pilot))
    return {"protocol": VERSION, "users_authored": manifest["users"], "queries_authored": manifest["queries"],
            "pilot_users": 8, "pilot_queries": 32, "excluded_users": manifest["excluded_users"],
            "condition_counts": dict(Counter(c["corruption_condition"] for _, c in pilot)),
            "frozen_label_file_sha256": manifest["frozen_label_file_sha256"], "labels_changed": 0, "model_calls": 0}


def seal_review(study_dir, review_path, public_review_path):
    manifest, _, pilot = _load(study_dir)
    review = read_json(review_path)
    public = read_json(public_review_path)
    if (public != _public_review(manifest, pilot) or review.get("protocol") != REVIEW_VERSION
            or review.get("study_manifest_sha256") != json_hash(manifest)
            or review.get("public_review_sha256") != file_hash(public_review_path)
            or review.get("decision") != "approve" or review.get("source_gold_unchanged") is not True
            or review.get("ambiguity_scored_separately") is not True or not review.get("reviewer") or not review.get("notes")):
        raise ValueError("Complete source/profile review approval is required")
    root = Path(study_dir)
    seal = {"protocol": REVIEW_VERSION, "review": review, "public_review": public,
            "study_manifest_sha256": json_hash(manifest), "sealed_at_utc": old._now()}
    seal["seal_sha256"] = json_hash(seal)
    _fresh(root / "private/review_seal.json", seal)
    return seal


def _review(study_dir, manifest, pilot):
    try:
        seal = read_json(Path(study_dir) / "private/review_seal.json")
        if (seal.get("study_manifest_sha256") != json_hash(manifest)
                or seal.get("public_review") != _public_review(manifest, pilot)
                or seal.get("seal_sha256") != json_hash({k: v for k, v in seal.items() if k != "seal_sha256"})):
            raise ValueError("Sealed review binding changed")
    except OSError as error:
        raise ValueError("Sealed source/profile review is required before inference") from error
    return seal


def score(prediction, contract, case_options):
    from .cue_astra import validate_response
    prediction = validate_response(prediction)
    label, supported = prediction["persona"], contract["public_supported_task_fields"]
    answerable = contract["public_target_identifiable"]
    return {"frozen_label_correct": label == contract["frozen_label"], "public_answerable": answerable,
            "public_unique_case_correct": label in contract["supported_case_labels"] if answerable else None,
            "case_compatible_with_public_support": label in contract["supported_case_labels"],
            "supported_task_fields": len(supported),
            "correct_supported_task_fields": sum(case_options[label][key] == value for key, value in supported.items()),
            "clarification_expected": contract["public_expected_clarification"],
            "clarification_requested": prediction["needs_clarification"],
            "clarification_correct": prediction["needs_clarification"] == contract["public_expected_clarification"]}


def summarize(pairs, records, options):
    def group(selected):
        completed = [(c, records[q["query_id"]]) for q, c in selected if records.get(q["query_id"], {}).get("status") == "completed"]
        scores = [score(r["prediction"], c, options) for c, r in completed]
        answerable = [s for s in scores if s["public_answerable"]]
        ambiguous = [s for s in scores if not s["public_answerable"]]
        rate = lambda rows, key: sum(row[key] for row in rows) / len(rows) if rows else None
        confusion = {gold: {pred: sum(c["frozen_label"] == gold and r["prediction"]["persona"] == pred for c, r in completed)
                            for pred in ("A", "B")} for gold in ("A", "B")}
        return {"selected": len(selected), "completed": len(completed),
                "errors": sum(records.get(q["query_id"], {}).get("status") == "error" for q, _ in selected),
                "pending": sum(q["query_id"] not in records for q, _ in selected),
                "frozen_label_correct": sum(s["frozen_label_correct"] for s in scores),
                "frozen_label_accuracy": rate(scores, "frozen_label_correct"), "confusion_matrix": confusion,
                "public_answerable_completed": len(answerable), "ambiguous_completed": len(ambiguous),
                "answerable_unique_case_accuracy": rate(answerable, "public_unique_case_correct"),
                "ambiguous_frozen_label_accuracy": rate(ambiguous, "frozen_label_correct"),
                "clarification_accuracy": rate(scores, "clarification_correct"),
                "clarification_sensitivity_on_ambiguous": rate(ambiguous, "clarification_requested"),
                "supported_task_fields": sum(s["supported_task_fields"] for s in scores),
                "correct_supported_task_fields": sum(s["correct_supported_task_fields"] for s in scores)}
    return {"overall": group(pairs), "conditions": {condition: group([(q, c) for q, c in pairs if c["corruption_condition"] == condition])
                                                      for condition in sorted({c["corruption_condition"] for _, c in pairs})},
            "interpretation": "Frozen-label top-1 recovery is distinct from reasoning on answerable public evidence. Ambiguous forced choices are reported separately."}


def evaluate_pilot(study_dir, output_dir, *, max_launches=40, timeout_s=180, min_ram_gib=2,
                   retry_errors=False, max_new_requests=None, model=MODEL, effort=EFFORT, resolver=None):
    from .cue_astra import AstraCueResolver
    if model != MODEL or effort != EFFORT or resolver is not None or max_launches != 40 or type(max_launches) is not int:
        raise ValueError("Pilot requires the actual gpt-6-astra LOW adapter with a fixed 40-launch cap")
    if max_new_requests is not None and (type(max_new_requests) is not int or max_new_requests < 1):
        raise ValueError("max_new_requests must be positive")
    manifest, _, pilot = _load(study_dir)
    seal = _review(study_dir, manifest, pilot)
    out = Path(output_dir)
    if out.resolve() == Path(study_dir).resolve():
        raise ValueError("Use a separate results directory")
    resolver = AstraCueResolver(model=MODEL, reasoning_effort=EFFORT, cache_dir=out / "mapper_cache",
                                max_launches=40, timeout_s=timeout_s)
    config = {"protocol": VERSION, "study_manifest_sha256": json_hash(manifest), "model": MODEL, "effort": EFFORT,
              "namespace": resolver.namespace, "resolver": type(resolver).__name__, "max_launches": 40,
              "gold_manifest_sha256": manifest["gold_manifest_sha256"], "frozen_label_file_sha256": manifest["frozen_label_file_sha256"],
              "review_seal_sha256": json_hash(seal), "implementation_sha256": implementation_hashes()}
    expected = {q["query_id"]: json_hash({"config": config, "query": q}) for q, _ in pilot}
    with _lock(out):
        path = out / "run_config.json"
        if path.exists() and read_json(path) != config:
            raise ValueError("Frozen pilot configuration changed")
        _write(path, config)
        records = {}
        for path in (out / "records").glob("*.json"):
            record = read_json(path)
            if record.get("fingerprint") != expected.get(record.get("query_id")) or record["query_id"] in records:
                raise ValueError("Existing record fingerprint differs")
            records[record["query_id"]] = record
        stopped, called, failures = None, 0, 0
        for query, contract in pilot:
            identifier = query["query_id"]
            previous = records.get(identifier)
            if previous is not None and (not retry_errors or not old._retryable(previous)):
                continue
            if max_new_requests is not None and called >= max_new_requests:
                stopped = "request_pass_limit"
                break
            if not _ram_guard(min_ram_gib):
                stopped = "ram_admission_guard"
                break
            if previous is not None:
                _fresh(out / "attempt_history" / (identifier + "-" + json_hash(previous) + ".json"), previous)
            record = {"query_id": identifier, "fingerprint": expected[identifier], "started_at_utc": old._now()}
            _write(out / "progress.json", {"active_query": identifier, "completed": sum(r["status"] == "completed" for r in records.values())})
            before = len(resolver.receipts)
            started = time.monotonic()
            called += 1
            try:
                prediction = resolver({**query["profile"], "case_options": manifest["case_options"]})
                record.update(status="completed", prediction=prediction, score=score(prediction, contract, manifest["case_options"]))
                failures = 0
            except (OSError, RuntimeError, ValueError) as error:
                kind = old._error_kind(error, resolver.receipts[before:], resolver)
                record.update(status="error", error_kind=kind, error_type=type(error).__name__)
                failures += 1
                if kind in old.FATAL or failures >= 2:
                    stopped = kind if kind in old.FATAL else "consecutive_backend_errors"
            record.update(finished_at_utc=old._now(), elapsed_seconds=round(time.monotonic() - started, 6),
                          mapper_receipts=deepcopy(resolver.receipts[before:]))
            _write(out / "records" / (identifier + ".json"), record)
            records[identifier] = record
            if stopped:
                break
        report = {"protocol": VERSION, **summarize(pilot, records, manifest["case_options"]), "run_config": config,
                  "execution": {"stopped_reason": stopped, "retained_transport_attempts": len(list((out / "attempt_history").glob("*.json")))},
                  "new_robot_executions": 0, "new_simulator_runs": 0}
        _write(out / "report.json", report)
        _write(out / "progress.json", report)
        return report


def gate_pilot(study_dir, output_dir, *, gate_path=None):
    """Re-score every pilot prediction and verify actual LOW adapter provenance."""
    from .cue_astra import verify_saved_attempt, PROMPT_VERSION
    def cue_namespace():
        return json_hash({"model": MODEL, "effort": EFFORT, "prompt_version": PROMPT_VERSION, "execution_flags": ()})
    root, out = Path(study_dir), Path(output_dir)
    manifest, _, pilot = _load(root)
    seal = _review(root, manifest, pilot)
    reasons, artifacts, records, recovered = [], {}, {}, []
    config = read_json(out / "run_config.json")
    expected_config = {"protocol": VERSION, "study_manifest_sha256": json_hash(manifest), "model": MODEL, "effort": EFFORT,
                       "namespace": cue_namespace(), "resolver": "AstraCueResolver", "max_launches": 40,
                       "gold_manifest_sha256": manifest["gold_manifest_sha256"], "frozen_label_file_sha256": manifest["frozen_label_file_sha256"],
                       "review_seal_sha256": json_hash(seal), "implementation_sha256": implementation_hashes()}
    if config != expected_config:
        reasons.append("actual_model_or_frozen_configuration_differs")
    by_id = {q["query_id"]: (q, c) for q, c in pilot}
    expected = {identifier: json_hash({"config": config, "query": q}) for identifier, (q, _) in by_id.items()}
    all_receipts = []
    for path in sorted((out / "records").glob("*.json")):
        record = read_json(path)
        identifier = record.get("query_id")
        artifacts[str(path.relative_to(out))] = file_hash(path)
        if identifier not in by_id or identifier in records:
            reasons.append("unexpected_or_duplicate_record")
            continue
        records[identifier] = record
        if record.get("status") != "completed":
            reasons.append("pilot_has_error_or_incomplete_prediction")
            continue
        query, contract = by_id[identifier]
        try:
            if (record.get("fingerprint") != expected[identifier]
                    or record.get("started_at_utc", "") < seal["sealed_at_utc"]
                    or record.get("score") != score(record["prediction"], contract, manifest["case_options"])
                    or len(record.get("mapper_receipts", [])) != 1):
                raise ValueError("Saved prediction binding or score differs")
            receipt = record["mapper_receipts"][0]
            request = {**query["profile"], "case_options": manifest["case_options"]}
            proofs = verify_saved_attempt(request, receipt, out / "mapper_cache")
            artifacts.update({"mapper_cache/" + name: digest for name, digest in proofs.items()})
            actual = read_json(out / "mapper_cache" / (receipt["cache_key"] + ".response.json"))
            if actual != record["prediction"]:
                raise ValueError("Saved prediction differs from actual Astra response")
            all_receipts.append(receipt)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            reasons.append("prediction_or_actual_receipt_provenance_invalid")
    if set(records) != set(by_id):
        reasons.append("all_32_pilot_predictions_required")
    for path in sorted((out / "attempt_history").glob("*.json")):
        archived = read_json(path)
        artifacts[str(path.relative_to(out))] = file_hash(path)
        try:
            identifier = archived["query_id"]
            query, _ = by_id[identifier]
            if (not old._retryable(archived) or archived.get("fingerprint") != expected[identifier]
                    or archived.get("started_at_utc", "") < seal["sealed_at_utc"]
                    or len(archived.get("mapper_receipts", [])) != 1):
                raise ValueError("Retained transport attempt is not unanswered and retryable")
            receipt = archived["mapper_receipts"][0]
            proofs = verify_saved_attempt({**query["profile"], "case_options": manifest["case_options"]}, receipt,
                                          out / "mapper_cache", transport=True)
            artifacts.update({"mapper_cache/" + name: digest for name, digest in proofs.items()})
            recovered.append(archived)
            all_receipts.append(receipt)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            reasons.append("retained_transport_attempt_provenance_invalid")
    try:
        ledger_path = out / "mapper_cache" / (cue_namespace() + ".launches.json")
        ledger = read_json(ledger_path)
        attempts = ledger["attempts"]
        launched = {attempt["attempt_id"]: attempt for attempt in attempts}
        if ledger.get("namespace") != cue_namespace() or not 1 <= len(attempts) <= 40 or len(launched) != len(attempts):
            raise ValueError("Invalid durable launch ledger or exceeded budget")
        actual_attempts = {receipt["attempt_id"] for receipt in all_receipts}
        if set(launched) != actual_attempts:
            raise ValueError("Unaudited launch is present")
        for receipt in all_receipts:
            if any(receipt.get(key) != launched[receipt["attempt_id"]].get(key) for key in ("cache_key", "request_sha256")):
                raise ValueError("Receipt differs from durable launch ledger")
        artifacts[str(ledger_path.relative_to(out))] = file_hash(ledger_path)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        reasons.append("actual_launch_ledger_provenance_invalid")
    metrics = summarize(pilot, records, manifest["case_options"])
    accuracy = metrics["overall"]["frozen_label_accuracy"]
    if metrics["overall"]["completed"] != 32:
        reasons.append("all_32_valid_complete_predictions_required")
    if accuracy is None or not 0.5 <= accuracy < 1:
        reasons.append("frozen_label_accuracy_requires_development_floor_half_and_below_one")
    try:
        report = read_json(out / "report.json")
        if any(report.get(key) != metrics[key] for key in ("overall", "conditions")) or report.get("run_config") != config:
            raise ValueError("Saved report differs from all-record frozen-label re-score")
        artifacts["report.json"] = file_hash(out / "report.json")
        artifacts["run_config.json"] = file_hash(out / "run_config.json")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        reasons.append("saved_report_differs_or_is_missing")
    gate = {"protocol": VERSION + "/pilot-gate", "passed": not reasons, "reasons": sorted(set(reasons)),
            "study_manifest_sha256": json_hash(manifest), "gold_manifest_sha256": manifest["gold_manifest_sha256"],
            "frozen_label_file_sha256": manifest["frozen_label_file_sha256"], "input_sha256": manifest["files"],
            "implementation_sha256": implementation_hashes(), "base_implementation_sha256": old.implementation_hashes(),
            "review_seal_sha256": json_hash(seal), "configured_model": MODEL, "reasoning_effort": EFFORT,
            "model_identity_scope": "Configured CLI model; backend identity is not independently attested.",
            "metrics": metrics, "recovered_unanswered_transport_attempts": len(recovered),
            "result_artifacts_sha256": artifacts, "automatic_bulk_launch": False,
            "gate_metric": "Frozen-label top-1 accuracy, including ambiguous conditions; not an answerable reasoning claim."}
    gate["gate_sha256"] = json_hash(gate)
    if gate_path is not None:
        _fresh(gate_path, gate)
    return gate


def verify_gate(study_dir, output_dir, gate_path):
    saved = read_json(gate_path)
    current = gate_pilot(study_dir, output_dir)
    return saved == current and current["passed"] is True


def bulk_entry(study_dir, pilot_output, gate_path):
    """Only report eligibility for this exact authored input, source gold and model."""
    try:
        verified = verify_gate(study_dir, pilot_output, gate_path)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        verified = False
    return {"status": "eligible_for_separate_bulk_launch" if verified else "blocked",
            "gate_verified": verified, "model_calls": 0, "automatic_bulk_launch": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--gold-snapshot", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=20261106)
    p.add_argument("--exclude-selection", action="append", default=[])
    p = sub.add_parser("inspect")
    p.add_argument("--study", required=True)
    p.add_argument("--public-review-output")
    p = sub.add_parser("seal-review")
    p.add_argument("--study", required=True)
    p.add_argument("--review", required=True)
    p.add_argument("--public-review", required=True)
    p = sub.add_parser("evaluate-pilot")
    p.add_argument("--study", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-launches", type=int, choices=(40,), default=40)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--min-ram-gib", type=float, default=2)
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--max-new-requests", type=int)
    for name in ("gate", "bulk-entry"):
        p = sub.add_parser(name)
        p.add_argument("--study", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--gate", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.gold_snapshot, args.output, seed=args.seed, exclude_selection_paths=args.exclude_selection)
    elif args.command == "inspect":
        result = inspect(args.study, public_review_path=args.public_review_output)
    elif args.command == "seal-review":
        result = seal_review(args.study, args.review, args.public_review)
    elif args.command == "evaluate-pilot":
        result = evaluate_pilot(args.study, args.output, max_launches=args.max_launches, timeout_s=args.timeout,
                                min_ram_gib=args.min_ram_gib, retry_errors=args.retry_errors, max_new_requests=args.max_new_requests)
    elif args.command == "gate":
        result = gate_pilot(args.study, args.output, gate_path=args.gate)
    else:
        result = bulk_entry(args.study, args.output, args.gate)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
