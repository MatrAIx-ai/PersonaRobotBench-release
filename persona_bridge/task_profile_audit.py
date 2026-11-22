"""Read-only provenance and scoring audit for the frozen Task 2 pilot."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

from .task_profile_astra import (
    MODEL, EFFORT, PROMPT_VERSION, _hash, request_key, validate_request,
    validate_response, verify_saved_attempt,
)
from .task_profile_dataset import build_dataset, json_hash, file_hash
from .task_profile_pilot import summarize


def _read(path):
    return json.loads(Path(path).read_text())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_run(out, repo_root):
    """Audit saved artifacts without starting an inference or writing anything.

    In-flight admissions may lack a receipt/record. Every completed record is
    fully checked against its original raw event stream, response and durable
    launch ledger. Full-pool labels are regenerated before any scoring.
    """
    out, repo_root = Path(out), Path(repo_root)
    manifest = _read(out / "manifest.json")
    _require(manifest.get("protocol") == "task-profile-pilot/1.0", "Unexpected pilot protocol")
    source_path = Path(manifest["source_rows_file"])
    _require(file_hash(source_path) == manifest["source_rows_sha256"], "Frozen source cohort changed")
    _require(manifest["source"]["file_sha256"] == manifest["source_rows_sha256"],
             "Source hash pins disagree")
    for name, expected in manifest["implementation_sha256"].items():
        _require(Path(name).name == name, "Invalid implementation pin path")
        _require(file_hash(repo_root / "persona_bridge" / name) == expected,
                 "Pinned implementation changed: " + name)
    task_dir = repo_root / "tasks" / manifest["task_folder"] / "config"
    _require(file_hash(task_dir / "task.json") == manifest["task_config_sha256"], "Native task configuration changed")
    _require(file_hash(task_dir / "personas.json") == manifest["personas_config_sha256"], "Native persona alternatives changed")
    rows_path = out / "private/rows.jsonl"
    _require(file_hash(rows_path) == manifest["rows_sha256"], "Frozen pilot rows changed")
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    expected_manifest, expected_rows = build_dataset(
        source_path, repo_root, task_id=manifest["task_id"], arms=tuple(manifest["arms"]),
        n=manifest["selected_user_count"], seed=manifest["seed"])
    _require(json_hash(rows) == json_hash(expected_rows) == manifest["private_rows_sha256"],
             "Prepared requests or ground-truth contracts differ from the frozen source and protocol")
    _require(len(rows) == manifest["selected_queries"] <= 40,
             "Pilot query count differs or exceeds the forty-query cap")
    label_pool = expected_manifest["task2_label_pool"]
    if label_pool is not None:
        pool_path = out / "private/task2_label_pool.json"
        _require(file_hash(pool_path) == manifest["task2_label_pool_sha256"], "Frozen Task2 label-pool file changed")
        saved_pool = _read(pool_path)
        _require(json_hash(saved_pool) == json_hash(label_pool) == manifest["new_task2_labels_sha256"],
                 "Task2 label pool differs from the independent, frozen per-user extension")
        _require(len(saved_pool) == manifest["source_user_count"], "Task2 label pool does not cover the source cohort")
    else:
        _require(manifest.get("task2_label_pool_sha256") is None,
                 "An undeclared Task2 label pool is pinned")
    row_map = {row["query_id"]: row for row in rows}
    _require(len(row_map) == len(rows), "Duplicate frozen query IDs")
    for row in rows:
        validate_request(row["request"])
        _require(row["user_id"] not in json.dumps(row["request"]), "A private user identity entered a model request")
        if row["arm"] == "frozen_only":
            _require(row["contract"]["expected_persona"] is None,
                     "Frozen-only arm incorrectly acquired Task2 persona gold")
    records = {}
    records_dir = out / "private/records"
    if records_dir.exists():
        for path in records_dir.glob("*.json"):
            record = _read(path)
            query_id = record.get("query_id")
            _require(query_id in row_map and path.name == query_id + ".json", "An unknown saved query record exists")
            _require(query_id not in records, "Duplicate saved query record")
            _require(record.get("status") in ("completed", "error"), "Saved query record has no terminal status")
            _require(record.get("request_sha256") == _hash(row_map[query_id]["request"]), "Saved record request binding differs")
            _require(record.get("arm") == row_map[query_id]["arm"], "Saved record arm differs")
            records[query_id] = record
    namespace = _hash({"model": MODEL, "effort": EFFORT,
                       "prompt_version": PROMPT_VERSION, "execution_flags": ()})
    # Read records, then ledgers, then admissions: reservations precede launches.
    # This ordering permits a running queue to add new reservations safely.
    ledger_attempts = {}
    ledgers = {}
    for path in (out / "private/cache").glob("*/*.launches.json"):
        worker = int(path.parent.name)
        ledger = _read(path)
        _require(path.name == namespace + ".launches.json" and ledger.get("namespace") == namespace,
                 "A launch ledger has an unexpected namespace")
        _require(worker not in ledgers and isinstance(ledger.get("attempts"), list), "Invalid worker ledger")
        ledgers[worker] = ledger
        for attempt in ledger["attempts"]:
            attempt_id = attempt.get("attempt_id")
            _require(isinstance(attempt_id, str) and attempt_id not in ledger_attempts, "Duplicate or absent launch identity")
            ledger_attempts[attempt_id] = {"worker": worker, **attempt}
    admission_path = out / "runtime/admissions.json"
    admissions = _read(admission_path) if admission_path.exists() else {}
    _require(isinstance(admissions, dict) and len(admissions) <= 40, "Invalid or excessive pilot admissions")
    by_worker_request = Counter()
    for query_id, admission in admissions.items():
        _require(query_id in row_map, "A query outside the frozen pilot was admitted")
        _require(type(admission.get("worker")) is int and admission["worker"] in (0, 1), "Unexpected admission worker")
        _require(admission.get("request_sha256") == _hash(row_map[query_id]["request"]), "Admission request binding differs")
        by_worker_request[(admission["worker"], admission["request_sha256"])] += 1
    launches_by_request = Counter()
    for attempt in ledger_attempts.values():
        worker, request_sha = attempt["worker"], attempt.get("request_sha256")
        _require((worker, request_sha) in by_worker_request, "An unreserved model launch appears in a worker ledger")
        matching_row = next(row_map[q] for q, admission in admissions.items()
                            if admission["worker"] == worker and admission["request_sha256"] == request_sha)
        _require(attempt.get("cache_key") == request_key(matching_row["request"], namespace), "Ledger cache-key binding differs")
        launches_by_request[(worker, request_sha)] += 1
    _require(len(ledger_attempts) <= len(admissions) <= 40, "Model launches exceed pilot admissions")
    _require(all(count <= by_worker_request[key] for key, count in launches_by_request.items()),
             "A query request was relaunched beyond its admitted budget")
    fresh_completed_attempts = set()
    verified_artifact_count = 0
    for query_id, record in records.items():
        row = row_map[query_id]
        _require(query_id in admissions and record.get("worker") == admissions[query_id]["worker"],
                 "Saved record is not bound to its original admission")
        receipt = record.get("receipt")
        if receipt is None:
            _require(record["status"] == "error", "Completed query has no inference receipt")
            continue
        _require(receipt.get("model") == MODEL and receipt.get("reasoning_effort") == EFFORT,
                 "Saved receipt changes the requested Astra LOW model")
        attempt = ledger_attempts.get(receipt.get("attempt_id"))
        _require(attempt is not None and attempt["worker"] == record["worker"], "Receipt launch is absent from its worker ledger")
        _require(attempt.get("request_sha256") == _hash(row["request"])
                 and attempt.get("cache_key") == receipt.get("cache_key"), "Receipt/ledger request binding differs")
        cache_dir = out / "private/cache" / str(record["worker"])
        if record["status"] == "completed":
            artifacts = verify_saved_attempt(row["request"], receipt, cache_dir)
            prediction = validate_response(record.get("prediction"), row["request"])
            _require(_hash(prediction) == receipt.get("response_sha256"), "Saved prediction differs from its raw inference response")
            _require(record.get("verified_artifacts") == artifacts, "Saved verified-artifact hashes differ")
            if not receipt.get("cache_hit"):
                _require(receipt.get("launches") == 1 and receipt["attempt_id"] not in fresh_completed_attempts,
                         "A fresh completed model launch is counted twice")
                fresh_completed_attempts.add(receipt["attempt_id"])
            else:
                _require(receipt.get("launches") == 0, "Cached result incorrectly spends another model launch")
            verified_artifact_count += len(artifacts)
        elif receipt.get("completed_turns") == 0 and receipt.get("agent_messages") == 0:
            verified_artifact_count += len(verify_saved_attempt(row["request"], receipt, cache_dir, transport=True))
        else:
            raise ValueError("Failed model turn requires manual provenance review before its statistics are accepted")
    stats = summarize(rows, records)
    for arm, summary in stats["arms"].items():
        if arm == "frozen_only":
            _require(summary["persona_accuracy"] is None, "Unanswerable frozen-only queries entered the persona-accuracy denominator")
        else:
            _require(summary["persona_accuracy"] is None
                     or summary["persona_accuracy"]["total"] == summary["completed"],
                     "Task2 extension persona-accuracy denominator differs")
    _require(file_hash(source_path) == manifest["source_rows_sha256"], "Frozen source changed during the audit")
    if label_pool is not None:
        _require(file_hash(out / "private/task2_label_pool.json") == manifest["task2_label_pool_sha256"],
                 "Task2 labels changed during the audit")
    return {"audit_status": "passed" if len(records) == len(rows) else "partial_pass",
            "protocol": "task-profile-pilot-audit/1.0", "task_id": 2,
            "source_users": manifest["source_user_count"], "selected_users": manifest["selected_user_count"],
            "task2_label_pool_users": len(label_pool) if label_pool is not None else 0,
            "task2_label_pool_counts": dict(Counter(item["expected_persona"] for item in label_pool)) if label_pool else None,
            "frozen_source_file_sha256": manifest["source_rows_sha256"],
            "task2_label_pool_canonical_sha256": manifest.get("new_task2_labels_sha256"),
            "source_profiles_and_Task1_gold_unchanged": True,
            "full_task2_label_pool_and_selected_contracts_verified": True,
            "public_request_scope_verified": True, "pinned_implementation_verified": True,
            "native_task_contracts_verified": True, "completed_inference_artifacts_verified": True,
            "verified_artifact_count": verified_artifact_count,
            "admitted_queries": len(admissions), "actual_durable_cli_launches": len(ledger_attempts),
            "rejected_or_unfinished_launches": len(ledger_attempts) - len(fresh_completed_attempts),
            "model": MODEL, "reasoning_effort": EFFORT,
            "model_attestation": "Configured CLI model and effort verified; provider backend identity is not independently attested",
            "internal_api_retries_verified": False,
            "statistics": stats}
