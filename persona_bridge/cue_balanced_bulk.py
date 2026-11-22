"""Resume a balanced-conflict-only cohort using bounded, unchanged Astra shards.

Eight completed pilot responses are development reuse; 992 balanced-condition
requests are new model inputs. Durable reservations bound new admissions globally, including crashes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import threading
import time
import uuid

from . import cue_astra as client
from . import cue_corruption_study as source
from . import information_study as old
from .editor_study import _lock, _ram_guard, _rows
from .memory_pipeline import file_hash, json_hash, read_json

VERSION = "cue-balanced-bulk/1.0"
TOTAL, SHARD_SIZE, GLOBAL_CAP, QUERY_CAP = 1000, 32, 1200, 2
MODEL, EFFORT = "gpt-6-astra", "low"
_RETRY_KINDS = old.RETRYABLE | {"quota_exhausted", "authentication", "missing_credentials"}
_CORE_KEYS = ("protocol", "rows_sha256", "source_pins", "implementation_sha256", "model", "effort",
              "global_launch_cap", "query_attempt_cap", "shard_launch_cap", "source_study", "selected_source_rows_sha256",
              "case_options", "condition", "users", "shards", "pilot_reused", "fresh_selected", "reused_query_ids",
              "frozen_label_file_sha256", "pilot_gate_sha256")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _durable(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x") as handle:
            json.dump(value, handle, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def _fresh(path, value):
    if Path(path).exists():
        raise ValueError("Refusing to overwrite frozen artifact: " + str(path))
    _durable(path, value)


def _namespace():
    return json_hash({"model": MODEL, "effort": EFFORT, "prompt_version": client.PROMPT_VERSION, "execution_flags": ()})


def implementation_hashes():
    return {"cue_balanced_bulk.py": file_hash(Path(__file__)), **source.implementation_hashes(),
            **{"base/" + name: digest for name, digest in old.implementation_hashes().items()}}


def partition(rows):
    """Stable shard membership is independent of scheduling and past outcomes."""
    ordered = sorted(rows, key=lambda row: row["query"]["query_id"])
    return [ordered[index:index + SHARD_SIZE] for index in range(0, len(ordered), SHARD_SIZE)]


def _fingerprint(manifest, row):
    return json_hash({"study_fingerprint": manifest["study_fingerprint"], "row": row})


def _cache(root, row, origin):
    return root / ("private/reused_cache" if origin == "pilot_reuse" else "runtime/shards/" + row["shard_id"] + "/cache")


def _validate_record(root, manifest, row, record, *, transport=False):
    if (record.get("query_id") != row["query"]["query_id"] or record.get("fingerprint") != _fingerprint(manifest, row)
            or record.get("origin") not in ("pilot_reuse", "fresh") or len(record.get("mapper_receipts", [])) != 1):
        raise ValueError("Record query, source or provenance binding differs")
    receipt = record["mapper_receipts"][0]
    cache = _cache(root, row, record["origin"])
    proofs = client.verify_saved_attempt(row["request"], receipt, cache, transport=transport)
    if not transport:
        actual = read_json(cache / (receipt["cache_key"] + ".response.json"))
        if (record.get("status") != "completed" or record.get("prediction") != actual
                or record.get("score") != source.score(actual, row["contract"], manifest["case_options"])):
            raise ValueError("Completed prediction differs from its actual response or frozen score")
    return proofs


def prepare(study_dir, pilot_output, gate_path, output_dir):
    """Freeze only the 1,000 balanced rows and import exactly eight audited answers."""
    study_dir, pilot_output, gate_path = map(lambda path: Path(path).resolve(), (study_dir, pilot_output, gate_path))
    root = Path(output_dir).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("Bulk preparation output must be empty")
    if not source.verify_gate(study_dir, pilot_output, gate_path):
        raise ValueError("The frozen LOW pilot gate must pass before bulk preparation")
    study_manifest, pairs, _ = source._load(study_dir)
    selected = [(q, c) for q, c in pairs if c["corruption_condition"] == "balanced_conflict"]
    if (len(selected) != TOTAL or len({c["user_id"] for _, c in selected}) != TOTAL
            or Counter(c["frozen_label"] for _, c in selected) != {"A": 500, "B": 500}):
        raise ValueError("Require exactly 1,000 distinct balanced-conflict users with unchanged 500/500 labels")
    rows = [{"query": q, "contract": c,
             "request": client.validate_request({**q["profile"], "case_options": study_manifest["case_options"]})} for q, c in selected]
    shards = partition(rows)
    for index, shard in enumerate(shards):
        for row in shard:
            row["shard_id"] = f"shard-{index:03d}"
    rows = [row for shard in shards for row in shard]
    if len({json_hash(row["request"]) for row in rows}) != TOTAL:
        raise ValueError("This bulk protocol requires 1,000 distinct public inputs")
    source_pins = {str(study_dir / "manifest.json"): file_hash(study_dir / "manifest.json"),
                   str(gate_path): file_hash(gate_path), str(pilot_output / "run_config.json"): file_hash(pilot_output / "run_config.json")}
    for name, digest in study_manifest["files"].items():
        source_pins[str(study_dir / name)] = digest
    gold = Path(study_manifest["gold_snapshot"])
    source_pins[str(gold / "manifest.json")] = file_hash(gold / "manifest.json")
    for name, digest in read_json(gold / "manifest.json")["files"].items():
        source_pins[str(gold / name)] = digest
    review_path = study_dir / "private/review_seal.json"
    if review_path.exists():
        source_pins[str(review_path)] = file_hash(review_path)
    gate = read_json(gate_path)
    for name, digest in gate["result_artifacts_sha256"].items():
        source_pins[str(pilot_output / name)] = digest
    root.mkdir(parents=True, exist_ok=True)
    rows_path = root / "private/rows.jsonl"
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    with rows_path.open("x") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    by_id = {row["query"]["query_id"]: row for row in rows}
    pilot_originals = [(path, read_json(path)) for path in sorted((pilot_output / "records").glob("*.json"))]
    reused_ids = sorted(record["query_id"] for _, record in pilot_originals if record.get("query_id") in by_id)
    shard_metadata = [{"shard_id": shard[0]["shard_id"], "query_ids": [row["query"]["query_id"] for row in shard]} for shard in shards]
    core = {"protocol": VERSION, "rows_sha256": file_hash(rows_path), "source_pins": source_pins,
            "source_study": str(study_dir), "selected_source_rows_sha256": json_hash(rows),
            "case_options": study_manifest["case_options"], "condition": "balanced_conflict", "users": TOTAL,
            "shards": shard_metadata, "pilot_reused": 8, "fresh_selected": 992, "reused_query_ids": reused_ids,
            "frozen_label_file_sha256": study_manifest["frozen_label_file_sha256"], "pilot_gate_sha256": gate["gate_sha256"],
            "implementation_sha256": implementation_hashes(), "model": MODEL, "effort": EFFORT,
            "global_launch_cap": GLOBAL_CAP, "query_attempt_cap": QUERY_CAP, "shard_launch_cap": 40}
    manifest = {**core, "study_fingerprint": json_hash(core), "prepared_at_utc": _now(),
                "condition": "balanced_conflict", "users": TOTAL, "case_options": study_manifest["case_options"],
                "frozen_label_file_sha256": study_manifest["frozen_label_file_sha256"],
                "pilot_gate_sha256": gate["gate_sha256"], "shard_size": SHARD_SIZE,
                "shards": [{"shard_id": shard[0]["shard_id"], "query_ids": [row["query"]["query_id"] for row in shard]} for shard in shards],
                "pilot_reused": 8, "fresh_selected": 992, "files": {"private/rows.jsonl": file_hash(rows_path)}}
    by_id = {row["query"]["query_id"]: row for row in rows}
    reused = []
    pilot_config = read_json(pilot_output / "run_config.json")
    for path, original in pilot_originals:
        identifier = original.get("query_id")
        if identifier not in by_id:
            continue
        row = by_id[identifier]
        if (original.get("status") != "completed"
                or original.get("fingerprint") != json_hash({"config": pilot_config, "query": row["query"]})
                or len(original.get("mapper_receipts", [])) != 1):
            raise ValueError("Pilot reuse is not a bound completed response")
        receipt = original["mapper_receipts"][0]
        proofs = client.verify_saved_attempt(row["request"], receipt, pilot_output / "mapper_cache")
        for name, digest in proofs.items():
            destination = root / "private/reused_cache" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copyfile(pilot_output / "mapper_cache" / name, destination)
            if file_hash(destination) != digest:
                raise ValueError("Copied pilot proof differs")
            manifest["files"][str(destination.relative_to(root))] = digest
        record = {**deepcopy(original), "fingerprint": _fingerprint(manifest, row), "origin": "pilot_reuse",
                  "pilot_record_sha256": file_hash(path), "pilot_record_fingerprint": original["fingerprint"]}
        _validate_record(root, manifest, row, record)
        destination = root / "records" / (identifier + ".json")
        _fresh(destination, record)
        manifest["files"][str(destination.relative_to(root))] = file_hash(destination)
        reused.append(identifier)
    if len(reused) != 8:
        raise ValueError("Exactly eight balanced pilot responses must be reused")
    manifest["reused_query_ids"] = sorted(reused)
    _fresh(root / "manifest.json", manifest)
    _fresh(root / "runtime/launch_budget.json", {"protocol": VERSION, "study_fingerprint": manifest["study_fingerprint"],
                                               "cap": GLOBAL_CAP, "reservations": [], "paused_reason": None})
    return inspect(root)


def _load(root):
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    if (manifest.get("protocol") != VERSION or manifest.get("implementation_sha256") != implementation_hashes()
            or manifest.get("study_fingerprint") != json_hash({key: manifest[key] for key in _CORE_KEYS})
            or manifest.get("rows_sha256") != manifest["files"].get("private/rows.jsonl")
            or (manifest.get("model"), manifest.get("effort"), manifest.get("global_launch_cap"),
                manifest.get("query_attempt_cap"), manifest.get("shard_launch_cap"), manifest.get("shard_size"),
                manifest.get("condition"), manifest.get("users"), manifest.get("pilot_reused"), manifest.get("fresh_selected"))
               != (MODEL, EFFORT, GLOBAL_CAP, QUERY_CAP, 40, SHARD_SIZE, "balanced_conflict", TOTAL, 8, 992)):
        raise ValueError("Frozen bulk implementation changed")
    for name, digest in manifest["files"].items():
        if file_hash(root / name) != digest:
            raise ValueError("Frozen bulk input or reused answer changed: " + name)
    for name, digest in manifest["source_pins"].items():
        if file_hash(name) != digest:
            raise ValueError("Frozen source, gold or pilot proof changed: " + name)
    rows = _rows(root / "private/rows.jsonl")
    source_dir = Path(manifest["source_study"])
    original_queries = {row["query_id"]: row for row in _rows(source_dir / "public/profiles.jsonl")}
    original_contracts = {row["corruption_query_id"]: row for row in _rows(source_dir / "private/contracts.jsonl")
                          if row["corruption_condition"] == "balanced_conflict"}
    if (json_hash(rows) != manifest["selected_source_rows_sha256"]
            or manifest["case_options"] != read_json(source_dir / "manifest.json")["case_options"]
            or any(row["query"] != original_queries.get(row["query"]["query_id"])
                   or row["contract"] != original_contracts.get(row["query"]["query_id"])
                   or row["request"] != client.validate_request({**row["query"]["profile"], "case_options": manifest["case_options"]})
                   for row in rows)):
        raise ValueError("Bulk rows differ from their unchanged frozen source labels or public inputs")
    if (len(rows) != TOTAL or len({row["contract"]["user_id"] for row in rows}) != TOTAL
            or any(row["contract"]["corruption_condition"] != "balanced_conflict" for row in rows)
            or Counter(row["contract"]["frozen_label"] for row in rows) != {"A": 500, "B": 500}
            or [part["query_ids"] for part in manifest["shards"]] != [[row["query"]["query_id"] for row in shard] for shard in partition(rows)]):
        raise ValueError("Frozen balanced cohort or deterministic shards differ")
    return manifest, rows


class _Budget:
    """Every reservation is durable before adapter admission and is never refunded."""
    def __init__(self, root, manifest, min_ram_gib=2):
        self.root, self.manifest, self.min_ram_gib = Path(root), manifest, min_ram_gib
        self.path = self.root / "runtime/launch_budget.json"
        self.lock_path = self.root / "runtime/budget.lock"

    def update(self, function):
        with self.lock_path.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            state = read_json(self.path)
            if (state.get("study_fingerprint") != self.manifest["study_fingerprint"] or state.get("cap") != GLOBAL_CAP
                    or len(state.get("reservations", [])) > GLOBAL_CAP):
                raise ValueError("Durable global launch ledger differs")
            result = function(state)
            _durable(self.path, state)
            return result

    def read(self):
        with self.lock_path.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_SH)
            return read_json(self.path)

    def pause(self, reason):
        self.update(lambda state: state.update(paused_reason=state["paused_reason"] or reason))

    def reserve(self, row):
        def admit(state):
            if (self.root / "STOP_REQUESTED.json").exists():
                state["paused_reason"] = "operator_stop"
            if not state["paused_reason"] and not _ram_guard(self.min_ram_gib):
                state["paused_reason"] = "ram_admission_guard"
            if state["paused_reason"]:
                return None
            previous = [item for item in state["reservations"] if item["query_id"] == row["query"]["query_id"]]
            if len(state["reservations"]) >= GLOBAL_CAP or len(previous) >= QUERY_CAP:
                state["paused_reason"] = "global_launch_cap" if len(state["reservations"]) >= GLOBAL_CAP else "query_attempt_cap"
                return None
            reservation = {"reservation_id": uuid.uuid4().hex, "query_id": row["query"]["query_id"],
                           "shard_id": row["shard_id"], "request_sha256": json_hash(row["request"]),
                           "query_attempt": len(previous) + 1, "reserved_at_utc": _now(), "attempt_id": None}
            state["reservations"].append(reservation)
            return deepcopy(reservation)
        return self.update(admit)

    def bind(self, reservation_id, receipt):
        def bind(state):
            reservation = next(row for row in state["reservations"] if row["reservation_id"] == reservation_id)
            if receipt.get("request_sha256") != reservation["request_sha256"]:
                raise ValueError("Adapter receipt differs from its reserved public input")
            reservation.update(attempt_id=receipt.get("attempt_id"), observed_launches=receipt.get("launches", 0),
                               receipt_status=receipt.get("status"))
        self.update(bind)


def _records(root, manifest, rows):
    by_id = {row["query"]["query_id"]: row for row in rows}
    records = {}
    for path in (Path(root) / "records").glob("*.json"):
        record = read_json(path)
        identifier = record.get("query_id")
        if identifier not in by_id or identifier in records or record.get("fingerprint") != _fingerprint(manifest, by_id[identifier]):
            raise ValueError("Existing result fingerprint differs")
        if record.get("status") == "completed":
            _validate_record(Path(root), manifest, by_id[identifier], record)
        elif record.get("status") != "error":
            raise ValueError("Unknown result status")
        records[identifier] = record
    return records


def _safe_retry(root, manifest, row, record):
    if record.get("status") != "error" or record.get("error_kind") not in _RETRY_KINDS:
        return False
    try:
        _validate_record(root, manifest, row, record, transport=True)
        return True
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return False


def _audit_admissions(root, manifest, rows, records, state):
    """Reconcile durable global reservations, fixed shard ledgers and saved bytes."""
    by_id = {row["query"]["query_id"]: row for row in rows}
    reservations = state["reservations"]
    if (state.get("study_fingerprint") != manifest["study_fingerprint"] or state.get("cap") != GLOBAL_CAP
            or len(reservations) > GLOBAL_CAP or len({item["reservation_id"] for item in reservations}) != len(reservations)
            or any(count > QUERY_CAP for count in Counter(item["query_id"] for item in reservations).values())):
        raise ValueError("Global reservation identity or durable budget cap differs")
    bound = {}
    unresolved = 0
    for reservation in reservations:
        row = by_id[reservation["query_id"]]
        if reservation["shard_id"] != row["shard_id"] or reservation["request_sha256"] != json_hash(row["request"]):
            raise ValueError("Global reservation differs from frozen query")
        attempt = reservation.get("attempt_id")
        if attempt is None:
            unresolved += 1
            continue
        cache = _cache(root, row, "fresh")
        ledger = read_json(cache / (_namespace() + ".launches.json"))
        matches = [item for item in ledger["attempts"] if item["attempt_id"] == attempt]
        if ledger["namespace"] != _namespace() or len(ledger["attempts"]) > 40 or len(matches) != 1:
            raise ValueError("Shard ledger differs from globally reserved attempt")
        receipt = read_json(cache / (attempt + ".receipt.json"))
        if (receipt.get("model") != MODEL or receipt.get("reasoning_effort") != EFFORT
                or receipt.get("request_sha256") != reservation["request_sha256"]
                or receipt.get("cache_key") != client.request_key(row["request"], _namespace())
                or any(receipt.get(key) != matches[0].get(key) for key in ("cache_key", "request_sha256"))):
            raise ValueError("Actual shard receipt differs from reserved model or public input")
        for field, digest in (("events_artifact", "events_sha256"), ("stderr_artifact", "stderr_sha256")):
            if Path(receipt[field]).name != receipt[field] or file_hash(cache / receipt[field]) != receipt[digest]:
                raise ValueError("Actual reserved attempt artifact changed")
        bound[attempt] = reservation["query_id"]
    for shard in manifest["shards"]:
        path = root / "runtime/shards" / shard["shard_id"] / "cache" / (_namespace() + ".launches.json")
        if path.exists():
            ledger = read_json(path)
            if len(ledger["attempts"]) > 40 or any(item["attempt_id"] not in bound for item in ledger["attempts"]):
                if not unresolved:
                    raise ValueError("Shard launch lacks a durable global reservation")
    retained = list(records.values()) + [read_json(path) for path in (root / "attempt_history").glob("*.json")]
    for record in retained:
        if record.get("origin") == "fresh":
            for receipt in record.get("mapper_receipts", []):
                if bound.get(receipt["attempt_id"]) != record["query_id"]:
                    raise ValueError("Saved fresh prediction lacks a matching global reservation")
    return unresolved


def _summary(root, manifest, rows, records, state, active=(), running=False):
    pairs = [(row["query"], row["contract"]) for row in rows]
    metrics = source.summarize(pairs, records, manifest["case_options"])
    reused_ids = set(manifest["reused_query_ids"])
    subset_metrics = {name: source.summarize([(q, c) for q, c in pairs if (q["query_id"] in reused_ids) == reused],
                                            records, manifest["case_options"])["overall"]
                      for name, reused in (("pilot_development_reuse", True), ("new_balanced_requests", False))}
    completed = metrics["overall"]["completed"]
    errors = metrics["overall"]["errors"]
    status = "completed" if completed == TOTAL else "paused" if state["paused_reason"] else "running" if running else "ready"
    progress = {"protocol": VERSION, "status": status, "state": status, "completed": completed, "total": TOTAL,
                "errors": errors, "pending": TOTAL - completed - errors, "active_queries": list(active),
                "heartbeat_at_utc": _now(), "runner_pid": os.getpid(), "paused_reason": state["paused_reason"],
                "global_launch_reservations": len(state["reservations"]), "global_launch_cap": GLOBAL_CAP,
                "actual_new_launches_observed": sum(item.get("observed_launches", 0) for item in state["reservations"])}
    report = {"protocol": VERSION, **metrics, "execution": progress, "condition": "balanced_conflict", "fixed_subsets": subset_metrics,
              "confidence_counts": dict(Counter(record["prediction"]["confidence"] for record in records.values() if record["status"] == "completed")),
              "clarification_requested": sum(record["prediction"]["needs_clarification"] for record in records.values() if record["status"] == "completed"),
              "pilot_development_reused_selected": 8, "fresh_selected": 992,
              "pilot_development_reused_completed": sum(record.get("origin") == "pilot_reuse" and record["status"] == "completed" for record in records.values()),
              "fresh_completed": sum(record.get("origin") == "fresh" and record["status"] == "completed" for record in records.values()),
              "frozen_label_file_sha256": manifest["frozen_label_file_sha256"], "configured_model": MODEL, "reasoning_effort": EFFORT,
              "new_robot_executions": 0, "new_simulator_runs": 0}
    return progress, report


def inspect(output_dir):
    root = Path(output_dir)
    manifest, rows = _load(root)
    records = _records(root, manifest, rows)
    state = _Budget(root, manifest).read()
    progress, report = _summary(root, manifest, rows, records, state)
    return {"manifest": {key: manifest[key] for key in ("protocol", "users", "condition", "pilot_reused", "fresh_selected")},
            "shards": len(manifest["shards"]), "progress": progress, "report": report, "model_calls": 0}


def run(output_dir, *, workers=4, min_ram_gib=2, timeout_s=180, resume_paused=False):
    """Run only this frozen balanced cohort, preserving every completed response."""
    if type(workers) is not int or not 1 <= workers <= 4 or min_ram_gib < 2 or timeout_s != 180:
        raise ValueError("Use one to four text workers, RAM admission at least 2 GiB, and the fixed 180-second timeout")
    _ram_guard(min_ram_gib)  # Validate the admission setting before any adapter construction.
    root = Path(output_dir).resolve()
    manifest, rows = _load(root)
    with _lock(root / "runtime/run_lock"):
        records = _records(root, manifest, rows)
        budget = _Budget(root, manifest, min_ram_gib)
        _audit_admissions(root, manifest, rows, records, budget.read())
        if resume_paused:
            if (root / "STOP_REQUESTED.json").exists():
                raise ValueError("Remove STOP_REQUESTED.json before explicitly resuming")
            budget.update(lambda state: state.update(paused_reason=None))
        active, mutex, finished = {}, threading.RLock(), threading.Event()
        _durable(root / "runtime/runner.json", {"runner_pid": os.getpid(), "started_at_utc": _now(), "workers": workers})

        def publish(*, report=True):
            with mutex:
                state = budget.read()
                progress, summary = _summary(root, manifest, rows, records, state, active.values(), running=not finished.is_set())
                _durable(root / "progress.json", progress)
                if report:
                    _durable(root / "report.json", summary)
                return summary

        def save(row, record):
            identifier = row["query"]["query_id"]
            with mutex:
                previous = records.get(identifier)
                if previous and previous["status"] == "completed":
                    if previous != record:
                        raise ValueError("A completed model response is immutable")
                    return
                if previous:
                    archive = root / "attempt_history" / (identifier + "-" + json_hash(previous) + ".json")
                    if not archive.exists():
                        _fresh(archive, previous)
                _durable(root / "records" / (identifier + ".json"), record)
                records[identifier] = record
                active.pop(identifier, None)
                publish()

        def recover(row):
            identifier = row["query"]["query_id"]
            reservations = [item for item in budget.read()["reservations"] if item["query_id"] == identifier]
            if not reservations:
                return None
            reservation = reservations[-1]
            cache = _cache(root, row, "fresh")
            ledger_path = cache / (_namespace() + ".launches.json")
            if not ledger_path.exists():
                budget.pause("unresolved_reserved_attempt")
                return None
            matching = [item for item in read_json(ledger_path)["attempts"] if item["request_sha256"] == json_hash(row["request"])]
            if len(matching) < len(reservations):
                budget.pause("unresolved_reserved_attempt")
                return None
            attempt = matching[len(reservations) - 1]["attempt_id"]
            path = cache / (attempt + ".receipt.json")
            if not path.exists():
                budget.pause("unresolved_reserved_attempt")
                return None
            receipt = read_json(path)
            budget.bind(reservation["reservation_id"], receipt)
            record = {"query_id": identifier, "fingerprint": _fingerprint(manifest, row), "origin": "fresh",
                      "started_at_utc": reservation["reserved_at_utc"], "finished_at_utc": _now(),
                      "mapper_receipts": [receipt], "recovered_after_interruption": True}
            if receipt["status"] == "completed":
                prediction = read_json(cache / (receipt["cache_key"] + ".response.json"))
                record.update(status="completed", prediction=prediction, score=source.score(prediction, row["contract"], manifest["case_options"]))
                _validate_record(root, manifest, row, record)
            else:
                record.update(status="error", error_kind=receipt.get("error_kind", "unknown"))
            save(row, record)
            return record

        def worker(shard):
            resolver = None
            for row in shard:
                identifier = row["query"]["query_id"]
                while True:
                    if budget.read()["paused_reason"]:
                        return
                    with mutex:
                        previous = records.get(identifier)
                    reservations = [item for item in budget.read()["reservations"] if item["query_id"] == identifier]
                    represented = (previous.get("mapper_receipts") or [{}])[-1].get("attempt_id") if previous else None
                    if previous is None or (previous["status"] != "completed" and reservations
                            and (not represented or reservations[-1].get("attempt_id") != represented)):
                        previous = recover(row)
                        if budget.read()["paused_reason"]:
                            return
                    if previous and previous["status"] == "completed":
                        break
                    if previous and not _safe_retry(root, manifest, row, previous):
                        budget.pause("terminal_or_unaudited_model_error")
                        publish()
                        return
                    if resolver is None:
                        resolver = client.AstraCueResolver(model=MODEL, reasoning_effort=EFFORT, cache_dir=_cache(root, row, "fresh"),
                                                           max_launches=40, timeout_s=180)
                    reservation = budget.reserve(row)
                    if reservation is None:
                        publish()
                        return
                    with mutex:
                        active[identifier] = {"query_id": identifier, "shard_id": row["shard_id"], "started_at_utc": _now()}
                    publish(report=False)
                    before = len(resolver.receipts)
                    record = {"query_id": identifier, "fingerprint": _fingerprint(manifest, row), "origin": "fresh",
                              "started_at_utc": reservation["reserved_at_utc"]}
                    started = time.monotonic()
                    try:
                        prediction = resolver(row["request"])
                        record.update(status="completed", prediction=prediction, score=source.score(prediction, row["contract"], manifest["case_options"]))
                    except (OSError, RuntimeError, ValueError) as error:
                        kind = old._error_kind(error, resolver.receipts[before:], resolver)
                        record.update(status="error", error_kind=kind, error_type=type(error).__name__)
                    record.update(finished_at_utc=_now(), elapsed_seconds=round(time.monotonic() - started, 6),
                                  mapper_receipts=deepcopy(resolver.receipts[before:]))
                    if len(record["mapper_receipts"]) == 1:
                        budget.bind(reservation["reservation_id"], record["mapper_receipts"][0])
                    if record["status"] == "completed":
                        try:
                            _validate_record(root, manifest, row, record)
                        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                            record.update(status="error", error_kind="completed_response_provenance_invalid")
                    if record["status"] == "error":
                        if record["error_kind"] in ("quota_exhausted", "authentication", "missing_credentials"):
                            budget.pause(record["error_kind"])
                        elif not _safe_retry(root, manifest, row, record):
                            budget.pause("terminal_or_unaudited_model_error")
                    save(row, record)
                    if record["status"] == "completed":
                        break

        def guarded_worker(shard):
            try:
                worker(shard)
            except Exception:
                budget.pause("worker_exception")
                publish()
                raise

        def heartbeat():
            while not finished.wait(30):
                publish(report=False)

        publish()
        if not budget.read()["paused_reason"]:
            thread = threading.Thread(target=heartbeat, name="bulk-heartbeat", daemon=True)
            thread.start()
            try:
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="astra-text") as executor:
                    futures = [executor.submit(guarded_worker, shard) for shard in partition(rows)]
                    for future in futures:
                        try:
                            future.result()
                        except Exception:
                            budget.pause("worker_exception")
                            publish()
            finally:
                finished.set()
                thread.join(timeout=1)
        finished.set()
        # Recheck frozen sources/code and every completed raw response at the end.
        _load(root)
        final_records = _records(root, manifest, rows)
        if _audit_admissions(root, manifest, rows, final_records, budget.read()):
            budget.pause("unresolved_reserved_attempt")
        return publish()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("prepare")
    command.add_argument("--study", required=True)
    command.add_argument("--pilot-output", required=True)
    command.add_argument("--gate", required=True)
    command.add_argument("--output", required=True)
    command = sub.add_parser("run")
    command.add_argument("--output", required=True)
    command.add_argument("--workers", type=int, default=4)
    command.add_argument("--min-ram-gib", type=float, default=2)
    command.add_argument("--timeout", type=float, default=180)
    command.add_argument("--resume-paused", action="store_true")
    command = sub.add_parser("inspect")
    command.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.study, args.pilot_output, args.gate, args.output)
    elif args.command == "run":
        result = run(args.output, workers=args.workers, min_ram_gib=args.min_ram_gib, timeout_s=args.timeout, resume_paused=args.resume_paused)
    else:
        result = inspect(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
