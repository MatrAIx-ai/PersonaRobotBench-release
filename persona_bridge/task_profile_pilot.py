"""Frozen-cohort task-persona pilots with audited, low-effort Astra inference.

Preparation and inference are separate commands: labels and request bytes are
fixed before any model call. Original profiles and historical outputs are read
only. Public reports contain aggregates; user records and raw events are private.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import time
import uuid


def now():
    return datetime.now(timezone.utc).isoformat()


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_bytes(json.dumps(value, sort_keys=True, indent=2,
                                         ensure_ascii=False, allow_nan=False).encode() + b"\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def wilson(success, count):
    if not count:
        return None
    z = 1.959963984540054
    p = success / count
    den = 1 + z*z/count
    mid = (p + z*z/(2*count)) / den
    half = z*math.sqrt(p*(1-p)/count + z*z/(4*count*count)) / den
    return [max(0.0, mid-half), min(1.0, mid+half)]


def proportion(success, count):
    return {"correct": success, "total": count,
            "rate": success/count if count else None,
            "wilson_95_ci": wilson(success, count)}


def summarize(rows, records):
    arms = {}
    for arm in sorted({row["arm"] for row in rows}):
        subset = [row for row in rows if row["arm"] == arm]
        completed = [(row, records[row["query_id"]]) for row in subset
                     if records.get(row["query_id"], {}).get("status") == "completed"]
        errors = sum(records.get(row["query_id"], {}).get("status") == "error" for row in subset)
        counts = Counter(record["prediction"]["persona"] for _, record in completed)
        clarified = sum(record["prediction"]["needs_clarification"] for _, record in completed)
        gold = [(row, record) for row, record in completed
                if row["contract"].get("expected_persona") is not None]
        right = sum(record["prediction"]["persona"] == row["contract"]["expected_persona"]
                    for row, record in gold)
        clarify_right = sum(record["prediction"]["needs_clarification"]
                            == row["contract"]["expected_clarification"] for row, record in completed)
        matrix, by_persona = {}, {}
        for label in sorted({row["contract"]["expected_persona"] for row, _ in gold}):
            group = [(row, record) for row, record in gold if row["contract"]["expected_persona"] == label]
            matrix[label] = dict(Counter(record["prediction"]["persona"] for _, record in group))
            by_persona[label] = proportion(sum(record["prediction"]["persona"] == label
                                               for _, record in group), len(group))
        arms[arm] = {"selected": len(subset), "completed": len(completed), "errors": errors,
                     "pending": len(subset)-len(completed)-errors,
                     "predictions": dict(counts), "clarification": proportion(clarified, len(completed)),
                     "clarification_decision_accuracy": proportion(clarify_right, len(completed)),
                     "persona_accuracy": proportion(right, len(gold)) if gold else None,
                     "by_persona": by_persona, "confusion_matrix": matrix,
                     "unlabeled_frozen_base": not bool(gold)}
        if not gold:
            arms[arm]["unsupported_definite_choice"] = proportion(len(completed)-clarified, len(completed))
    complete_records = [record for record in records.values() if record["status"] == "completed"]
    usage = Counter()
    for record in records.values():
        receipt = record.get("receipt") or {}
        if not receipt.get("cache_hit"):
            usage.update(receipt.get("usage") or {})
    durations = [record["duration_s"] for record in complete_records]
    return {"arms": arms, "completed": len(complete_records),
            "errors": sum(record["status"] == "error" for record in records.values()),
            "total": len(rows), "pending": len(rows)-len(records),
            "model": "gpt-6-astra", "reasoning_effort": "low", "task_id": 2,
            "new_cli_launches": sum((record.get("receipt") or {}).get("launches", 0) for record in records.values()),
            "token_usage": dict(usage), "median_query_seconds": statistics.median(durations) if durations else None,
            "new_robot_executions": 0, "new_simulator_runs": 0,
            "internal_api_retries_verified": False,
            "interpretation": "Task 2 extension accuracy uses newly authored, frozen task-specific labels. The frozen-only arm measures appropriate clarification; it has no Task 2 A/B gold."}


def prepare(args):
    from .task_profile_dataset import build_dataset
    out = args.out.resolve()
    if (out/"manifest.json").exists():
        raise ValueError("Prepared dataset already exists; use a new output directory")
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (out/"private").mkdir(exist_ok=True, mode=0o700)
    manifest, rows = build_dataset(args.source, args.repo_root, task_id=2,
                                   arms=tuple(args.arm or ("frozen_only",)), n=args.users, seed=args.seed)
    pool = manifest.pop("task2_label_pool", None)
    pool_path = out/"private/task2_label_pool.json"
    if pool is not None:
        write_json(pool_path, pool)
    rows_path = out/"private/rows.jsonl"
    rows_path.write_bytes(b"".join(encoded(row)+b"\n" for row in rows))
    os.chmod(rows_path, 0o600)
    manifest.update(protocol="task-profile-pilot/1.0", prepared_at_utc=now(),
                    source_rows_file=str(args.source.resolve()), source_rows_sha256=file_digest(args.source),
                    rows_sha256=file_digest(rows_path), selected_queries=len(rows),
                    task2_label_pool_sha256=file_digest(pool_path) if pool is not None else None,
                    implementation_sha256={name: file_digest(Path(__file__).with_name(name))
                                           for name in ("task_profile_dataset.py", "task_profile_astra.py", "task_profile_pilot.py")})
    write_json(out/"manifest.json", manifest)
    print(json.dumps({"prepared_queries": len(rows), "output": str(out),
                      "arms": dict(Counter(row["arm"] for row in rows))}, ensure_ascii=False), flush=True)


def available_ram_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])/(1024*1024)
    raise RuntimeError("Cannot read available RAM")


def run(args):
    from .task_profile_astra import AstraTaskProfileResolver, validate_request, verify_saved_attempt
    out = args.out.resolve()
    manifest = json.loads((out/"manifest.json").read_text())
    rows_path = out/"private/rows.jsonl"
    if file_digest(rows_path) != manifest["rows_sha256"]:
        raise ValueError("Prepared requests or contracts changed")
    if file_digest(manifest["source_rows_file"]) != manifest["source_rows_sha256"]:
        raise ValueError("Frozen source cohort changed")
    for name, expected in manifest["implementation_sha256"].items():
        if file_digest(Path(__file__).with_name(name)) != expected:
            raise ValueError("Implementation changed after dataset freeze: " + name)
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    for row in rows:
        validate_request(row["request"])
    private = out/"private"
    records_path = private/"records"
    records_path.mkdir(exist_ok=True, mode=0o700)
    runtime = out/"runtime"
    runtime.mkdir(exist_ok=True)
    import fcntl
    lock = (runtime/"run.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    records = {}
    for row in rows:
        path = records_path/(row["query_id"]+".json")
        if path.exists():
            record = json.loads(path.read_text())
            if record["request_sha256"] != digest(row["request"]):
                raise ValueError("Existing record does not match frozen request")
            records[row["query_id"]] = record
    admissions_path = runtime/"admissions.json"
    admissions = json.loads(admissions_path.read_text()) if admissions_path.exists() else {}
    for row in rows:
        if row["query_id"] in admissions and row["query_id"] not in records:
            raise ValueError("Unresolved previous admission; inspect its receipts before resuming")
    pending = [row for row in rows if row["query_id"] not in records]
    stop, reason = False, None
    started = time.monotonic()
    def on_signal(signum, frame):
        nonlocal stop, reason
        stop, reason = True, "signal_"+str(signum)
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    resolvers = [AstraTaskProfileResolver(codex_binary=args.codex_binary,
                 cache_dir=private/"cache"/str(index), timeout_s=args.timeout, max_launches=40)
                 for index in range(args.workers)]
    active = {}
    def one(row, index):
        resolver = resolvers[index]
        tick = time.monotonic()
        record = {"query_id": row["query_id"], "arm": row["arm"],
                  "request_sha256": digest(row["request"]), "started_at_utc": now(), "worker": index}
        try:
            prediction = resolver(row["request"])
            receipt = resolver.receipts[-1]
            record["receipt"] = receipt
            artifacts = verify_saved_attempt(row["request"], receipt, resolver.cache_dir)
            record.update(status="completed", prediction=prediction, receipt=receipt, verified_artifacts=artifacts)
        except Exception as error:
            record.update(status="error", error_kind=getattr(error, "kind", type(error).__name__),
                          error=str(error), receipt=getattr(error, "receipt", None) or record.get("receipt"))
        record.update(finished_at_utc=now(), duration_s=round(time.monotonic()-tick, 6))
        write_json(records_path/(row["query_id"]+".json"), record)
        return record
    def progress(state):
        summary = summarize(rows, records)
        summary.update(status=state, state=state, runner_pid=os.getpid(), heartbeat_at_utc=now(),
                       active_queries=[{"query_id": row["query_id"], "worker": index}
                                       for row, index in active.values()], paused_reason=reason,
                       min_available_ram_gib=args.min_ram_gib, workers=args.workers,
                       elapsed_seconds=round(time.monotonic()-started, 2))
        write_json(out/"progress.json", summary)
        write_json(out/"report.json", summary)
        return summary
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while pending or active:
            if time.monotonic()-started > args.wall_seconds:
                stop, reason = True, "pilot_wall_clock_limit"
            free = set(range(args.workers)) - {index for _, index in active.values()}
            ram = available_ram_gib()
            if not stop and ram >= args.min_ram_gib:
                for index in sorted(free):
                    if not pending:
                        break
                    if len(admissions) >= args.admission_cap:
                        stop, reason = True, "admission_cap"
                        break
                    row = pending.pop(0)
                    admissions[row["query_id"]] = {"reserved_at_utc": now(), "worker": index,
                                                   "request_sha256": digest(row["request"])}
                    write_json(admissions_path, admissions)
                    active[pool.submit(one, row, index)] = (row, index)
            state = "stopping" if stop else "running" if active else "waiting_for_memory"
            progress(state)
            if not active:
                if stop:
                    break
                time.sleep(2)
                continue
            ready, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED)
            for future in ready:
                row, index = active.pop(future)
                record = future.result()
                records[row["query_id"]] = record
                print(json.dumps({"query_id": row["query_id"], "arm": row["arm"],
                                  "status": record["status"], "prediction": record.get("prediction"),
                                  "error_kind": record.get("error_kind")}), flush=True)
                if record.get("error_kind") == "quota_exhausted":
                    stop, reason = True, "quota_exhausted"
    summary = progress("completed" if not pending and not active else "paused")
    summary["source_rows_unchanged_after_run"] = file_digest(manifest["source_rows_file"]) == manifest["source_rows_sha256"]
    write_json(out/"report.json", summary)
    print(json.dumps({"status": summary["status"], "completed": summary["completed"],
                      "errors": summary["errors"], "pending": summary["pending"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--repo-root", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--users", type=int, default=20)
    prep.add_argument("--seed", type=int, default=20261109)
    prep.add_argument("--arm", action="append", choices=("frozen_only", "task2_extension"))
    runner = subs.add_parser("run")
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--codex-binary", required=True)
    runner.add_argument("--workers", type=int, choices=(1, 2), default=2)
    runner.add_argument("--min-ram-gib", type=float, default=2)
    runner.add_argument("--timeout", type=float, default=180)
    runner.add_argument("--wall-seconds", type=float, default=1800)
    runner.add_argument("--admission-cap", type=int, choices=range(1, 41), default=40)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else run)(args)


if __name__ == "__main__":
    main()
