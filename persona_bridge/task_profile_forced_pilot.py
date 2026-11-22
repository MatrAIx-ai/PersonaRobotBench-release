"""Fixed-input, one-shot forced native-persona classification; no clarification."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import signal
import statistics
import time
from .task_profile_pilot import now, digest, file_digest, write_json, proportion, available_ram_gib


def summarize(rows, records):
    arms = {}
    for arm in sorted({row["arm"] for row in rows}):
        selected = [row for row in rows if row["arm"] == arm]
        complete = [(row, records[row["query_id"]]) for row in selected
                    if records.get(row["query_id"], {}).get("status") == "completed"]
        errors = sum(records.get(row["query_id"], {}).get("status") == "error" for row in selected)
        correct = sum(rec["prediction"]["persona"] == row["contract"]["expected_persona"] for row, rec in complete)
        confusion = {}
        by_persona = {}
        for label in sorted({row["contract"]["expected_persona"] for row in selected}):
            group = [(row, rec) for row, rec in complete if row["contract"]["expected_persona"] == label]
            confusion[label] = dict(Counter(rec["prediction"]["persona"] for _, rec in group))
            by_persona[label] = proportion(sum(rec["prediction"]["persona"] == label for _, rec in group), len(group))
        families = {}
        for family in sorted({row["contract"].get("evidence_family", "unspecified") for row in selected}):
            group = [(row, rec) for row, rec in complete if row["contract"].get("evidence_family", "unspecified") == family]
            families[family] = proportion(sum(rec["prediction"]["persona"] == row["contract"]["expected_persona"] for row, rec in group), len(group))
        arms[arm] = {"selected": len(selected), "completed": len(complete), "errors": errors,
                     "pending": len(selected)-len(complete)-errors,
                     "top1_accuracy": proportion(correct, len(complete)),
                     "strict_top1_accuracy": proportion(correct, len(complete)+errors),
                     "predictions": dict(Counter(rec["prediction"]["persona"] for _, rec in complete)),
                     "confidence": dict(Counter(rec["prediction"]["confidence"] for _, rec in complete)),
                     "by_persona": by_persona, "by_evidence_family": families, "confusion_matrix": confusion}
    completed = [(row, records[row["query_id"]]) for row in rows
                 if records.get(row["query_id"], {}).get("status") == "completed"]
    correct = sum(rec["prediction"]["persona"] == row["contract"]["expected_persona"] for row, rec in completed)
    usage = Counter()
    for rec in records.values():
        receipt = rec.get("receipt") or {}
        if not receipt.get("cache_hit"):
            usage.update(receipt.get("usage") or {})
    return {"protocol": "task-profile-forced-top1/1.0", "task_id": 2,
            "model": "gpt-6-astra", "reasoning_effort": "low", "arms": arms,
            "completed": len(completed), "errors": sum(r["status"] == "error" for r in records.values()),
            "pending": len(rows)-len(records), "total": len(rows),
            "overall_top1_accuracy": proportion(correct, len(completed)),
            "new_cli_launches": sum((r.get("receipt") or {}).get("launches", 0) for r in records.values()),
            "token_usage": dict(usage), "clarification_allowed": False, "additional_input_allowed": False,
            "fixed_input_one_shot": True, "internal_api_retries_verified": False,
            "median_query_seconds": statistics.median([r["duration_s"] for _, r in completed]) if completed else None,
            "new_robot_executions": 0, "new_simulator_runs": 0,
            "interpretation": "Every fixed request must select a native persona. Ambiguous-input accuracy is agreement with frozen latent labels, reported separately from publicly identifiable conditions."}


def run(args):
    from .task_profile_forced_astra import AstraForcedTaskProfileResolver, validate_request, validate_response, verify_saved_attempt
    from .global_profile_pool import load_global_pool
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
    global_manifest, profiles = load_global_pool(manifest["global_profile_pool_dir"])
    by_user = {p["user_id"]: p for p in profiles}
    if file_digest(Path(manifest["global_profile_pool_dir"])/"manifest.json") != manifest["global_profile_manifest_sha256"]:
        raise ValueError("Shared global profile manifest changed")
    for row in rows:
        validate_request(row["request"])
        if digest(row["request"]["background"]) != by_user[row["user_id"]]["profile_sha256"]:
            raise ValueError("Task-specific request changed the shared global user profile")
        if row["contract"]["expected_persona"] not in row["request"]["case_options"]:
            raise ValueError("Frozen persona is outside the native task options")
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
            if record["status"] == "completed":
                cache = private/"cache"/str(record["worker"])
                verify_saved_attempt(row["request"], record["receipt"], cache)
                prediction = validate_response(record["prediction"], row["request"])
                saved = json.loads((cache/(record["receipt"]["cache_key"]+".response.json")).read_text())
                if prediction != saved:
                    raise ValueError("Saved prediction differs from audited model response")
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
    resolvers = [AstraForcedTaskProfileResolver(codex_binary=args.codex_binary,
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
    _, final_profiles = load_global_pool(manifest["global_profile_pool_dir"])
    summary["global_profiles_unchanged_after_run"] = all(
        p["profile_sha256"] == by_user[p["user_id"]]["profile_sha256"] for p in final_profiles)
    write_json(out/"report.json", summary)
    print(json.dumps({"status": summary["status"], "completed": summary["completed"],
                      "errors": summary["errors"], "pending": summary["pending"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--codex-binary", required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--min-ram-gib", type=float, default=2)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--wall-seconds", type=float, default=1800)
    parser.add_argument("--admission-cap", type=int, choices=range(1, 41), default=40)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
