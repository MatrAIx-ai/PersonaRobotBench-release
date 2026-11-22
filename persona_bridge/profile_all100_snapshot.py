"""Export an audited, explicitly unfinished snapshot without model calls."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import shutil
import tempfile

from .global_profile_pool import load_global_pool
from .profile_all100_astra import verify_saved_attempt
from .profile_all100_dataset import file_sha, read, sha


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def export_snapshot(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise ValueError("Snapshot destination already exists")
    manifest = read(source / "manifest.json")
    report = read(source / "report.json")
    if report["status"] != "paused" or report["active_queries"]:
        raise ValueError("Partial publication requires a paused queue with no active batches")
    if not 0 < report["completed"] < report["total"]:
        raise ValueError("Expected an unfinished experiment")
    report_digest = file_sha(source / "report.json")
    for name, digest in manifest["implementation_sha256"].items():
        if file_sha(Path(__file__).with_name(name)) != digest:
            raise ValueError("Pinned inference implementation changed: " + name)
    for name, key in [("private/batches.jsonl", "batches_sha256"),
                      ("private/frozen_user_task_labels.json", "labels_sha256")]:
        if file_sha(source / name) != manifest[key]:
            raise ValueError("Frozen experiment inputs changed: " + name)
    if file_sha(manifest["source_rows_file"]) != manifest["source_rows_sha256"]:
        raise ValueError("Original frozen profiles or Task 1 labels changed")
    if file_sha(Path(manifest["global_profile_pool_dir"]) / "manifest.json") != manifest["global_profile_manifest_sha256"]:
        raise ValueError("Global profile manifest changed")
    _, profiles = load_global_pool(manifest["global_profile_pool_dir"])
    by_user = {p["user_id"]: p for p in profiles}
    contracts = [json.loads(line) for line in (source / "private/batches.jsonl").read_text().splitlines()]
    labels = read(source / "private/frozen_user_task_labels.json")
    by_batch = {c["batch_id"]: c for c in contracts}
    if len(by_batch) != len(contracts):
        raise ValueError("Duplicate batch IDs")
    aliases = {}
    for contract in contracts:
        uid, condition = contract["user_id"], contract["condition"]
        alias = contract["batch_id"].removesuffix("-" + condition)
        if uid in aliases and aliases[uid] != alias:
            raise ValueError("Inconsistent anonymous user IDs")
        aliases[uid] = alias
        request = read(source / contract["request_path"])
        if (file_sha(source / contract["request_path"]) != contract["request_file_sha256"]
                or sha(request["background"]) != contract["profile_sha256"]
                or contract["profile_sha256"] != by_user[uid]["profile_sha256"]
                or contract["expected_personas"] != labels[uid]):
            raise ValueError("Frozen request/profile/label binding changed")
    if len(set(aliases.values())) != len(aliases):
        raise ValueError("Anonymous user IDs collide")

    records = {}
    for path in (source / "private/batch_records").glob("*.json"):
        record = read(path)
        bid = record["batch_id"]
        if bid not in by_batch or bid in records:
            raise ValueError("Unknown or duplicate saved batch")
        if record["status"] != "completed":
            raise ValueError("Resolve or explicitly account for saved batch errors before exporting")
        contract = by_batch[bid]
        if record["request_sha256"] != contract["request_sha256"]:
            raise ValueError("Saved batch belongs to another request")
        cache = source / "private/cache" / str(record["worker"])
        request = read(source / contract["request_path"])
        verify_saved_attempt(request, record["receipt"], cache)
        if record["predictions"] != read(cache / (record["receipt"]["cache_key"] + ".response.json")):
            raise ValueError("Saved predictions differ from verified model response")
        records[bid] = record

    totals = Counter()
    conditions = defaultdict(Counter)
    per_task = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    family_scores = defaultdict(lambda: defaultdict(Counter))
    per_user = defaultdict(dict)
    trial_fields = ("user_id", "task_id", "condition", "expected_persona", "predicted_persona",
                    "correct", "hri_family", "profile_sha256", "batch_id")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".partial-snapshot-", dir=destination.parent))
    try:
        with (staging / "trial_results.jsonl.gz").open("wb") as raw, gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, mtime=0) as stream, (
                staging / "batch_receipts.jsonl").open("w") as receipts:
            receipt_fields = ("attempt_id", "model", "reasoning_effort", "prompt_version", "request_sha256",
                              "response_sha256", "events_sha256", "stderr_sha256", "schema_sha256",
                              "instructions_sha256", "tool_events", "completed_turns", "agent_messages",
                              "launches", "cache_hit", "internal_retries_verified", "usage")
            for contract in contracts:
                bid = contract["batch_id"]
                if bid not in records:
                    continue
                record = records[bid]
                uid, condition = aliases[contract["user_id"]], contract["condition"]
                per_user[uid][condition] = {"correct": 0, "completed": 0}
                if set(record["predictions"]) != set(contract["expected_personas"]):
                    raise ValueError("Batch response task set differs from frozen contract")
                for tid, gold in sorted(contract["expected_personas"].items()):
                    predicted = record["predictions"][tid]
                    correct = int(predicted == gold)
                    family = contract["evidence_families"][tid]
                    values = (uid, int(tid), condition, gold, predicted, bool(correct), family,
                              contract["profile_sha256"], bid)
                    stream.write((json.dumps(dict(zip(trial_fields, values)), separators=(",", ":")) + "\n").encode())
                    for count in [totals, conditions[condition], family_scores[condition][family], per_user[uid][condition]]:
                        count["completed"] += 1
                        count["correct"] += correct
                    per_task[tid][condition][gold][predicted] += 1
                receipt = record["receipt"]
                proof = {k: receipt[k] for k in receipt_fields if k in receipt}
                receipts.write(json.dumps({"batch_id": bid, "condition": condition, "user_id": uid,
                    "attempt": record["attempt"], "started_at_utc": record["started_at_utc"],
                    "finished_at_utc": record["finished_at_utc"], "duration_s": record["duration_s"],
                    "request_sha256": contract["request_sha256"], "receipt": proof}, separators=(",", ":")) + "\n")
        computed = {name: {**dict(count), "errors": 0, "accuracy": count["correct"] / count["completed"]}
                    for name, count in conditions.items()}
        if (totals["completed"] != report["completed"] or totals["correct"] != report["correct"]
                or computed != report["conditions"] or report["errors"] != 0
                or len(records) != report["batches_completed"]):
            raise ValueError("Recomputed trial totals differ from saved report")
        for tid, groups in per_task.items():
            for condition, matrix in groups.items():
                actual = {g: dict(predictions) for g, predictions in matrix.items()}
                if actual != report["per_task"][tid]["conditions"][condition]["confusion_matrix"]:
                    raise ValueError("Recomputed task confusion matrix differs from saved report")
        paired = sum(set(v) == set(manifest["conditions"]) for v in per_user.values())
        summary = {"status": "incomplete", "execution_status": "paused_by_user", "completed_all_planned": False,
            "snapshot_at_utc": report["heartbeat_at_utc"], "protocol": manifest["protocol"],
            "model": report["model"], "reasoning_effort": report["reasoning_effort"],
            "planned_users": manifest["users"], "tasks": manifest["tasks"], "native_personas": manifest["native_personas"],
            "planned_decisions": report["total"], "completed_decisions": totals["completed"],
            "remaining_decisions": report["pending"], "completion_fraction": report["completed"] / report["total"],
            "errors": 0, "planned_batches": report["batches_total"], "completed_batches": len(records),
            "users_with_any_result": len(per_user), "users_with_both_conditions": paired,
            "correct_decisions": totals["correct"], "overall_accuracy": report["overall_accuracy"],
            "conditions": computed, "clarification_allowed": False, "additional_input_allowed": False,
            "profile_rewrites_during_inference": 0, "tasks_per_batch": manifest["tasks_per_batch"],
            "cli_launches_observed": report["cli_launches_observed"], "internal_api_retries_verified": False,
            "token_usage": report["token_usage"], "new_simulator_runs": 0,
            "inference_scope": "Frozen-profile/HRI to native task-persona classification",
            "sampling_scope": f"Partial results in original queue order; {paired} users paired, {len(per_user)-paired} with one condition",
            "hri_provenance": manifest["hri_provenance"], "new_label_provenance": manifest["new_labels"],
            "task1_task2_labels_preserved": True}
        write_json(staging / "summary.json", summary)
        write_json(staging / "per_task.json", {"status": "incomplete", "tasks": report["per_task"]})
        write_json(staging / "per_user.json", {"status": "incomplete", "users": dict(per_user)})
        write_json(staging / "per_hri_family.json", {"status": "incomplete", "conditions": {
            condition: {family: {**dict(count), "accuracy": count["correct"] / count["completed"]}
                        for family, count in families.items()} for condition, families in family_scores.items()}})
        write_json(staging / "task_catalog.json", read(source / "private/public_task_catalog.json"))
        write_json(staging / "audit.json", {"passed": True, "scope": "Completed subset and frozen request bindings",
            "completed_batches_verified_against_raw_artifacts": len(records), "completed_decisions_recomputed": totals["completed"],
            "all_frozen_request_bindings_verified": len(contracts), "shared_profiles_verified": len(profiles),
            "all_conditions_and_task_confusion_matrices_match_saved_report": True,
            "inference_calls_during_export": 0, "report_unchanged_during_export": file_sha(source / "report.json") == report_digest,
            "source_manifest_sha256": file_sha(source / "manifest.json"), "source_report_sha256": report_digest,
            "frozen_batches_sha256": manifest["batches_sha256"], "frozen_labels_sha256": manifest["labels_sha256"],
            "implementation_sha256": manifest["implementation_sha256"],
            "raw_artifact_location": "Retained in the original private run directory; hash receipts are exported"})
        if file_sha(source / "report.json") != report_digest:
            raise ValueError("Source report changed during export")
        lines = ["# Astra Low, 100 tasks: INCOMPLETE / PAUSED", "",
            f"Snapshot: **{summary['completed_decisions']:,} / {summary['planned_decisions']:,} decisions ({100*summary['completion_fraction']:.2f}%)**; **0 execution errors**.", "",
            f"Saved {len(records):,} completed batches. {len(per_user)} users have results; {paired} have both conditions. All 100 tasks have partial coverage. The remaining {summary['remaining_decisions']:,} decisions await an explicit resume instruction.", "",
            "| HRI condition | Correct | Completed | Frozen-label agreement |", "|---|---:|---:|---:|"]
        for name, count in sorted(computed.items()):
            lines.append(f"| {name} | {count['correct']:,} | {count['completed']:,} | {100*count['accuracy']:.2f}% |")
        lines += ["", f"Overall agreement on completed decisions: **{100*summary['overall_accuracy']:.2f}%**.", "",
            "The contextual condition supplies a native-behavior-derived accepted episode alongside scoped distractors. The ambiguous condition supplies missing evidence or unresolved alternatives. Task 2 retains its previously frozen indirect-event HRI. Report both conditions separately when interpreting the aggregate.", "",
            "## Protocol", "",
            "One frozen 1,000-user global profile pool is shared across all 100 tasks. Task-local HRI and native persona options were frozen before inference. Each CLI batch contains one user, one HRI condition and 100 tasks, returning 100 native labels. Astra uses low reasoning, with clarification and additional input disabled. CLI launches are audited; underlying API retries remain unverified.", "",
            "Task 1 and Task 2 retain their existing labels. Task 3–100 use balanced synthetic task-local behavior labels authored before calls. Scope: persona classification. New simulator/robot-policy rollouts: **0**. Coverage follows original queue order; these values describe the completed subset.", "",
            "## Files", "",
            "- `summary.json`: incomplete/paused state, coverage and condition totals.",
            "- `per_task.json`: all 100 task scores, persona scores and confusion matrices.",
            "- `trial_results.jsonl.gz`: every completed decision, with anonymous user ID, native target/prediction, HRI family, batch ID and frozen profile hash.",
            "- `per_user.json` and `per_hri_family.json`: user and evidence-condition breakdowns.",
            "- `batch_receipts.jsonl`: saved model/effort settings, raw artifact hashes, launch/turn counts, timestamps and usage for every completed batch.",
            "- `task_catalog.json`: the public instructions and native persona alternatives supplied to the mapper.",
            "- `audit.json`: read-only source/hash verification and recomputation of all exported scores.",
            "- `snapshot_manifest.json`: SHA-256 and byte size of each published file.", "",
            "Profile text, uncompleted users' target tables and raw CLI logs stay in the original run directory. Published rows use stable anonymous IDs. The benchmark run and its monitor remain paused.", "",
            "## Inspect and reproduce the export", "", "```python", "import gzip, json",
            "with gzip.open('trial_results.jsonl.gz', 'rt') as stream:",
            "    rows = [json.loads(line) for line in stream]", f"assert len(rows) == {summary['completed_decisions']}", "```", "",
            "```bash", "python -m persona_bridge.profile_all100_snapshot \\",
            "  --source /private/astra_low_all100_shared_batch_20261109 \\",
            "  --destination /path/to/a/new/snapshot", "```", "",
            "Full protocol and resume commands: [all100_batched_profile_mapping.md](../../../docs/all100_batched_profile_mapping.md).", ""]
        (staging / "README.md").write_text("\n".join(lines))
        files = {p.name: {"sha256": file_sha(p), "bytes": p.stat().st_size}
                 for p in sorted(staging.iterdir()) if p.is_file()}
        write_json(staging / "snapshot_manifest.json", {"status": "incomplete", "execution_status": "paused_by_user",
            "schema": "persona-all100-partial-snapshot/1.0", "completed_decisions": totals["completed"], "files": files})
        os.replace(staging, destination)
        return summary
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    summary = export_snapshot(args.source, args.destination)
    print(json.dumps({k: summary[k] for k in ("status", "execution_status", "completed_decisions", "planned_decisions", "errors")}))


if __name__ == "__main__":
    main()
