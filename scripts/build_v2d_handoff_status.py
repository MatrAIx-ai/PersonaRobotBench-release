#!/usr/bin/env python3
"""Reconcile the 700-ID handoff from immutable contributor evidence, without runs.

This is an evidence inventory, not an evaluation or a success-rate calculation.
The pinned sources and copies in inputs/ make later regeneration reviewable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import re
import subprocess


SOURCES = {
    "baseline": ("dbabef1832ae80ac9b7176bb45c6f0d41c29a013", "reports/unified_run_20261109/integration_status.csv"),
    "lixin": ("b10580d11bd3762347ca9a562687db9772725deb", "reports/v2d_tasks/results_lixin_b14_b04_b08.csv"),
    "lixin_previous": ("dbabef1832ae80ac9b7176bb45c6f0d41c29a013", "reports/v2d_tasks/results_lixin_b14_b04_b08.csv"),
    "b07": ("24bb2324b3227b9745f67529930c9ca41c9e83e1", "reports/v2d_tasks/b07_delivery_20261109/milestone12/per_id.csv"),
    "b07_final": ("24bb2324b3227b9745f67529930c9ca41c9e83e1", "reports/v2d_tasks/b07_delivery_20261109/milestone13/summary.json"),
    "b10": ("beffd2f09354d78baf9e0d540fe37986009bd979", "reports/gait3d_b10_astra_trials.json"),
    "b10_calibration": ("beffd2f09354d78baf9e0d540fe37986009bd979", "reports/gait3d_b10_source_persona_calibration.json"),
}


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args])


def csv_rows(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text)))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def dump(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def normalize(value: str) -> str:
    """A mixed-persona row is mixed; a lack of evaluation is never a failure."""
    value = value.strip()
    if value == "FAILED_POLICY":
        return "FAIL"
    if "PASS" in value and "FAIL" in value:
        return "MIXED"
    if value == "PASS_SCOPED":
        return "PASS_SCOPED"
    if value == "PASS" or value == "A PASS; B PASS":
        return "PASS"
    return value


def grouped(rows: list[dict], key: str) -> list[dict]:
    result = []
    for name in sorted({r[key] for r in rows}):
        group = [r for r in rows if r[key] == name]
        task = Counter(r["task_outcome"] for r in group)
        physical = Counter(r["physical_outcome"] for r in group)
        persona = Counter(r["source_persona_outcome"] for r in group)
        result.append({
            key: name, "owner": "; ".join(sorted({r["owner"] for r in group})),
            "samples": len(group), "task_pass": task["PASS"], "task_fail": task["FAIL"],
            "task_mixed": task["MIXED"],
            "task_other": len(group) - sum(task[x] for x in ("PASS", "FAIL", "MIXED")),
            "physical_pass": physical["PASS"], "physical_pass_scoped": physical["PASS_SCOPED"],
            "physical_limited_runtime_health": physical["LIMITED_RUNTIME_HEALTH"],
            "source_persona_pass": persona["PASS"],
            "source_persona_claim_withheld_query_leakage": persona["UNVERIFIED_QUERY_LEAKAGE"],
            "updated_evidence_rows": sum(r["evidence_updated"] == "True" for r in group),
            "changed_outcome_rows": sum(r["outcomes_changed"] == "True" for r in group),
            "task_outcome_counts": json.dumps(dict(sorted(task.items()))),
            "physical_outcome_counts": json.dumps(dict(sorted(physical.items()))),
            "source_persona_outcome_counts": json.dumps(dict(sorted(persona.items()))),
        })
    return result


def build(repo: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "inputs"
    inputs.mkdir(exist_ok=True)
    (inputs / ".gitattributes").write_text("# Preserve frozen contributor bytes and SHA-256 provenance.\n*.csv -text\n*.json -text\n", encoding="utf-8")
    source_text = {}
    source_manifest = {}
    for name, (sha, path) in SOURCES.items():
        data = git(repo, "show", f"{sha}:{path}")
        suffix = Path(path).suffix
        copy = inputs / (name + suffix)
        copy.write_bytes(data)
        source_text[name] = data.decode("utf-8")
        source_manifest[name] = {"commit": sha, "path": path,
                                 "sha256": hashlib.sha256(data).hexdigest(),
                                 "snapshot": str(copy.relative_to(out))}
    baseline = csv_rows(source_text["baseline"])
    assert len(baseline) == 700 and {int(r["clip_id"]) for r in baseline} == set(range(1, 701))
    rows = {int(r["clip_id"]): dict(r) for r in baseline}
    base = {int(r["clip_id"]): r for r in baseline}
    for row in rows.values():
        row.update({
            "validation_state": "INHERITED_CONTRIBUTOR_EVIDENCE_NOT_RERUN",
            "selection_policy": "Retain prior per-ID contributor assessment",
            "selected_persona": "See prior evidence scope",
            "evidence_updated": "False", "outcomes_changed": "False",
            "new_simulation_trials_this_audit": 0,
            "full_benchmark_acceptance": "NOT_ESTABLISHED",
            "baseline_task_outcome": row["task_outcome"],
            "baseline_physical_outcome": row["physical_outcome"],
            "baseline_source_persona_outcome": row["source_persona_outcome"],
            "baseline_evidence_scope": row["evidence_scope"],
            "baseline_remaining_work": row["remaining_work"],
            "baseline_integration_commit": row.pop("integration_commit", ""),
            "baseline_audit_artifact": row.pop("audit_artifact", ""),
            "validation_notes": "Inherited contributor evidence; not independently re-executed by this audit.",
        })
    previous_lixin = {int(r["clip_id"]): r for r in csv_rows(source_text["lixin_previous"])}
    lixin_changed = []
    for latest in csv_rows(source_text["lixin"]):
        number = int(latest["clip_id"])
        row = rows[number]
        assert row["batch"] in {"B04", "B08", "B14"}
        changed = latest != previous_lixin[number]
        if changed:
            lixin_changed.append(number)
        row.update({
            "branch": "lixin/v2d-round2-final37", "head_commit": SOURCES["lixin"][0], "pr": "68",
            "task_outcome": normalize(latest["task_success"]), "task_reported": latest["task_success"],
            "physical_outcome": normalize(latest["physical_quality"]), "physical_reported": latest["physical_quality"],
            "source_persona_outcome": normalize(latest["source_persona_success"]),
            "source_persona_reported": latest["source_persona_success"],
            "astra_status": latest["astra_status"], "source_table_path": ":".join(SOURCES["lixin"]),
            "evidence_path": latest["evidence_path"], "replay_path": latest["replay_path"],
            "raw_evidence_path": latest["evidence_path"],
            "evidence_scope": latest["task_package"] + "; exact scoped criteria/embodiment in current_scope_report_path; source persona not evaluated",
            "current_scope_report_path": SOURCES["lixin"][0] + f":reports/v2d_tasks/clip_{number}.md",
            "remaining_work_current": latest["remaining_issue"],
            "evidence_updated": str(changed),
            "outcome_provenance": "PR68_CONTRIBUTOR_TABLE_NO_NEW_LOCAL_TRIALS",
            "validation_state": "UPDATED_CONTRIBUTOR_SUMMARY_NOT_RERUN" if changed else "INHERITED_CONTRIBUTOR_SUMMARY_NOT_RERUN",
            "selection_policy": "Latest PR68 per-ID row, retaining MIXED if persona A and B disagree",
            "validation_notes": "Summary and clip reports committed; listed raw outputs are contributor-local. PASS_SCOPED remains scoped. No source-persona success claimed.",
        })
    for latest in csv_rows(source_text["b07"]):
        number = int(latest["id"])
        row = rows[number]
        assert row["batch"] == "B07"
        row.update({
            "branch": "zongtan/b07-delivery-audit-20261109", "head_commit": SOURCES["b07"][0], "pr": "66",
            "task_outcome": latest["Task"], "task_reported": latest["Task"],
            "physical_outcome": latest["PhysicalQuality"], "physical_reported": latest["PhysicalQuality"],
            "source_persona_outcome": latest["Persona"], "source_persona_reported": latest["Persona"],
            "source_table_path": ":".join(SOURCES["b07"]),
            "evidence_path": "reports/v2d_tasks/b07_delivery_20261109/",
            "evidence_updated": "True", "outcome_provenance": "PR66_RECONCILED_NEGATIVE_DELIVERY_NO_NEW_LOCAL_TRIALS",
            "validation_state": "COMMITTED_EVIDENCE_SUMMARIES_NOT_RERUN",
            "remaining_work_current": f"Task: {latest['task_failed_checks']}; physical: {latest['physical_failed_checks']}; persona: {latest['persona_gap']}",
            "validation_notes": "Milestone12 per-ID assessment and milestone13 final delivery count50; six delivery flags were pending at milestone12. Raw private traces/assets not transferred by these reports; failures retained.",
        })
    b10 = json.loads(source_text["b10"])
    b10_commit = SOURCES["b10"][0]
    b10_paths = set(git(repo, "ls-tree", "-r", "--name-only", b10_commit,
                        "data/isaac/gait3d_b10_stepping").decode().splitlines())
    selected = {}
    attempts = []
    for record in b10["attempts"]:
        number = record.get("video_id") or int(record["attempt"].split("_", 1)[0])
        assert rows[number]["batch"] == "B10"
        if record.get("persona") == "S":
            previous = selected.get(number)
            attempt_num = lambda item: int(re.search(r"attempt(\d+)", item["attempt"])[1])
            if previous is None or attempt_num(record) > attempt_num(previous):
                selected[number] = record
        source_sample = record.get("source_sample", "")
        delivered = (f"data/isaac/gait3d_b10_stepping/{source_sample}/{record['attempt']}"
                     if source_sample else "")
        attempts.append({
            "clip_id": number, "batch": "B10", "attempt": record["attempt"],
            "persona": record.get("persona", ""), "persona_kind": record.get("persona_kind", ""),
            "task_reported": record.get("task", ""), "persona_reported": record.get("persona_outcome", ""),
            "physical_reported": record.get("physics", ""),
            "status": record.get("status", record.get("autonomous_status", "")),
            "model_calls": record.get("model_calls", 0), "model": record.get("model", ""),
            "reasoning_effort": record.get("effort", ""), "seed": record.get("seed", ""),
            "execution_commit": record.get("commit", ""), "source_commit": b10_commit,
            "source_path": SOURCES["b10"][1], "raw_output_original": record["path"],
            "delivered_artifact_path": delivered,
            "committed_verification_present": str(delivered + "/verification.json" in b10_paths),
            "committed_replay_present": str(delivered + "/replay.mp4" in b10_paths),
            "failed_checks": json.dumps(record.get("failed_checks", [])),
            "usable_clean_holdout_persona_result": False,
            "limitations": "Fixed-pelvis authored stepping, runtime health only; historical S actor saw query-derived diagnostics; infrastructure records are not trials.",
        })
    assert set(selected) == {i for i, r in rows.items() if r["batch"] == "B10"}
    verification_checks = []
    for number, latest in selected.items():
        row = rows[number]
        delivered = f"data/isaac/gait3d_b10_stepping/{latest['source_sample']}/{latest['attempt']}"
        verification_path = delivered + "/verification.json"
        verification = json.loads(git(repo, "show", f"{b10_commit}:{verification_path}"))
        assert verification["clip_id"] == number
        assert verification["task_outcome"] == latest["task"]
        verification_checks.append({"clip_id": number, "path": verification_path,
                                    "task_matches_contributor_table": True})
        row.update({
            "branch": "chang/v2d_b10", "head_commit": b10_commit, "pr": "71",
            "task_outcome": latest["task"], "task_reported": latest["task"],
            "physical_outcome": "LIMITED_RUNTIME_HEALTH", "physical_reported": latest["physics"],
            "source_persona_outcome": "UNVERIFIED_QUERY_LEAKAGE", "source_persona_reported": latest["persona_outcome"],
            "astra_status": latest["inference_audit"], "evidence_scope": b10["scope"],
            "source_table_path": ":".join(SOURCES["b10"]), "evidence_path": verification_path,
            "raw_evidence_path": delivered,
            "replay_path": delivered + "/replay.mp4" if delivered + "/replay.mp4" in b10_paths else "",
            "outcome_provenance": "PR71_LATEST_S_EXPLORATORY_FIXED_PELVIS_NO_NEW_LOCAL_TRIALS",
            "validation_state": "COMMITTED_TASK_VERIFICATION_MATCHED_SOURCE_PERSONA_WITHHELD",
            "selection_policy": "Latest completed S attempt per ID, not best A/B/S score; all old attempts retained in updated_attempts.csv",
            "selected_persona": "S (same-user history proxy; historical leakage)", "evidence_updated": "True",
            "remaining_work_current": "Rerun with query diagnostics removed from actor; add independent physical-quality checks; render S replays. Free-base locomotion/source-motion fidelity unvalidated.",
            "validation_notes": "S report48PASS/2FAIL is exploratory: actor received query-derived human_reference. Physical PASS only indicates no runtime exception. Calibration true acceptance0.44/wrong-user0.3217/AUC0.6233. Fixed-pelvis stepping is not walking. No historical outcome retroactively repaired.",
        })
    fields = ("task_outcome", "physical_outcome", "source_persona_outcome")
    comparisons = []
    for number, row in rows.items():
        changed = [f for f in fields if row[f] != base[number][f]]
        row["outcomes_changed"] = str(bool(changed))
        row["joint_reported_task_physical_source_persona_pass"] = str(all(row[f] == "PASS" for f in fields))
        row["remaining_work"] = row["remaining_work_current"]
        categories = []
        if row["task_outcome"] == "FAIL":
            categories.append("TASK_FAIL")
        elif row["task_outcome"] == "MIXED":
            categories.append("TASK_MIXED_PERSONA_CONDITIONS")
        elif row["task_outcome"] != "PASS":
            categories.append("TASK_" + row["task_outcome"])
        if row["physical_outcome"] != "PASS":
            categories.append("PHYSICAL_" + row["physical_outcome"])
        if row["source_persona_outcome"] != "PASS":
            categories.append("SOURCE_PERSONA_" + row["source_persona_outcome"])
        row["remaining_problem_categories"] = ";".join(categories)
        if changed or row["evidence_updated"] == "True":
            comparisons.append({"clip_id": number, "batch": row["batch"],
                                "evidence_updated": row["evidence_updated"],
                                "changed_outcome_fields": ";".join(changed),
                                **{f"before_{f}": base[number][f] for f in fields},
                                **{f"after_{f}": row[f] for f in fields},
                                "source_commit": row["head_commit"], "source_path": row["source_table_path"]})
    ordered = [rows[i] for i in sorted(rows)]
    batches = grouped(ordered, "batch")
    datasets = grouped(ordered, "dataset")
    assert len(batches) == 14 and all(b["samples"] == 50 for b in batches)
    assert len(datasets) == 7 and all(d["samples"] == 100 for d in datasets)
    write_csv(out / "sample_status.csv", ordered)
    write_csv(out / "batch_summary.csv", batches)
    write_csv(out / "dataset_summary.csv", datasets)
    write_csv(out / "comparison.csv", comparisons)
    write_csv(out / "updated_attempts.csv", attempts)
    report = {
        "schema": "v2d-handoff-status/1.0", "snapshot_date": "2026-11-11",
        "samples": 700, "unique_clip_ids": 700, "batch_sizes": {x["batch"]: x["samples"] for x in batches},
        "source_manifest": source_manifest, "new_model_calls": 0, "new_simulation_trials": 0,
        "interpretation": "Current evidence inventory across heterogeneous scopes, not pooled success rates. Historical contributor evidence is not independent execution here.",
        "latest_counts": {f: dict(sorted(Counter(r[f] for r in ordered).items())) for f in fields},
        "previous_counts": {f: dict(sorted(Counter(r[f] for r in baseline).items())) for f in fields},
        "lixin_changed_unique_ids": lixin_changed, "lixin_changed_unique_id_count": len(lixin_changed),
        "lixin_newly_assessed_unique_id_count": sum(previous_lixin[i]["task_success"] == "NOT_EVALUATED" for i in lixin_changed),
        "b10_selected_S_reported": dict(Counter(r["task"] for r in selected.values())),
        "b10_all_attempt_records": len(attempts),
        "b10_actual_model_trials": sum(bool(r["task_reported"]) for r in attempts),
        "b10_infrastructure_records": sum(not r["task_reported"] for r in attempts),
        "b10_selected_verification_checks": verification_checks,
        "b10_source_persona_validation": "WITHHELD_QUERY_DIAGNOSTICS_EXPOSED_TO_ACTOR",
        "b10_physical_quality_validation": "LIMITED_RUNTIME_HEALTH_NOT_INDEPENDENT_PHYSICAL_CHECK",
        "b10_calibration": {k: json.loads(source_text["b10_calibration"])[k] for k in ("true_acceptance", "wrong_user_acceptance", "auc")},
        "b07_final_delivery_count": json.loads(source_text["b07_final"])["evaluation_delivery_count"],
        "b07_all_results_remain_negative": True,
        "evidence_updated_rows": sum(r["evidence_updated"] == "True" for r in ordered),
        "outcome_changed_rows": sum(r["outcomes_changed"] == "True" for r in ordered),
    }
    dump(out / "reconciliation.json", report)
    lines = ["# V2D 700-sample evidence handoff — 2026-11-11", "",
             "This reconciles immutable contributor records; it launches no model or simulator. Counts describe sample-level evidence across different task/embodiment scopes and are **not a pooled success rate**.", "",
             "## Files", "",
             "- `sample_status.csv`: exactly700 unique IDs; current assessment, raw reported labels, baseline labels, owner, source commit/path, limitations.",
             "- `batch_summary.csv`, `dataset_summary.csv`: aggregates computed from that table.",
             "- `comparison.csv`: every evidence or outcome change against the Nov9 integration snapshot.",
             "- `updated_attempts.csv`: all121 B10 attempt records, including failures and13 infrastructure records; these13 are not valid trials.",
             "- `reconciliation.json`, `inputs/`: pinned provenance, copied source tables and structural checks.", "",
             "## Latest batch inventory", "",
             "Physical PASS and PASS_SCOPED are shown separately; B10's50 runtime flags are not independent physical validation. Source-persona PASS below retains the prior scoped16 claims; none were independently rerun here.", "",
             "| Batch | Owner | Task PASS | FAIL | MIXED | Other | Physical PASS | Scoped PASS | Source-persona PASS |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines.extend(f"| {b['batch']} | {b['owner']} | {b['task_pass']} | {b['task_fail']} | {b['task_mixed']} | {b['task_other']} | {b['physical_pass']} | {b['physical_pass_scoped']} | {b['source_persona_pass']} |" for b in batches)
    lines += ["", "## What changed", "",
              "- PR68 (B04/B08/B14) updates35 distinct IDs:30 newly assessed IDs and5 rerun IDs. The PR's37 episodes are not37 unique samples. Clip119 has a failed A and passing B and is MIXED; do not cherry-pick B as a universal PASS. Unrun rows remain NOT_EVALUATED.",
              "- PR66 (B07) extends delivery/source coverage to all50 IDs. All50 task and physical outcomes remain FAIL; persona remains UNVERIFIED. The milestone12 pending delivery flags are historical; milestone13 records50 delivered. Raw private assets/traces still need owner transfer for independent reproduction.",
              "- PR71 (B10) adds same-user-history condition S, relabelled fixed-pelvis stepping in place. Latest completed S outcomes are48 task PASS/2 FAIL; all earlier A/B/S and infrastructure records remain in the attempt ledger. Reported S persona48PASS/2FAIL is withheld from validated persona counts because query-derived diagnostics reached the historical actor. Future prompt fixes cannot retroactively validate these runs.",
              "- B10 physical PASS means runtime completed without exception, not an independent contact/penetration/balance audit. All50 are LIMITED_RUNTIME_HEALTH. S replay videos are absent. Held-out human-history calibration is weak (true acceptance44%, wrong-user32.17%, AUC0.6233). No free-base walking or source-motion reconstruction success is implied.",
              "- Other batches inherit the prior evidence snapshot. Source-persona fields describe released metadata or measured history, never guessed demographics; designed A/B labels remain separate.", "",
              "## Status interpretation", "",
              "PASS/FAIL are actual contributor-reported checker outcomes within the stated scope. MIXED means persona conditions disagree. NOT_EVALUATED, BLOCKED, ON_HOLD and pending review are not failed trials. Physical PASS_SCOPED, FINITE_STATE_ONLY and LIMITED_RUNTIME_HEALTH cannot be used as full-robot physical acceptance. UNVERIFIED_QUERY_LEAKAGE records exploratory persona claims needing clean reruns. Full benchmark acceptance remains NOT_ESTABLISHED.", "",
              "## Regenerate", "", "```bash", "python3 scripts/build_v2d_handoff_status.py", "```", "",
              "The script reads fixed Git commits from SOURCES; it never fetches branches, changes source files, runs inference, or reads credentials. Run in a repository retaining those commits. The packaged source-table copies allow readers to inspect provenance without invoking Git.", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("reports/v2d_handoff_20261111"))
    args = parser.parse_args()
    out = args.output if args.output.is_absolute() else args.repo / args.output
    result = build(args.repo, out)
    print(json.dumps({k: result[k] for k in ("samples", "latest_counts", "evidence_updated_rows", "outcome_changed_rows")}, indent=2))


if __name__ == "__main__":
    main()
