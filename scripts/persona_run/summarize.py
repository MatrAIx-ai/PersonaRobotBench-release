#!/usr/bin/env python3
"""Summarize explicit unified per-trial reports without running a model or simulator.

Directories select run.json only. Recovered reports must be passed explicitly.
Unknown checks retain null; duplicate aliases cannot inflate success counts.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

OUTCOMES = ("task_success", "persona_success", "physical_quality", "personalized_goal_state_success")
NON_EXECUTED = {"BLOCKED", "ERROR", "ABORTED", "PREPARED", "NOT_RUN", "MAPPING_ONLY", "SMOKE_ONLY"}
CSV_FIELDS = (
    "report", "subtask", "task_key", "clip_id", "task_id", "source_dataset", "source_user_id",
    "status", "execution_status", "valid_executions", "eligible_executions", *OUTCOMES,
    "duplicate_of", "excluded_reason", "failure_reason", "replay", "raw_metrics", "raw_evidence",
)


def read_json(path):
    def no_nonfinite(value):
        raise ValueError("Nonfinite JSON number: " + value)
    value = json.loads(Path(path).read_text(), parse_constant=no_nonfinite)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object: " + str(path))
    return value


def evidence_path(value, report):
    if not isinstance(value, str) or not value:
        return None
    path = Path(value).expanduser()
    return (path if path.is_absolute() else report.parent / path).resolve()


def normalize(path):
    report = Path(path).expanduser()
    if report.is_dir():
        report /= "run.json"
    report = report.resolve(strict=True)
    raw = read_json(report)
    if raw.get("subtask") not in ("task100", "v2d"):
        raise ValueError(f"Not a unified task100/v2d run report: {report}")
    for field in OUTCOMES:
        if raw.get(field) is not None and type(raw[field]) is not bool:
            raise ValueError(f"{field} must be boolean or null in {report}")
    count = raw.get("valid_executions")
    if type(count) is not int or count not in (0, 1):
        raise ValueError(f"Expected a per-trial valid_executions of 0 or 1 in {report}; aggregate reports are not inputs")
    metrics, evidence = raw.get("metrics", {}), raw.get("evidence", {})
    if not isinstance(metrics, dict) or not isinstance(evidence, dict):
        raise ValueError(f"metrics/evidence must be objects in {report}")
    if "valid_executions" in metrics and (type(metrics["valid_executions"]) is not int or metrics["valid_executions"] != count):
        raise ValueError(f"Conflicting valid execution counts in {report}")
    if raw.get("task_success") is False and raw.get("persona_success") is True:
        raise ValueError(f"Joint persona success contradicts task failure in {report}")
    status, execution = raw.get("status", "UNKNOWN"), raw.get("execution_status", "UNKNOWN")
    eligible = bool(count == 1 and execution == "EXECUTED" and status not in NON_EXECUTED)
    reason = "" if eligible else f"{status}/{execution}: no eligible executed trial"
    binding = raw.get("source_binding", {})
    if not isinstance(binding, dict):
        binding = {}
    protocol = evidence_path(evidence.get("protocol"), report)
    if not binding and protocol and protocol.is_file():
        # Only the recorded metadata file is consulted; source data are not read.
        candidate = read_json(protocol).get("source_binding", {})
        if isinstance(candidate, dict):
            binding = candidate
    clip, task = raw.get("clip_id"), raw.get("task_id")
    if raw["subtask"] == "v2d" and clip is None:
        raise ValueError(f"V2D report has no clip_id: {report}")
    key = "clip:" + str(clip) if raw["subtask"] == "v2d" else "task:" + str(task if task is not None else "unknown")
    # These describe one prepared/executed job, unlike scene paths, which are
    # shared by independent trials. Symlink aliases resolve to the same identity.
    identities = {str(report)}
    bound_job = False
    for name in ("recording", "protocol", "native_result", "execution", "verification"):
        resolved = evidence_path(evidence.get(name), report)
        if resolved:
            identities.add(str(resolved))
            bound_job = True
    # Standard recovery files share one run directory. Distinct flat exported
    # reports with separate execution bindings must remain independent.
    if not bound_job and report.name in ("run.json", "run_recovered.json"):
        identities.add("report-directory:" + str(report.parent))
    row = dict(report=str(report), subtask=raw["subtask"], task_key=key, clip_id=clip, task_id=task,
        source_dataset=binding.get("source_dataset"), source_user_id=binding.get("user_id", raw.get("user_id")),
        status=status, execution_status=execution, valid_executions=count, eligible_executions=int(eligible),
        **{field: raw.get(field) for field in OUTCOMES}, duplicate_of=None, excluded_reason=reason,
        failure_reason=raw.get("failure_reason", raw.get("reason", "")),
        replay=evidence.get("replay"), raw_metrics=metrics, raw_evidence=evidence)
    return row, identities


def percent(successes, total):
    return 100.0 * successes / total if total else None


def rates(rows):
    valid = [r for r in rows if r["eligible_executions"]]
    task = [r for r in valid if r["task_success"] is not None]
    persona = [r for r in task if r["persona_success"] is not None]
    physical = [r for r in valid if r["physical_quality"] is not None]
    combined = [r for r in valid if r["personalized_goal_state_success"] is not None]
    out = dict(valid_executions=len(valid))
    for name, cases, passed in (
        ("task", task, lambda r: r["task_success"] is True),
        ("source_persona", persona, lambda r: r["task_success"] is True and r["persona_success"] is True),
        ("physical", physical, lambda r: r["physical_quality"] is True),
        ("personalized_goal", combined, lambda r: r["personalized_goal_state_success"] is True),
    ):
        n = sum(passed(r) for r in cases)
        out[name] = dict(successful=n, valid=len(cases), rate_percent=percent(n, len(cases)))
    return out


def summarize(paths):
    rows, seen_paths, seen_evidence = [], {}, {}
    for path in paths:
        row, identities = normalize(path)
        duplicate = seen_paths.get(row["report"])
        if duplicate is None and row["eligible_executions"]:
            matches = {seen_evidence[i] for i in identities if i in seen_evidence}
            if matches:
                duplicate = min(matches)
                original = rows[duplicate]
                if any(row[field] != original[field] for field in OUTCOMES):
                    raise ValueError("Conflicting verdicts for the same physical execution; select one authoritative report: "
                                     + row["report"] + " and " + original["report"])
        if duplicate is not None:
            row.update(duplicate_of=rows[duplicate]["report"], eligible_executions=0,
                excluded_reason="Duplicate report or physical recording; counted only once")
        else:
            seen_paths[row["report"]] = len(rows)
            if row["eligible_executions"]:
                for identity in identities:
                    seen_evidence[identity] = len(rows)
        rows.append(row)
    cohorts = {}
    for row in rows:
        if not row["eligible_executions"]:
            continue
        mode = "native_combined_only" if (row["task_success"] is None and row["persona_success"] is None
            and row["personalized_goal_state_success"] is not None) else "decomposed"
        name = row["subtask"] + "/" + mode
        cohorts.setdefault(name, []).append(row)
    aggregates = []
    for name, members in sorted(cohorts.items()):
        groups = {key: [r for r in members if r["task_key"] == key] for key in sorted({r["task_key"] for r in members})}
        by_task = {key: rates(value) for key, value in groups.items()}
        macro = {}
        for metric in ("task", "source_persona", "physical", "personalized_goal"):
            values = [v[metric]["rate_percent"] for v in by_task.values() if v[metric]["rate_percent"] is not None]
            macro[metric] = dict(rate_percent=sum(values) / len(values) if values else None, task_groups=len(values))
        aggregates.append(dict(cohort=name, micro=rates(members), macro=macro, per_task=by_task))
    return dict(schema_version="persona_run_summary.v1", input_reports=len(rows),
        duplicate_reports=sum(r["duplicate_of"] is not None for r in rows),
        valid_executions=sum(r["eligible_executions"] for r in rows), runs=rows, cohorts=aggregates,
        scope="Only explicitly selected per-trial reports; no recursive discovery, new inference, or simulation. "
              "Each admitted report represents one execution. Macro groups use clip IDs for V2D and task IDs for task100. "
              "Source-persona rates require both task and persona verdicts. Authored A/B is retained only in raw_metrics. "
              "Synthetic native-combined-only outcomes are a separate cohort. These summaries are not evidence of statistical significance.")


def cell(value):
    if value is None:
        return "N/A"
    if type(value) is bool:
        return "PASS" if value else "FAIL"
    return str(value).replace("|", "\\|").replace("\n", " ")


def rate_cell(value):
    if value["rate_percent"] is None:
        return "N/A (0 valid)"
    return f'{value["successful"]}/{value["valid"]} ({value["rate_percent"]:.2f}%)'


def markdown(result):
    lines = ["# Persona run results", "", result["scope"], "",
        f'Selected reports: **{result["input_reports"]}**; duplicate aliases excluded: **{result["duplicate_reports"]}**; '
        f'valid executions: **{result["valid_executions"]}**.', "",
        "| Track / task | Source user | Status | Valid | Task | Source persona | Physical | Personalized goal | Note |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- | --- |"]
    for r in result["runs"]:
        note = r["excluded_reason"] or r["failure_reason"] or ""
        lines.append("| " + " | ".join(cell(x) for x in [r["subtask"] + "/" + r["task_key"], r["source_user_id"],
            r["status"], r["eligible_executions"], *[r[k] for k in OUTCOMES], note]) + " |")
    for cohort in result["cohorts"]:
        lines += ["", "## " + cohort["cohort"], "", "| Group | Task | Source persona | Physical | Personalized goal |",
                  "| --- | --- | --- | --- | --- |"]
        metrics = ("task", "source_persona", "physical", "personalized_goal")
        for name, values in [("Micro (all valid executions)", cohort["micro"]), *cohort["per_task"].items()]:
            lines.append("| " + cell(name) + " | " + " | ".join(rate_cell(values[k]) for k in metrics) + " |")
        macro = []
        for k in metrics:
            r = cohort["macro"][k]
            macro.append("N/A" if r["rate_percent"] is None else f'{r["rate_percent"]:.2f}% ({r["task_groups"]} groups)')
        lines.append("| Macro (equal task-group weight) | " + " | ".join(macro) + " |")
    lines += ["", "## Selected evidence", ""]
    for r in result["runs"]:
        lines.append("- Report: `" + r["report"] + "`" + ("; replay: `" + str(r["replay"]) + "`" if r["replay"] else ""))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Explicit run directory or JSON report; no recursive search")
    parser.add_argument("--output-dir", type=Path, help="Fresh/empty output directory for runs.csv, summary.md, summary.json")
    args = parser.parse_args(argv)
    try:
        result = summarize(args.runs)
        document = markdown(result)
        if args.output_dir:
            out = args.output_dir.expanduser().resolve()
            if out.exists() and (not out.is_dir() or any(out.iterdir())):
                raise ValueError("Summary output directory must be fresh or empty: " + str(out))
            out.mkdir(parents=True, exist_ok=True)
            (out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
            (out / "summary.md").write_text(document)
            with (out / "runs.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
                writer.writeheader()
                for source in result["runs"]:
                    row = dict(source)
                    for k in ("raw_metrics", "raw_evidence"):
                        row[k] = json.dumps(row[k], ensure_ascii=False, sort_keys=True, allow_nan=False)
                    for k in OUTCOMES:
                        row[k] = "null" if row[k] is None else str(row[k]).lower()
                    writer.writerow(row)
        print(document, end="")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, "summarize: " + str(exc) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
