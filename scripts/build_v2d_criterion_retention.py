#!/usr/bin/env python3
"""Retain sources with task/persona criteria independently of runtime or results.

Read-only discovery plus report generation. Never starts an agent or simulator,
changes a criterion, or modifies source data. Declared criteria with incomplete
scene bindings remain candidates; they are not certified runnable episodes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from v2d_criterion_discovery import discover

ROOT = Path(__file__).resolve().parents[1]
PERSONA_INVENTORY = "reports/v2d_persona_review_20261112/criteria_coverage.csv"
REPORT = "reports/v2d_criterion_retention_20261112"
HUMAN_REVIEW_FILTER = "configs/datasets/v2d_human_review_filter.json"
HUMAN_REVIEW_REPORT = "reports/v2d_human_review_filter_20261112"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def retention(task_criteria, source_persona_criteria, authored_persona_criteria=()):
    """Criterion evidence determines retention; outcomes/trajectory similarity do not."""
    if task_criteria:
        track = ("TASK_AND_SOURCE_PERSONA" if any(c.get("status") == "IMPLEMENTED_CANDIDATE" for c in source_persona_criteria)
                 else "TASK_WITH_SOURCE_PERSONA_DEFINITION" if source_persona_criteria else "TASK_ONLY")
    elif source_persona_criteria:
        track = "SOURCE_PERSONA_NEEDS_TASK_CHECKER"
    elif authored_persona_criteria:
        track = "AUTHORED_PERSONA_NEEDS_TASK_CHECKER"
    else:
        track = "CRITERIA_NOT_LOCATED"
    return dict(retained_for_evaluation=track != "CRITERIA_NOT_LOCATED", evaluation_track=track)


def source_criteria(root, row):
    """Keep declared nonempty rules too, without promoting them to implemented."""
    paths = [p for p in row["criteria_path"].split(";") if p and (root / p).is_file()]
    scorer_path = row["persona_scorer"].split(":", 1)[0]
    implemented = (bool(paths) and row["criteria_available"] == "True"
                   and row["criteria_source_binding"] == "PASS" and (root / scorer_path).is_file())
    if implemented:
        return [{"kind": "source_persona", "status": "IMPLEMENTED_CANDIDATE",
                 "paths": paths, "scorer": row["persona_scorer"],
                 "scope": row["persona_scope"]}]
    result = []
    for path in paths:
        value = read(root / path)
        if value.get("constraints"):
            result.append({"kind": "source_persona", "status": "DEFINED_NOT_VALIDATED",
                           "paths": [path], "scorer": row["persona_scorer"] or None,
                           "scope": value.get("scope"), "definition_status": value.get("status")})
    return result


def apply_review_filter(rows, review, *, allowed_scope):
    """A source-scoped, evidence-backed exclusion overrides criterion retention.

    Model results and empty owner writebacks do not drive this decision. Keep
    criterion existence as a separate fact; no historical result is overwritten.
    """
    scope = set(review["scope_clip_ids"])
    if scope != set(allowed_scope) or len(scope) != len(review["scope_clip_ids"]):
        raise ValueError("Human review scope does not match the previously identified cohort")
    excluded = {}
    for group in review["excluded_groups"]:
        if not group.get("reason") or not group.get("evidence"):
            raise ValueError("A concrete reason and evidence are required for exclusion")
        for clip in group["clip_ids"]:
            if clip not in scope or clip in excluded:
                raise ValueError("Exclusion is outside scope or duplicated")
            excluded[clip] = group
    for row in rows:
        row["criterion_available_for_retention"] = row["retained_for_evaluation"]
        row["human_review_status"] = "OUTSIDE_SCOPED_REVIEW"
        row["human_review_issue"] = None
        if row["clip_id"] in scope:
            row["human_review_status"] = "RETAIN_SCOPED_TASK_EVIDENCE"
        if row["clip_id"] in excluded:
            row["retained_for_evaluation"] = False
            row["human_review_status"] = "EXCLUDED_UNRESOLVED_DEFECT"
            row["human_review_issue"] = excluded[row["clip_id"]]
    return rows


def build(root):
    root = Path(root).resolve()
    sources = read(root / "motion_player/index.json")["samples"]
    with (root / PERSONA_INVENTORY).open(newline="") as stream:
        persona = {int(r["clip_id"]): r for r in csv.DictReader(stream)}
    discovered = discover(root)
    prior = {}
    for name in ("data_ready", "unqualified"):
        for row in read(root / f"manifests/v2d_release/{name}.json")["samples"]:
            prior[int(row["clip_id"])] = row
    verified = {r["clip_id"]: r for r in read(root / "manifests/v2d_release/persona_verified.json")["samples"]}
    rows = []
    for src in sorted(sources, key=lambda r: r["number"]):
        n = src["number"]
        old = persona[n]
        found = discovered.get(n, {})
        task = found.get("task_criteria", [])
        authored = found.get("authored_persona_criteria", [])
        source = source_criteria(root, old)
        previous = prior[n]
        row = dict(clip_id=n, dataset=src["dataset"], sample_id=src["sample_id"],
                   user_id=str(src["user_id"]), semantic_action=src["action"],
                   **retention(task, source, authored), task_criteria=task,
                   source_persona_criteria=source, authored_persona_criteria=authored,
                   source_persona_implemented=any(c["status"] == "IMPLEMENTED_CANDIDATE" for c in source),
                   source_persona_scoring_state="IMPLEMENTED_NOT_RERUN" if any(c["status"] == "IMPLEMENTED_CANDIDATE" for c in source)
                       else "DEFINED_NOT_VALIDATED" if source else "N/A",
                   generated_action_must_match_source=False,
                   execution_status="FRESH_EPISODE_AND_SCORING_VERIFIED" if n in verified else "NOT_RECHECKED_THIS_REVIEW",
                   prior_data_status=previous["data_status"],
                   prior_runtime_gaps=previous.get("missing_or_unverified", []),
                   persona_adapter_gaps=json.loads(old["remaining_work_json"]),
                   discovery_notes=found.get("discovery_gaps", []) + found.get("notes", []),
                   historical_task_outcome=old["historical_task_outcome"],
                   historical_source_persona_outcome=old["historical_source_persona_outcome"],
                   fresh_result=verified.get(n),
                   source_manifest=old["source_manifest"], source_record_sha256=old["source_record_sha256"])
        rows.append(row)
    ids = [r["clip_id"] for r in rows]
    if ids != list(range(1, 701)) or set(persona) != set(ids):
        raise ValueError("Expected exactly 700 unique aligned source IDs")
    review = read(root / HUMAN_REVIEW_FILTER)
    for path, expected in review["expected_checksums"].items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Review evidence changed; recheck scoped exclusion before regenerating: {path}")
    scope = {n for n, r in persona.items() if r["personalized_selection_status"] in (
        "DEFER_NO_ACTIVE_PERSONA_CRITERION", "DEFER_PERSONA_SCORER_NOT_VALIDATED")}
    apply_review_filter(rows, review, allowed_scope=scope)
    counts = Counter(r["evaluation_track"] for r in rows)
    return dict(schema="personarobotbench.criterion_retention.v1",
                policy="Retain sources with task/persona criteria, except explicitly reviewed unresolved defects in the prior107 cohort; other selections unchanged.",
                source_sample_count=len(rows), retained_count=sum(r["retained_for_evaluation"] for r in rows),
                criterion_candidate_count=sum(r["criterion_available_for_retention"] for r in rows),
                human_review_scope_count=len(scope),
                human_review_excluded_count=sum(r["human_review_status"] == "EXCLUDED_UNRESOLVED_DEFECT" for r in rows),
                human_review_retained_count=sum(r["human_review_status"] == "RETAIN_SCOPED_TASK_EVIDENCE" for r in rows),
                human_review_filter=dict(path=HUMAN_REVIEW_FILTER, sha256=hashlib.sha256((root / HUMAN_REVIEW_FILTER).read_bytes()).hexdigest()),
                tracks=dict(counts), source_persona_implemented_count=sum(r["source_persona_implemented"] for r in rows),
                source_persona_defined_only_count=sum(bool(r["source_persona_criteria"]) and not r["source_persona_implemented"] for r in rows),
                exact_bound_task_count=sum(any(not c.get("binding_pending", False) for c in r["task_criteria"]) for r in rows),
                reusable_definition_only_count=sum(bool(r["task_criteria"]) and all(c.get("binding_pending", False) for c in r["task_criteria"]) for r in rows),
                original_action_matching_required=False, model_success_required=False,
                identity_discrimination_required=False, source_files_deleted=0,
                new_model_calls=0, new_simulations=0,
                scope="Criterion retention inventory, not a runnable batch or a new success-rate evaluation.",
                input_persona_inventory=dict(path=PERSONA_INVENTORY, sha256=hashlib.sha256((root / PERSONA_INVENTORY).read_bytes()).hexdigest()),
                discovery_code_sha256=hashlib.sha256((root / "scripts/v2d_criterion_discovery.py").read_bytes()).hexdigest(),
                builder_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                input_git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                samples=rows)


def outputs(root, report):
    folder = root / REPORT
    folder.mkdir(parents=True, exist_ok=True)
    write(root / "manifests/v2d_release/criterion_retention.json", report)
    write(root / "manifests/v2d_release/active_evaluation_ids.json", dict(
        schema="personarobotbench.v2d_active_selection.v1", source_count=700,
        sample_count=report["retained_count"],
        clip_ids=[r["clip_id"] for r in report["samples"] if r["retained_for_evaluation"]],
        inventory="manifests/v2d_release/criterion_retention.json",
        scope="Active dataset selection; per-case runtime readiness remains separate"))
    fields = ["clip_id", "dataset", "sample_id", "user_id", "semantic_action", "retained_for_evaluation",
              "evaluation_track", "source_persona_implemented", "execution_status", "prior_data_status",
              "task_criteria", "source_persona_criteria", "authored_persona_criteria", "prior_runtime_gaps",
              "persona_adapter_gaps", "discovery_notes", "historical_task_outcome", "historical_source_persona_outcome",
              "criterion_available_for_retention", "human_review_status", "human_review_issue"]
    with (folder / "sample_status.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        for row in report["samples"]:
            writer.writerow({k: json.dumps(row[k], ensure_ascii=False) if isinstance(row[k], (list, dict)) else row[k] for k in fields})
    write(folder / "summary.json", {k: v for k, v in report.items() if k != "samples"})
    datasets = []
    for name in sorted({r["dataset"] for r in report["samples"]}):
        group = [r for r in report["samples"] if r["dataset"] == name]
        datasets.append(dict(dataset=name, source_count=len(group), retained_count=sum(r["retained_for_evaluation"] for r in group),
                             task_criterion_count=sum(bool(r["task_criteria"]) for r in group),
                             source_persona_implemented_count=sum(r["source_persona_implemented"] for r in group),
                             source_persona_defined_only_count=sum(bool(r["source_persona_criteria"]) and not r["source_persona_implemented"] for r in group)))
    write(folder / "dataset_summary.json", datasets)
    table = ["| Dataset | Sources | Retained | Task criterion | Source-persona implemented | Source-persona defined only |",
             "|---|---:|---:|---:|---:|---:|"]
    table += ["| " + " | ".join(str(v) for v in d.values()) + " |" for d in datasets]
    missing = [r["clip_id"] for r in report["samples"] if not r["criterion_available_for_retention"]]
    excluded = [r["clip_id"] for r in report["samples"] if r["human_review_status"] == "EXCLUDED_UNRESOLVED_DEFECT"]
    text = """# V2D criterion-based retention

Generated actions may differ from the original human recording. Evaluate the semantic task outcome and any applicable user-profile constraints on measured robot output. Exact trajectory reproduction, identity discrimination and model success are not inclusion requirements. Original recordings and frozen criteria remain unchanged.

This inventory supersedes interpreting the 143 source-persona candidates as the whole retained dataset. It also supersedes interpreting the historical `filtered.json` runtime gaps as permanent dataset exclusions. The earlier readiness reports retain their narrower scope.

The criterion inventory keeps sources with at least one concrete task or persona definition. The current active selection additionally applies the user's scoped human-repair exclusion to the earlier107 cases. Task-only cases remain useful and report source-persona success as N/A. Other unresolved scene bindings remain separate instrumentation work. Metadata, an empty criterion or historical PASS alone does not establish a criterion. Authored A/B preferences are separate from dataset-derived persona information.

""" + "\n".join(table) + f"\n\n**Active selection: {report['retained_count']}/700.** Criterion definitions still exist for {report['criterion_candidate_count']} sources: {report['exact_bound_task_count']} have explicit source-ID bindings and {report['reusable_definition_only_count']} have reusable definitions awaiting query/scene binding. These are criterion-existence counts, not runtime certificates.\n\nThe scoped107 review removes14 unresolved defects: `{excluded}`;93 remain. [Reasons and repair evidence](../v2d_human_review_filter_20261112/README.md). All593 sources outside that review retain their previous selection.\n\nNo criterion located: `{missing}`. These12remain pending independently of the14new exclusions. No original source is deleted.\n\n" + """## Concrete remaining criteria work

| IDs | Task | Missing criterion components |
|---|---|---|
| 679–684 | Count money | A declared count/inventory goal, observable money-item state, completion condition and a checker that compares execution to that goal |
| 691–696 | Cut paper using scissors | A declared cutting goal, measurable final paper/cut state, completion condition and corresponding checker |

The 47 reusable definitions cover one ActionSense jar, 14 WLASL signs and 32 ARCTIC use tasks. They are templates only: scene/object IDs, sign variation and execution measurements still require binding. ARCTIC templates declare modeled articulation/operation/carry subgoals; they do not establish the complete original functional-use sequence. No other user's persona criterion is copied.

The original143 implemented source-persona candidates remain unchanged and selected. Clip685's defined but unvalidated G1 persona rule remains archived; its incomplete G1 task is now excluded. Authored-persona discovery is partial and never substitutes for dataset-derived persona information.

## How to use

- `manifests/v2d_release/criterion_retention.json` is the current broad retention inventory; it is not an automatic model-run configuration.
- `manifests/v2d_release/active_evaluation_ids.json` contains only currently selected IDs.
- [sample_status.csv](sample_status.csv) has every ID, criterion/config/checker paths, persona scope and remaining runtime work.
- [summary.json](summary.json) and [dataset_summary.json](dataset_summary.json) provide machine-readable counts.
- Preserve valid model failures. Missing adapters/assets, failed physics checks or missing measurements remain visible and must be resolved before running affected cases.
- For real dataset-persona evaluation, source-derived constraints must exist. Handedness can constrain measured hand use when documented; habits or motion summaries can constrain defined behavior. Expertise alone does not justify an invented motion-speed threshold.
- The existing frozen motion-feature criteria measure allowed properties of generated motion; they do not demand frame-by-frame copying. Hand-sign semantic checks remain separate from motion-style checks.

Regenerate without API or GPU use:

```bash
python3 scripts/build_v2d_criterion_retention.py
```

This review runs no new model or simulator and does not change scoring thresholds. The two fresh 651/658 episodes remain in `reports/v2d_persona_review_20261112/`.
"""
    (folder / "README.md").write_text(text)
    scoped = [r for r in report["samples"] if r["human_review_status"] != "OUTSIDE_SCOPED_REVIEW"]
    review_folder = root / HUMAN_REVIEW_REPORT
    review_folder.mkdir(parents=True, exist_ok=True)
    columns = ["clip_id", "dataset", "sample_id", "retained_for_evaluation", "human_review_status",
               "human_review_issue", "historical_task_outcome", "historical_source_persona_outcome"]
    with (review_folder / "decisions_107.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        for row in scoped:
            writer.writerow({k: json.dumps(row[k], ensure_ascii=False) if isinstance(row[k], (list, dict)) else row[k] for k in columns})
    write(review_folder / "excluded.json", dict(scope=107, excluded_clip_ids=excluded,
         entries=[r for r in scoped if not r["retained_for_evaluation"]], filter=HUMAN_REVIEW_FILTER))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    report = build(args.root)
    outputs(args.root, report)
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
