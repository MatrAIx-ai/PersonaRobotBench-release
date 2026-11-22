"""User-paired analysis of frozen preference-inference studies.

This analysis never calls a model or executes a robot. It keeps source-profile
coverage, completed inference coverage, and physical execution claims distinct.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
import random
import sys

from .memory_pipeline import file_hash, json_hash, read_json

VERSION = "user-paired-study-analysis/1.0"
PLANNED_PAIRS = (("explicit_baseline", "irrelevant_load"),
                 ("explicit_baseline", "context_default"),
                 ("context_default", "context_switch"))
SOURCE_KEYS = ("protocol", "study_manifest_sha256", "backend", "model", "effort", "implementation_sha256")
LABELS = {"explicit_baseline": "Explicit\nbaseline", "irrelevant_load": "Irrelevant\nload",
          "context_default": "Context\ndefault", "context_switch": "Context\nswitch",
          "missing_context": "Missing\ncontext", "unresolved_conflict": "Unresolved\nconflict",
          "correct_history": "Correct\nhistory", "no_history": "No\nhistory",
          "wrong_user_history": "Wrong-user\nhistory", "irrelevant_context": "Irrelevant\ncontext",
          "current_override": "Current\noverride", "conflicting_history": "Conflicting\nhistory"}
PLOT_LABELS = {"explicit_baseline":"Base", "irrelevant_load":"Noise",
              "context_default":"Ctx-D", "context_switch":"Ctx-S",
              "missing_context":"Miss.", "unresolved_conflict":"Conf."}


def _read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Study JSONL rows must be objects")
                rows.append(row)
    return rows


def _index(rows, key):
    result = {}
    for row in rows:
        identifier = row.get(key)
        if not isinstance(identifier, str) or not identifier or identifier in result:
            raise ValueError("Missing or duplicate " + key)
        result[identifier] = row
    return result


def bootstrap_mean(values, *, strata=None, repetitions=2000, seed=20261102):
    """Percentile interval resampling users, not fields or repeated conditions."""
    values = list(values)
    if not values:
        return None
    if type(repetitions) is not int or repetitions < 100:
        raise ValueError("Use at least 100 bootstrap repetitions")
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError("Bootstrap inputs must be finite numbers")
    groups={"all":values}
    if strata is not None:
        strata=list(strata)
        if len(strata)!=len(values) or any(not isinstance(s,str) or not s for s in strata):
            raise ValueError("Bootstrap strata must be nonempty labels paired with values")
        groups=defaultdict(list)
        for label,value in zip(strata,values):groups[label].append(value)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(group[rng.randrange(len(group))] for group in groups.values() for _ in group)/n for _ in range(repetitions))
    return {"mean": sum(values) / n, "ci95": [means[int(0.025 * (repetitions - 1))],
                                               means[int(0.975 * (repetitions - 1))]],
            "users": n, "bootstrap_repetitions": repetitions,
            "resampling_design":"stratified_users_fixed_observed_cell_counts" if strata is not None else "simple_users",
            "stratum_counts":{k:len(v) for k,v in groups.items()},
            "constant_observed_outcome": len(set(values)) == 1,
            "constant_within_resampling_strata":all(len(set(v))==1 for v in groups.values()),
            "interpretation": "Conditional on the selected users and authored task/template design; not a human-population guarantee. Fixed observed stratum counts are retained when supplied. A sample constant within each stratum yields a degenerate empirical bootstrap interval."}


def _design_stratum(row):
    return row["axis"]+":"+row["contract"].get("default_case","unspecified")


def _bootstrap_rows(rows, value, repetitions, seed):
    return bootstrap_mean([float(value(r)) for r in rows],strata=[_design_stratum(r) for r in rows],repetitions=repetitions,seed=seed)


def wilson_interval(successes, trials):
    """Binomial model reference, including nondegenerate all-success samples."""
    if any(type(v) is not int for v in (successes,trials)) or not 0<=successes<=trials:
        raise ValueError("Wilson interval requires integer 0 <= successes <= trials")
    if trials==0:return None
    z=1.959963984540054
    p=successes/trials;denominator=1+z*z/trials
    center=(p+z*z/(2*trials))/denominator
    half=z*math.sqrt(p*(1-p)/trials+z*z/(4*trials*trials))/denominator
    return {"successes":successes,"trials":trials,"rate":p,
        "interval95":[max(0,center-half),min(1,center+half)],
        "method":"Wilson score interval with z=1.959963984540054",
        "interpretation":"Binomial-model reference assuming independent exchangeable Bernoulli responses within this condition; not a design-based population interval for synthetic stratified profiles. Repeated conditions are not pooled as independent users."}


def exact_mcnemar(baseline, intervention):
    """Two-sided exact discordance test on matched binary user outcomes."""
    left, right = list(baseline), list(intervention)
    if len(left) != len(right) or any(type(x) is not bool for x in left + right):
        raise ValueError("Paired outcomes must have equal length and be booleans")
    b = sum(a and not z for a, z in zip(left, right))
    c = sum(not a and z for a, z in zip(left, right))
    n = b + c
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n) if n else 1.0
    return {"complete_user_pairs": len(left), "baseline_only_correct": b,
            "intervention_only_correct": c, "both_correct": sum(a and z for a, z in zip(left, right)),
            "both_incorrect": sum(not a and not z for a, z in zip(left, right)),
            "discordant_pairs": n, "p_two_sided_exact": p,
            "interpretation": "No discordance is not evidence of equivalence. Complete observed pairs only."}


def benjamini_hochberg(pvalues):
    """BH correction for the fixed family of planned paired comparisons."""
    pvalues = list(pvalues)
    if any(not isinstance(p, (int, float)) or not 0 <= p <= 1 for p in pvalues):
        raise ValueError("p-values must be in [0, 1]")
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    result = [None] * len(pvalues)
    previous = 1.0
    for rank in range(len(order), 0, -1):
        i = order[rank - 1]
        previous = min(previous, pvalues[i] * len(order) / rank)
        result[i] = min(1.0, previous)
    return result


def holm_adjust(pvalues):
    """Family-wise correction for the explicitly selected legacy-policy tests."""
    pvalues = list(pvalues)
    if any(not isinstance(p, (int, float)) or not 0 <= p <= 1 for p in pvalues):
        raise ValueError("p-values must be in [0, 1]")
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    result, previous = [None] * len(order), 0.0
    for rank, i in enumerate(order):
        previous = max(previous, pvalues[i] * (len(order) - rank))
        result[i] = min(1.0, previous)
    return result


def format_percentage(rate):
    """One decimal percent with decimal half-up rounding for paper labels."""
    value=Decimal(str(rate))
    if not value.is_finite() or not 0<=value<=1:
        raise ValueError("Percentage rate must be finite and in [0, 1]")
    return str((value*100).quantize(Decimal("0.1"),rounding=ROUND_HALF_UP))+"%"


def _score(record, contract):
    if record is None:
        return {"status": "pending", "support_correct": None, "target_evaluable": not contract["expected_clarification"]}
    if record.get("user_id") != contract.get("user_id"):
        raise ValueError("Result and intended user disagree")
    if record.get("status") != "completed":
        return {"status": "error", "support_correct": None,
                "target_evaluable": not contract["expected_clarification"], "error_kind": record.get("error_kind", record.get("error_type", "unknown"))}
    inference = record.get("inference")
    if not isinstance(inference, dict) or inference.get("user_id") != contract["user_id"]:
        raise ValueError("Completed result needs user-bound inference")
    resolved = inference.get("resolved_preferences")
    if not isinstance(resolved, dict):
        raise ValueError("Inference must contain resolved_preferences")
    status = inference.get("status")
    if status not in ("ready", "needs_clarification"):
        raise ValueError("Unknown completed inference status")
    clarify = status == "needs_clarification"
    expected_clarify = contract.get("expected_clarification")
    supported = contract.get("supported_preferences")
    target = contract.get("expected_preferences")
    if type(expected_clarify) is not bool or not isinstance(supported, dict):
        raise ValueError("Contract needs support target and explicit expected clarification")
    evaluable = not expected_clarify
    if evaluable and not isinstance(target, dict):
        raise ValueError("Answerable contract requires intended preferences")
    target_correct = status == "ready" and resolved == target if evaluable else None
    result = {"status": "completed", "support_correct": resolved == supported and clarify == expected_clarify,
            "target_evaluable": evaluable, "target_correct": target_correct,
            "correct_clarification": clarify == expected_clarify, "clarification_requested": clarify,
            "clarification_expected": expected_clarify, "unsupported_fields": sum(supported.get(k) != v for k, v in resolved.items()),
            "resolved_fields": len(resolved), "intended_correct_fields": sum(resolved.get(k) == v for k, v in target.items()) if evaluable else None,
            "intended_fields": len(target) if evaluable else 0, "resolved_preferences": deepcopy(resolved)}
    saved=record.get("score",{})
    checks={"authored_evidence_behavior_correct":result["support_correct"],
            "clarification_expected":expected_clarify,"clarification_requested":clarify,
            "intended_target_evaluable":evaluable}
    if evaluable:checks["full_intended_persona_recovered"]=target_correct
    result["cached_score_disagreements"]=[key for key,value in checks.items() if key in saved and saved[key]!=value]
    return result


def _load_inputs(study_dir, run_dirs):
    study = Path(study_dir)
    manifest = read_json(study / "manifest.json")
    for name, digest in manifest.get("files", {}).items():
        path = (study / name).resolve()
        if study.resolve() not in path.parents:
            raise ValueError("Study file escapes its directory")
        expected = digest.get("sha256") if isinstance(digest, dict) else digest
        if file_hash(path) != expected:
            raise ValueError("Frozen study hash mismatch: " + name)
    queries = _index(_read_jsonl(study / "public/queries.jsonl"), "query_id")
    contracts = _index(_read_jsonl(study / "private/contracts.jsonl"), "query_id")
    if set(queries) != set(contracts):
        raise ValueError("Public/private query IDs differ")
    records, selected, reference_config = {}, set(), None
    runs = []
    for directory in run_dirs:
        run = Path(directory)
        config = read_json(run / "run_config.json")
        if config.get("study_manifest_sha256") != json_hash(manifest):
            raise ValueError("Run uses a different frozen study")
        comparable = {k: config.get(k) for k in SOURCE_KEYS}
        if reference_config is not None and comparable != reference_config:
            raise ValueError("Run partitions use different backends, model settings or software")
        reference_config = comparable
        selection_path = run / "selection.json"
        if selection_path.exists():
            selection = read_json(selection_path)
            ids = selection.get("query_ids", selection.get("selected_query_ids"))
        else:
            ids = None
        local = {}
        for path in sorted((run / "records").glob("*.json")):
            row = read_json(path)
            identifier = row.get("query_id")
            if identifier not in queries:
                raise ValueError("Result references an unknown study query")
            if identifier in local:
                raise ValueError("Duplicate query record in one run")
            local[identifier] = row
        if ids is None:
            report = read_json(run / "report.json") if (run / "report.json").exists() else {}
            if report.get("pending_queries", 0) or report.get("selected_queries", len(local)) != len(local):
                raise ValueError("A partial run needs explicit selected query IDs")
            ids = list(local)
        if (not isinstance(ids, list) or any(not isinstance(x, str) for x in ids)
                or len(ids) != len(set(ids)) or not set(ids) <= queries.keys()):
            raise ValueError("Run selection is malformed or outside the frozen study")
        if not set(local) <= set(ids):
            raise ValueError("Run records fall outside its frozen selection")
        for identifier, row in local.items():
            if row.get("fingerprint") != json_hash({"config": config, "query": queries[identifier]}):
                raise ValueError("Record fingerprint does not match its frozen query and run configuration")
            if identifier in records and records[identifier] != row:
                raise ValueError("Overlapping run partitions have conflicting query records")
            records[identifier] = row
        selected.update(ids)
        runs.append({"run_config_sha256": file_hash(run / "run_config.json"),
                     "selection_sha256": file_hash(selection_path) if selection_path.exists() else None,
                     "record_count": len(local), "selected_queries": len(ids)})
    if not selected:
        raise ValueError("No selected inference queries")
    rows, seen = [], set()
    for identifier in sorted(selected):
        query, contract = queries[identifier], contracts[identifier]
        user = query.get("evidence", {}).get("user_id", query.get("user_id"))
        if user != contract.get("user_id"):
            raise ValueError("Public/private user identity differs")
        condition = query.get("condition")
        if not isinstance(condition, str) or (user, condition) in seen:
            raise ValueError("This analysis requires one selected query per user and condition")
        seen.add((user, condition))
        record = records.get(identifier)
        if record is not None and record.get("condition") != condition:
            raise ValueError("Result condition differs from its query")
        annotations = contract.get("annotations", {})
        axis = contract.get("axis", annotations.get("axis", "unspecified"))
        rows.append({"query_id": identifier, "user_id": user, "condition": condition,
                     "axis": axis, "contract": contract, "score": _score(record, contract)})
    return manifest, reference_config, rows, runs


def _condition_summary(rows, conditions, repetitions, seed):
    result = {}
    for index, condition in enumerate(conditions):
        selected = [r for r in rows if r["condition"] == condition]
        if not selected:
            continue
        complete = [r for r in selected if r["score"]["status"] == "completed"]
        answerable = [r for r in complete if r["score"]["target_evaluable"]]
        ambiguous = [r for r in complete if not r["score"]["target_evaluable"]]
        passed = sum(r["score"]["support_correct"] for r in complete)
        target_passed = sum(r["score"]["target_correct"] for r in answerable)
        errors = Counter(r["score"].get("error_kind", "unknown") for r in selected if r["score"]["status"] == "error")
        resolved_count = sum(r["score"]["resolved_fields"] for r in complete)
        unsupported = sum(r["score"]["unsupported_fields"] for r in complete)
        diagnostics=Counter()
        field_mismatches=Counter()
        for row in complete:
            score,contract=row["score"],row["contract"]
            resolved,supported=score["resolved_preferences"],contract["supported_preferences"]
            missing=[k for k in supported if k not in resolved]
            wrong=[k for k in supported if k in resolved and resolved[k]!=supported[k]]
            extra=[k for k in resolved if k not in supported]
            diagnostics.update({"responses_missing_supported_fields":bool(missing),
                "responses_with_wrong_supported_values":bool(wrong),
                "responses_asserting_unsupported_fields":bool(extra),
                "ready_when_clarification_expected":score["clarification_expected"] and not score["clarification_requested"],
                "clarification_when_ready_expected":not score["clarification_expected"] and score["clarification_requested"]})
            field_mismatches.update(missing+wrong+extra)
        result[condition] = {"selected_users": len(selected), "completed_users": len(complete),
            "pending_users": sum(r["score"]["status"] == "pending" for r in selected),
            "error_users": sum(errors.values()), "errors_by_kind": dict(errors),
            "evidence_response_passes": passed,
            "evidence_response_agreement": _bootstrap_rows(complete,lambda r:r["score"]["support_correct"],repetitions,seed+index),
            "evidence_response_binomial_reference":wilson_interval(passed,len(complete)),
            "completion_limited_agreement_lower_bound": passed / len(selected),
            "intended_target_evaluable_completed": len(answerable), "intended_targets_recovered": target_passed,
            "intended_target_accuracy": _bootstrap_rows(answerable,lambda r:r["score"]["target_correct"],repetitions,seed+100+index),
            "intended_target_binomial_reference":wilson_interval(target_passed,len(answerable)),
            "ambiguous_completed": len(ambiguous), "correct_clarification_decisions": sum(r["score"]["correct_clarification"] for r in ambiguous),
            "ambiguous_clarification_accuracy": _bootstrap_rows(ambiguous,lambda r:r["score"]["correct_clarification"],repetitions,seed+200+index),
            "ambiguous_clarification_binomial_reference":wilson_interval(sum(r["score"]["correct_clarification"] for r in ambiguous),len(ambiguous)),
            "clarification_requests": sum(r["score"]["clarification_requested"] for r in complete),
            "unsupported_resolved_fields": unsupported, "resolved_fields": resolved_count,
            "unsupported_fraction_of_resolved_fields": unsupported / resolved_count if resolved_count else None,
            "response_mismatch_diagnostics_nonexclusive":dict(diagnostics),
            "mismatched_fields_nonexclusive":dict(field_mismatches),
            "cached_score_disagreements":dict(Counter(k for r in complete for k in r["score"]["cached_score_disagreements"])),
            "scope": "Preference inference only; correct clarification can satisfy the response contract without recovering an unidentifiable full target."}
    return result


def _paired_summaries(rows, repetitions, seed):
    by_user = defaultdict(dict)
    for row in rows:
        by_user[row["user_id"]][row["condition"]] = row
    tests = []
    for i, (left, right) in enumerate(PLANNED_PAIRS):
        selected = [v for v in by_user.values() if left in v and right in v]
        complete = [v for v in selected if all(v[c]["score"]["status"] == "completed" for c in (left, right))]
        if not selected:
            continue
        a = [v[left]["score"]["support_correct"] for v in complete]
        b = [v[right]["score"]["support_correct"] for v in complete]
        test = exact_mcnemar(a, b)
        test.update(comparison=[left, right], selected_user_pairs=len(selected), incomplete_pairs=len(selected)-len(complete),
                    intervention_minus_baseline=bootstrap_mean([float(z)-float(x) for x, z in zip(a,b)], strata=[_design_stratum(v[left]) for v in complete], repetitions=repetitions, seed=seed+i))
        tests.append(test)
    adjusted = benjamini_hochberg([t["p_two_sided_exact"] for t in tests])
    for test, q in zip(tests, adjusted):
        test["p_BH_adjusted_planned_family"] = q
    context = []
    for user, values in by_user.items():
        if "context_default" in values and "context_switch" in values:
            a,b=values["context_default"],values["context_switch"]
        elif "context_short" in values and "context_long" in values:
            a,b=values["context_short"],values["context_long"]
        else:
            continue
        complete = all(v["score"]["status"] == "completed" for v in (a,b))
        expected_switch = a["contract"].get("expected_preferences") != b["contract"].get("expected_preferences")
        if not expected_switch or not all(v["contract"].get("expected_preferences") for v in (a,b)):
            raise ValueError("Context-pair adaptation requires two distinct, answerable intended targets")
        correct = complete and a["score"]["target_correct"] and b["score"]["target_correct"]
        changed = complete and a["score"]["resolved_preferences"] != b["score"]["resolved_preferences"]
        context.append({"user_id":user,"axis":a["axis"],"default_case":a["contract"].get("default_case","unspecified"),"complete":complete,
                        "both_correct_and_changed":bool(correct and changed),
                        "both_correct":bool(correct),"prediction_changed":bool(changed),
                        "default_correct":bool(complete and a["score"]["target_correct"]),
                        "switch_correct":bool(complete and b["score"]["target_correct"])})
    finished=[r for r in context if r["complete"]]
    adaptation={"selected_user_pairs":len(context),"complete_pairs":len(finished),"incomplete_pairs":len(context)-len(finished),
                "both_contexts_correct_and_changed":sum(r["both_correct_and_changed"] for r in finished),
                "conditional_adaptation_rate":bootstrap_mean([float(r["both_correct_and_changed"]) for r in finished],strata=[r["axis"]+":"+r["default_case"] for r in finished],repetitions=repetitions,seed=seed+100),
                "conditional_adaptation_binomial_reference":wilson_interval(sum(r["both_correct_and_changed"] for r in finished),len(finished)),
                "same_prediction_despite_target_change":sum(not r["prediction_changed"] for r in finished),
                "by_axis":{},"by_axis_default_case":{}}
    for axis in sorted({r["axis"] for r in context}):
        values=[r for r in finished if r["axis"]==axis]
        adaptation["by_axis"][axis]={"complete_pairs":len(values),"both_correct_and_changed":sum(r["both_correct_and_changed"] for r in values),
            "rate":bootstrap_mean([float(r["both_correct_and_changed"]) for r in values],strata=[r["axis"]+":"+r["default_case"] for r in values],repetitions=repetitions,seed=seed+101)}
    for axis,case in sorted({(r["axis"],r["default_case"]) for r in context}):
        values=[r for r in finished if r["axis"]==axis and r["default_case"]==case]
        adaptation["by_axis_default_case"][axis+":"+case]={"complete_pairs":len(values),
            "both_correct_and_changed":sum(r["both_correct_and_changed"] for r in values),
            "rate":bootstrap_mean([float(r["both_correct_and_changed"]) for r in values],strata=[r["axis"]+":"+r["default_case"] for r in values],repetitions=repetitions,seed=seed+102),
            "interpretation":"Predefined authored axis/layout stratum, not a demographic user subgroup or causal population effect."}
    return tests, adaptation, context


def _profile_groups(rows, cohort_path, manifest, minimum_users, repetitions, seed):
    if cohort_path is None:
        return {"status":"not_requested"}
    expected=manifest.get("source_cohort_sha256")
    if expected and file_hash(cohort_path)!=expected:
        raise ValueError("Source cohort does not match frozen study")
    cohort=read_json(cohort_path)
    profiles={u["user_id"]:u.get("dimensions",{}) for u in cohort.get("users",[])}
    if any(r["user_id"] not in profiles for r in rows):
        raise ValueError("Selected users missing from source cohort")
    output=[]
    fields=sorted({k for r in rows for k in profiles[r["user_id"]]})
    for field in fields:
        for condition in sorted({r["condition"] for r in rows}):
            categories=defaultdict(list)
            for row in rows:
                if row["condition"]==condition:
                    value=profiles[row["user_id"]].get(field)
                    categories["Unknown" if value is None else str(value)].append(row)
            for category,selected in sorted(categories.items()):
                complete=[r for r in selected if r["score"]["status"]=="completed"]
                successes=sum(r["score"]["support_correct"] for r in complete)
                suppressed=len(complete)<minimum_users
                output.append({"native_feature":field,"category":category,"condition":condition,
                    "selected_users":len(selected),"completed_users":len(complete),"passes":successes,
                    "estimate_suppressed_small_group":suppressed,
                    "estimate":None if suppressed else _bootstrap_rows(complete,lambda r:r["score"]["support_correct"],repetitions,seed),
                    "no_observed_within_group_variation":bool(complete and len({r["score"]["support_correct"] for r in complete})==1)})
    return {"status":"exploratory_descriptive_only","minimum_users_for_interval_display":minimum_users,
        "category_tests_performed":False,"causal_effect_estimated":False,
        "warning":"Source categories were not randomized interventions. Counts and associations cannot explain why a user group succeeds or fails. No subgroup significance claims are generated; small-group interval suppression is a display rule, not a statistical validity guarantee.",
        "groups":output}


def analyze(study_dir, run_dirs, *, source_cohort=None, repetitions=2000, seed=20261102, minimum_group_users=10):
    if not run_dirs or type(seed) is not int or type(minimum_group_users) is not int or minimum_group_users<1:
        raise ValueError("Supply runs, integer seed and a positive group display threshold")
    manifest,config,rows,runs=_load_inputs(study_dir,run_dirs)
    conditions=[c for c in manifest.get("conditions",[]) if any(r["condition"]==c for r in rows)]
    conditions.extend(sorted({r["condition"] for r in rows}-set(conditions)))
    summaries=_condition_summary(rows,conditions,repetitions,seed)
    pairs,adaptation,context=_paired_summaries(rows,repetitions,seed)
    all_scores=[r["score"]["support_correct"] for r in rows if r["score"]["status"]=="completed"]
    result={"schema_version":"1.0","analysis_version":VERSION,"study_protocol":manifest.get("protocol"),
        "study_manifest_sha256":json_hash(manifest),"study_source_users":manifest.get("users"),
        "selected_users":len({r["user_id"] for r in rows}),"selected_queries":len(rows),
        "completed_queries":sum(r["score"]["status"]=="completed" for r in rows),
        "error_queries":sum(r["score"]["status"]=="error" for r in rows),
        "pending_queries":sum(r["score"]["status"]=="pending" for r in rows),"configuration":config,
        "conditions":summaries,"planned_paired_comparisons":pairs,"context_adaptation":adaptation,
        "profile_categories":_profile_groups(rows,source_cohort,manifest,minimum_group_users,repetitions,seed),
        "all_completed_support_outcomes_constant":bool(all_scores and len(set(all_scores))==1),
        "nonconstant_completed_support_outcomes_observed":bool(all_scores and len(set(all_scores))>1),
        "profile_category_causal_effects_identified":False,
        "inference_unit":"user; fields and repeated condition queries are not independent users",
        "user_bootstrap_design":{"method":"Within axis × default-case cells, resample users with replacement and retain observed metric-eligible cell counts; paired metrics retain each user's paired outcomes. Task/template design remains fixed.",
            "selected_user_stratum_counts":dict(sorted(Counter(_design_stratum(next(r for r in rows if r['user_id']==u)) for u in {r['user_id'] for r in rows}).items())),
            "partial_run_qualification":"Metric intervals retain completed eligible counts within cells, not unobserved selections. Missing outcomes remain disclosed in denominators."},
        "source_run_receipts":runs,"new_model_calls":0,"new_robot_policy_executions":0,
        "scope":"Inference response contracts on the measured task(s), not performance of 1000 users across 100 robot tasks. No legacy A/B task labels are joined as global users.",
        "limits":["Intervals resample observed users and hold authored task/template choices fixed.",
                  "Profile-category output is descriptive and cannot establish causal mechanisms.",
                  "A ceiling outcome has no observed group performance variation to explain.",
                  "Missing context is assessed by supported partial information and clarification, not forced persona classification."]}
    return result,rows,context


def _write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def plot_results(result, rows, context, output_dir):
    """Draw scientific figures from observed records only; optional matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap,BoundaryNorm
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        import numpy as np
    except ImportError as error:
        raise RuntimeError("Install optional matplotlib and numpy to draw analysis figures") from error
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none"})
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=True)
    conditions=list(result["conditions"])
    axes={r["user_id"]:r["axis"] for r in rows}
    users=sorted(axes,key=lambda u:(axes[u],hashlib.sha256(u.encode()).hexdigest()))
    names={u:f"U{i+1:03d}" for i,u in enumerate(users)}
    mapping=[{"anonymous_user":names[u],"source_user_id":u,"decision_axis_stratum":axes[u]} for u in users]
    _write_json(output/"private_user_mapping.json",mapping)
    lookup={(r["user_id"],r["condition"]):r for r in rows}
    data=np.zeros((len(users),len(conditions)),dtype=int)
    for i,user in enumerate(users):
        for j,condition in enumerate(conditions):
            row=lookup.get((user,condition))
            if row is None: data[i,j]=0;continue
            score=row["score"]
            if score["status"]=="pending":data[i,j]=0
            elif score["status"]=="error":data[i,j]=5
            elif score["support_correct"]:data[i,j]=2 if score["clarification_requested"] else 1
            else:data[i,j]=4 if score["clarification_requested"] else 3
    colors=["#eeeeee","#188579","#4976b6","#ca5549","#dfa14c","#6c526f"]
    cmap=ListedColormap(colors);norm=BoundaryNorm(np.arange(-0.5,6.5),6)
    fig,(ax,bar)=plt.subplots(1,2,figsize=(7.1,3.9),gridspec_kw={"width_ratios":[1,1.2]})
    fig.subplots_adjust(left=.10,right=.99,bottom=.27,top=.82,wspace=.40)
    ax.imshow(data,aspect="auto",interpolation="nearest",cmap=cmap,norm=norm)
    labels=[PLOT_LABELS.get(c,LABELS.get(c,c.replace('_','\n'))) for c in conditions]
    ax.set_xticks(range(len(conditions)),labels,fontsize=8)
    ticks=np.unique(np.linspace(0,len(users)-1,min(len(users),8),dtype=int));ax.set_yticks(ticks,[names[users[i]] for i in ticks],fontsize=8)
    axis_counts=Counter(axes.values())
    axis_note="; ".join(f"{a}: {n}" for a,n in sorted(axis_counts.items()) if a!="unspecified")
    ax.set_ylabel("Paired users"+("\n"+axis_note if axis_note else ""),fontsize=8);ax.set_title("(a) Paired user responses",loc="left",fontweight="bold",fontsize=9)
    boundaries=[i for i in range(1,len(users)) if axes[users[i]]!=axes[users[i-1]]]
    for boundary in boundaries:ax.axhline(boundary-.5,color="white",lw=2)
    means=[];low=[];high=[]
    for condition in conditions:
        estimate=result["conditions"][condition]["evidence_response_agreement"]
        if estimate is None:means.append(float('nan'));low.append(0);high.append(0)
        else:
            m=100*estimate["mean"];means.append(m);low.append(m-100*estimate["ci95"][0]);high.append(100*estimate["ci95"][1]-m)
    pos=np.arange(len(conditions));bar.bar(pos,means,color="#337f8e",width=.62,zorder=3)
    reference=[result["conditions"][c]["evidence_response_binomial_reference"] for c in conditions]
    reference_low=[max(0,m-100*s["interval95"][0]) if s else 0 for m,s in zip(means,reference)]
    reference_high=[max(0,100*s["interval95"][1]-m) if s else 0 for m,s in zip(means,reference)]
    bar.errorbar(pos+.07,means,yerr=[reference_low,reference_high],fmt="none",ecolor="#b5bec7",capsize=2,lw=1.1,zorder=4)
    bar.errorbar(pos,means,yerr=[low,high],fmt="none",ecolor="#243d4b",capsize=3,lw=1.1,zorder=4)
    for i,condition in enumerate(conditions):
        stat=result["conditions"][condition]
        height=means[i] if math.isfinite(means[i]) else 0
        bar.text(i,min(height+3,104),f"{stat['evidence_response_passes']}/{stat['completed_users']}" if stat['completed_users'] else "pending",ha="center",va="bottom",fontsize=8)
    bar.set_xticks(pos,labels,fontsize=8)
    bar.set_ylim(0,113);bar.set_yticks([0,25,50,75,100]);bar.set_ylabel("Evidence-response agreement (%)")
    bar.set_title("(b) Response-contract agreement",loc="left",fontweight="bold",fontsize=9);bar.grid(axis="y",alpha=.2,zorder=0);bar.spines[['top','right']].set_visible(False)
    bar.legend(handles=[Line2D([0],[0],color="#243d4b",lw=1.2,label="95% user bootstrap"),
                        Line2D([0],[0],color="#b5bec7",lw=1.2,label="95% Wilson reference")],
               loc="lower left",fontsize=7.5,framealpha=.95,edgecolor="none")
    backend=result.get("configuration",{}).get("backend")
    backend_label={"astra":"Astra","oracle":"Privileged oracle (offline)","rules":"Limited parser (offline)"}.get(backend,backend or "Saved inference")
    effort=result.get("configuration",{}).get("effort")
    if backend=="astra" and effort:backend_label+=f" ({effort})"
    coverage=f"{backend_label}: {result['selected_users']} selected users; {result['completed_queries']}/{result['selected_queries']} queries completed"
    fig.suptitle(coverage,fontsize=9.5,fontweight="bold",y=.98)
    legend=[Patch(facecolor=colors[i],label=label) for i,label in enumerate(["Pending/not selected","Correct requirements","Correct clarification","Incorrect answer","Incorrect clarification","Error/invalid"])]
    fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.53,.005),ncol=3,frameon=False,fontsize=7.5,columnspacing=1.3,handlelength=1.4)
    files=[]
    for ext in ['pdf','svg','png']:
        p=output/("user_condition_overview."+ext);fig.savefig(p,dpi=180,bbox_inches="tight");files.append(p.name)
    plt.close(fig)
    if context:
        labels=["Both correct\nand changed","Default only\ncorrect","Switch only\ncorrect","Neither correct","Incomplete"]
        counts=[sum(r['complete'] and r['both_correct_and_changed'] for r in context),
                sum(r['complete'] and r['default_correct'] and not r['switch_correct'] for r in context),
                sum(r['complete'] and not r['default_correct'] and r['switch_correct'] for r in context),
                sum(r['complete'] and not r['default_correct'] and not r['switch_correct'] for r in context),
                sum(not r['complete'] for r in context)]
        fig,ax=plt.subplots(figsize=(7.1,2.8),layout="constrained")
        ax.bar(range(5),counts,color=['#188579','#dfa14c','#ca5549','#6c526f','#c7c7c7'])
        for i,count in enumerate(counts):ax.text(i,count+.02*max(1,max(counts)),str(count),ha='center',fontsize=9)
        ax.set_xticks(range(5),labels,fontsize=8);ax.set_ylabel('Paired users');ax.set_ylim(0,max(1,max(counts))*1.2)
        ax.set_title('Context-dependent adaptation: same user, changed relevant context',fontsize=10)
        ax.spines[['top','right']].set_visible(False)
        for ext in ['pdf','svg','png']:
            p=output/('context_adaptation.'+ext);fig.savefig(p,dpi=180,bbox_inches='tight');files.append(p.name)
        plt.close(fig)
    return files


def write_analysis(result,rows,context,output_dir,*,figures=True):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    _write_json(output/"analysis.json",result)
    audit=[]
    for row in rows:
        score=row["score"]
        if score["status"]=="completed" and score["support_correct"] and not score.get("cached_score_disagreements"):
            continue
        audit.append({"query_id":row["query_id"],"source_user_hash":hashlib.sha256(row["user_id"].encode()).hexdigest(),
            "condition":row["condition"],"axis":row["axis"],"status":score["status"],
            "resolved_preferences":score.get("resolved_preferences"),
            "supported_preferences":row["contract"]["supported_preferences"],
            "clarification_expected":row["contract"]["expected_clarification"],
            "clarification_requested":score.get("clarification_requested"),
            "cached_score_disagreements":score.get("cached_score_disagreements",[])})
    _write_json(output/"private_response_audit.json",{"scope":"Local query-level discrepancy audit; aggregate diagnostics are in analysis.json. No semantic failure mechanism is inferred from a mismatched output alone.","rows":audit})
    plots=plot_results(result,rows,context,output) if figures else []
    _write_json(output/"figure_manifest.json",{"analysis_version":VERSION,"files":plots,
        "caption":"User-paired Task1 inference outcomes. Short condition labels denote explicit baseline (Base), irrelevant load (Noise), context default (Ctx-D), context switch (Ctx-S), missing context (Miss.), and unresolved conflict (Conf.). Colors distinguish supported requirements, appropriate clarification, incorrect responses, errors and pending selections. Bars show agreement among completed queries; labels show passes/completed. Dark intervals resample users within axis-by-default-layout cells, retaining observed metric-eligible cell counts and holding the authored task/template design fixed. Gray Wilson intervals are a binomial-model reference assuming independent exchangeable responses within each condition; they are not a human-population guarantee. A sample constant within every resampling cell has a degenerate empirical bootstrap. No physical robot success is measured.",
        "privacy":"private_user_mapping.json and private_response_audit.json are local audit data; do not publish them as figure assets.",
        "coverage":{"study_source_users":result["study_source_users"],"selected_users":result["selected_users"],"completed_queries":result["completed_queries"],"selected_queries":result["selected_queries"]}})
    return {"output_dir":str(output),"selected_users":result["selected_users"],"selected_queries":result["selected_queries"],"completed_queries":result["completed_queries"],"figures":plots}


def _task_bootstrap(values, repetitions, seed):
    estimate = bootstrap_mean(values, repetitions=repetitions, seed=seed)
    if estimate is not None:
        estimate["tasks"] = estimate.pop("users")
        estimate["resampling_design"]="simple_tasks"
        estimate["interpretation"] = "Tasks are the resampling unit; all cases in a task stay together. This descriptive interval does not test equal case success probabilities."
    return estimate


def analyze_historical_cases(aggregate_path, *, models=None, seed_blocks=None, repetitions=2000,
                             null_repetitions=10000, seed=20261102):
    """Separate task-local analysis; it never joins A/B case labels to users.

    The observed maximum-minus-minimum is nonnegative even under exchangeable
    cases. A conditional randomization null holds each task's total successes
    and case sizes fixed, then reallocates successes among case slots.
    """
    try:
        import numpy as np
    except ImportError as error:
        raise RuntimeError("Install optional numpy for the historical conditional-null analysis") from error
    if type(null_repetitions) is not int or null_repetitions < 100:
        raise ValueError("Use at least 100 conditional-null repetitions")
    source = read_json(aggregate_path)
    blocks=read_json(seed_blocks) if seed_blocks is not None else None
    available = source.get("models", {})
    names = list(models) if models else [n for n in ("deepseek_v4.1_flash", "opus55_cli") if n in available]
    if not names or len(set(names)) != len(names) or any(n not in available for n in names):
        raise ValueError("Select distinct models present in the historical aggregate")
    seeds = source.get("seeds")
    expected_trials = source.get("expected_trials_per_case")
    if (type(expected_trials) is not int or expected_trials < 1 or not isinstance(seeds, list)
            or len(seeds) != expected_trials or len(set(seeds)) != len(seeds)):
        raise ValueError("Historical aggregate requires an explicit common trial/seed plan")
    if blocks is not None and (blocks.get("seed_order")!=seeds or blocks.get("metric")!=source.get("metric")):
        raise ValueError("Seed-block artifact and aggregate use different seeds or metrics")
    output = {}
    for model_index, name in enumerate(names):
        model = available[name]
        by_task, unique = defaultdict(list), set()
        for case in model.get("cases", []):
            identifier = (case.get("task_id"), case.get("case_id"))
            if identifier in unique or type(identifier[0]) is not int or not isinstance(identifier[1], str):
                raise ValueError("Historical case IDs must be unique task/case pairs")
            unique.add(identifier)
            y, n, planned = (case.get(k) for k in ("y_strict", "n_scored", "n_planned"))
            if any(type(v) is not int for v in (y, n, planned)) or not 0 <= y <= n <= planned or planned != expected_trials:
                raise ValueError("Invalid historical strict-success counts")
            observed_seeds = case.get("scored_seeds", [])
            complete = n == planned and sorted(observed_seeds) == sorted(seeds)
            if len(observed_seeds) != n or len(set(observed_seeds)) != len(observed_seeds) or not set(observed_seeds) <= set(seeds):
                raise ValueError("Historical scored seeds and counts disagree")
            if case.get("complete") is not complete:
                raise ValueError("Historical case completeness flag disagrees with count/seed plan")
            by_task[identifier[0]].append(case)
        declarations = {t["task_id"]: t for t in model.get("tasks", [])}
        if len(declarations) != len(model.get("tasks", [])) or set(declarations) != set(by_task):
            raise ValueError("Historical task declarations and case IDs disagree")
        tasks = []
        for task_id, cases in sorted(by_task.items()):
            declaration = declarations[task_id]
            if sorted(declaration.get("case_ids", [])) != sorted(c["case_id"] for c in cases):
                raise ValueError("Historical task's planned cases disagree")
            complete = all(c["complete"] for c in cases)
            if declaration.get("complete_for_primary_gap") is not complete:
                raise ValueError("Historical task completeness flag disagrees with its cases")
            if not complete:
                continue
            rates = [c["y_strict"] / c["n_scored"] for c in cases]
            successes = [c["y_strict"] for c in cases]
            gap, macro = max(rates)-min(rates), sum(rates)/len(rates)
            for key, calculated in (("case_gap",gap),("task_macro_success",macro)):
                if key in declaration and not math.isclose(declaration[key], calculated, abs_tol=1e-12):
                    raise ValueError("Historical supplied task rate disagrees with case counts")
            tasks.append({"task_id":task_id, "case_ids":[c["case_id"] for c in cases],
                "successes":successes, "trials_per_case":expected_trials,
                "case_rates":rates, "task_macro_success":macro, "case_gap":gap,
                "pattern":"all_zero" if not any(successes) else "all_cases_nonzero" if all(successes) else "partial_cases_nonzero"})
        if not tasks:
            raise ValueError("No fully observed historical task cohort")
        rng = np.random.default_rng(seed + model_index)
        null_gaps = np.zeros(null_repetitions, dtype=float)
        for task in tasks:
            allocation = rng.multivariate_hypergeometric([expected_trials]*len(task["case_ids"]),
                                                        sum(task["successes"]), size=null_repetitions)
            null_gaps += (allocation.max(axis=1)-allocation.min(axis=1))/expected_trials/len(tasks)
        gaps = [t["case_gap"] for t in tasks]
        macros = [t["task_macro_success"] for t in tasks]
        observed = sum(gaps)/len(gaps)
        # Tolerance preserves the >= tail when floating-point accumulation differs.
        upper_count = int(np.count_nonzero(null_gaps >= observed - 1e-12))
        p = (1 + upper_count)/(1 + null_repetitions)
        patterns = Counter(t["pattern"] for t in tasks)
        output[name] = {"complete_tasks":len(tasks), "planned_tasks":len(by_task),
            "excluded_incomplete_tasks":len(by_task)-len(tasks), "complete_task_ids":[t["task_id"] for t in tasks],
            "task_macro_success":_task_bootstrap(macros,repetitions,seed+model_index),
            "mean_within_task_case_gap":_task_bootstrap(gaps,repetitions,seed+100+model_index),
            "tasks_case_gap_at_least_0_5":sum(g>=.5 for g in gaps),
            "outcome_patterns":{key:patterns[key] for key in ("all_zero","partial_cases_nonzero","all_cases_nonzero")},
            "all_zero_task_fraction":patterns["all_zero"]/len(tasks),
            "conditional_case_exchangeability_null":{
                "observed_mean_gap":observed, "null_mean_gap":float(null_gaps.mean()),
                "null_reference_interval95":np.quantile(null_gaps,[.025,.975]).tolist(),
                "upper_tail_exceedance_count":upper_count, "p_monte_carlo_upper":p,
                "monte_carlo_repetitions":null_repetitions, "seed":seed+model_index,
                "method":"Within each complete task, condition on total successes and case sizes; allocate successes by multivariate hypergeometric sampling. Average max-minus-min case rates across tasks. Upper tail uses (1+exceedances)/(1+B).",
                "limits":"Exploratory conditional-exchangeability diagnostic, not a causal persona-effect test. A positive empirical gap or its bootstrap lower bound alone does not establish heterogeneity beyond finite-trial noise. No seed-block correction is claimed."},
            "source_report_sha256":model.get("source_sha256"),
            "source_runtime_commit":model.get("runtime_source_commit"),
            "protocol":model.get("protocol"), "strict_field_validation":model.get("strict_field_validation"),
            "failure_component_note":model.get("failure_component_note"), "tasks":tasks}
        if blocks is not None:
            block_model=blocks.get("models",{}).get(name)
            if not isinstance(block_model,dict) or block_model.get("source_sha256")!=model.get("source_sha256"):
                raise ValueError("Seed-block artifact and aggregate use different source reports")
            block_tasks={t["task_id"]:t for t in block_model.get("tasks",[])}
            if len(block_tasks)!=len(block_model.get("tasks",[])) or set(block_tasks)!={t["task_id"] for t in tasks}:
                raise ValueError("Seed-block complete task cohort differs from aggregate")
            block_rng=np.random.default_rng(seed+1000+model_index)
            blocked_gaps=np.zeros(null_repetitions,dtype=float)
            for task in tasks:
                block=block_tasks[task["task_id"]]
                case_ids=block.get("case_ids",[])
                matrix=block.get("strict_success_by_seed_case")
                if (sorted(case_ids)!=sorted(task["case_ids"]) or block.get("seeds")!=seeds
                        or not isinstance(matrix,list) or len(matrix)!=expected_trials
                        or any(not isinstance(row,list) or len(row)!=len(case_ids) or any(type(v) is not int or v not in (0,1) for v in row) for row in matrix)):
                    raise ValueError("Invalid seed-by-case binary matrix")
                matrix=np.array(matrix,dtype=int)
                columns=matrix.sum(axis=0).tolist()
                if ({c:v for c,v in zip(case_ids,columns)}!={c:v for c,v in zip(task["case_ids"],task["successes"])}
                        or block.get("case_success_counts",columns)!=columns
                        or block.get("seed_success_counts",matrix.sum(axis=1).tolist())!=matrix.sum(axis=1).tolist()):
                    raise ValueError("Seed-block outcomes disagree with audited case counts")
                allocation=np.zeros((null_repetitions,len(case_ids)),dtype=int)
                for row_total in matrix.sum(axis=1).tolist():
                    allocation+=block_rng.multivariate_hypergeometric([1]*len(case_ids),row_total,size=null_repetitions)
                blocked_gaps+=(allocation.max(axis=1)-allocation.min(axis=1))/expected_trials/len(tasks)
            upper_count=int(np.count_nonzero(blocked_gaps>=observed-1e-12))
            output[name]["seed_blocked_case_exchangeability_null"]={
                "observed_mean_gap":observed,"null_mean_gap":float(blocked_gaps.mean()),
                "null_reference_interval95":np.quantile(blocked_gaps,[.025,.975]).tolist(),
                "upper_tail_exceedance_count":upper_count,"p_monte_carlo_upper":(1+upper_count)/(1+null_repetitions),
                "monte_carlo_repetitions":null_repetitions,"seed":seed+1000+model_index,
                "method":"Independently permute case labels within every task and matched seed, preserving that seed's total successes. Average the resulting max-minus-min case rates across tasks. Upper tail uses (1+exceedances)/(1+B).",
                "limits":"Exploratory case-label exchangeability diagnostic conditional on each task/seed outcome total. Preserves shared reset-seed difficulty; does not establish a causal persona-inference mechanism or generalization to new tasks."}
        output[name]["primary_null"]="seed_blocked_case_exchangeability_null" if blocks is not None else "conditional_case_exchangeability_null"
    adjusted = holm_adjust([output[n]["conditional_case_exchangeability_null"]["p_monte_carlo_upper"] for n in names])
    for name, p in zip(names, adjusted):
        output[name]["conditional_case_exchangeability_null"]["p_Holm_adjusted_selected_policy_family"] = p
    if blocks is not None:
        adjusted=holm_adjust([output[n]["seed_blocked_case_exchangeability_null"]["p_monte_carlo_upper"] for n in names])
        for name,p in zip(names,adjusted):
            output[name]["seed_blocked_case_exchangeability_null"]["p_Holm_adjusted_selected_policy_family"]=p
    return {"schema":"prb.separate_historical_case_analysis/1", "analysis_version":VERSION,
        "source_aggregate_sha256":file_hash(aggregate_path), "metric":source.get("metric"),
        "source_seed_blocks_sha256":file_hash(seed_blocks) if seed_blocks is not None else None,
        "unit":"task-local authored persona case; not a persistent MatrAIx user",
        "scope":"Historical physical-policy outcomes are analyzed separately from new user-profile inference. Case A/B/C labels do not identify the same person across tasks. Different complete-task subsets and model budgets prevent an unqualified controlled policy ranking.",
        "test_family":{"status":"exploratory", "models":names, "correction":"Holm over the explicitly selected policy family, separately for the primary seed-blocked null and the unblocked sensitivity null when both are present"},
        "forbidden_interpretations":source.get("forbidden_interpretations",[]),
        "requirement_families":source.get("requirement_families"),
        "models":output, "new_model_calls":0,"new_robot_policy_executions":0}


def plot_historical_cases(result, output_dir):
    """Observed gaps beside their finite-trial null and all-zero-task counts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import numpy as np
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"pdf.fonttype":42,"svg.fonttype":"none"})
    names=list(result["models"])
    friendly={"deepseek_v4.1_flash":"DeepSeek V4.1 Flash","opus55_cli":"Opus 5.5 / CLI","opus55_api":"Opus 5.5 / API"}
    positions=np.arange(len(names));width=.3
    fig,(gap,patterns)=plt.subplots(1,2,figsize=(7.1,3.3),gridspec_kw={"width_ratios":[1.1,1]})
    fig.subplots_adjust(left=.09,right=.99,bottom=.25,top=.81,wspace=.58)
    observed=[100*result["models"][n]["mean_within_task_case_gap"]["mean"] for n in names]
    null_keys={n:result["models"][n].get("primary_null","conditional_case_exchangeability_null") for n in names}
    baseline=[100*result["models"][n][null_keys[n]]["null_mean_gap"] for n in names]
    gap.bar(positions-width/2,observed,width,color="#188579",label="Observed gap",zorder=3)
    blocked=all(null_keys[n]=="seed_blocked_case_exchangeability_null" for n in names)
    gap.bar(positions+width/2,baseline,width,color="#c1cbd5",label="Seed-blocked null" if blocked else "Finite-trial null",zorder=3)
    for offset,values,key,interval in [(-width/2,observed,"mean_within_task_case_gap","ci95"),(width/2,baseline,None,"null_reference_interval95")]:
        bounds=[result["models"][n][key or null_keys[n]][interval] for n in names]
        gap.errorbar(positions+offset,values,yerr=[[max(0,m-100*c[0]) for m,c in zip(values,bounds)],[max(0,100*c[1]-m) for m,c in zip(values,bounds)]],fmt="none",capsize=3,color="#243d4b",lw=1,zorder=4)
    for i,n in enumerate(names):
        m=result["models"][n]
        upper=100*m["mean_within_task_case_gap"]["ci95"][1]
        gap.text(i,upper+1.4,f"{m['complete_tasks']} complete tasks",ha="center",fontsize=8)
    gap.set_xticks(positions,[friendly.get(n,n) for n in names],fontsize=8)
    gap.set_ylabel("Mean within-task case gap (pp)",fontsize=8.5)
    gap.set_ylim(0,max(35,max(observed+baseline)+13))
    gap.set_title("(a) Case gap and finite-trial null",loc="left",fontsize=9,fontweight="bold")
    gap.legend(frameon=False,fontsize=8,loc="upper left");gap.grid(axis="y",alpha=.2,zorder=0)
    left=np.zeros(len(names));colors=["#d7dce0","#dfa14c","#188579"]
    for key,label,color in zip(["all_zero","partial_cases_nonzero","all_cases_nonzero"],["No case succeeds","Some cases ≥1 success","All cases ≥1 success"],colors):
        values=[100*result["models"][n]["outcome_patterns"][key]/result["models"][n]["complete_tasks"] for n in names]
        patterns.barh(positions,values,left=left,color=color,label=label,height=.5)
        for i,(start,value) in enumerate(zip(left,values)):
            if value>=12:patterns.text(start+value/2,i,str(result["models"][names[i]]["outcome_patterns"][key]),ha="center",va="center",fontsize=8,color="#16343d")
        left+=np.array(values)
    labels=[f"{friendly.get(n,n)}\nmean strict {format_percentage(result['models'][n]['task_macro_success']['mean'])}" for n in names]
    patterns.set_yticks(positions,labels,fontsize=8);patterns.invert_yaxis();patterns.set_xlim(0,100)
    patterns.set_xlabel("Complete tasks (%)");patterns.set_title("(b) Cases with any success",loc="left",fontsize=9,fontweight="bold")
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,["No case succeeds","Some cases ≥1 success","All cases ≥1 success"])],
               loc="lower center",bbox_to_anchor=(.53,.015),frameon=False,fontsize=8,ncol=3,columnspacing=1.4,handlelength=1.5)
    for ax in (gap,patterns):ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Historical physical execution: task-local persona cases",fontsize=10,fontweight="bold",y=.98)
    files=[]
    for ext in ("pdf","svg","png"):
        p=output/("historical_persona_case_variation."+ext);fig.savefig(p,dpi=180,bbox_inches="tight");files.append(p.name)
    plt.close(fig)
    return files


def write_historical_analysis(result,output_dir,*,figures=True):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    _write_json(output/"historical_case_analysis.json",result)
    plots=plot_historical_cases(result,output) if figures else []
    _write_json(output/"historical_figure_manifest.json",{"analysis_version":VERSION,"files":plots,
        "caption":"Historical task-local persona variation; these cases are distinct from the new MatrAIx-user inference cohort. Observed bars show the mean maximum-minus-minimum published strict case rate, with task-bootstrap intervals. Gray bars show the mean under the primary conditional exchangeability null, with null reference intervals (not confidence intervals). When the seed-block artifact is supplied, case labels are permuted independently within matched task/seed blocks, preserving shared seed difficulty; the unblocked hypergeometric null is retained as sensitivity analysis in JSON. Pattern counts require at least one success in a case, not success on every trial. All-zero tasks are shown explicitly. Complete-task subsets and policy budgets differ.",
        "metric_qualification":result["metric"],"test_family":result["test_family"]})
    return {"output_dir":str(output),"models":{n:m["complete_tasks"] for n,m in result["models"].items()},"figures":plots}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study")
    parser.add_argument("--run",nargs='+',dest='runs')
    parser.add_argument("--source-cohort")
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--bootstrap-repetitions",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261102)
    parser.add_argument("--minimum-group-users",type=int,default=10)
    parser.add_argument("--no-figures",action='store_true')
    parser.add_argument("--legacy-case-aggregates",help="Analyze a separately audited task-local physical-case aggregate")
    parser.add_argument("--legacy-models",nargs='+',help="Default legacy family: DeepSeek and Opus CLI")
    parser.add_argument("--legacy-seed-blocks",help="Audited task-by-seed binary matrices for a seed-block-preserving primary null")
    parser.add_argument("--null-repetitions",type=int,default=10000)
    args=parser.parse_args(argv)
    try:
        output={}
        if bool(args.study)!=bool(args.runs):
            raise ValueError("Supply --study and --run together")
        if not args.study and not args.legacy_case_aggregates:
            raise ValueError("Supply a study/run or --legacy-case-aggregates")
        if args.study:
            result,rows,context=analyze(args.study,args.runs,source_cohort=args.source_cohort,repetitions=args.bootstrap_repetitions,seed=args.seed,minimum_group_users=args.minimum_group_users)
            output["user_study"]=write_analysis(result,rows,context,args.output_dir,figures=not args.no_figures)
        if args.legacy_case_aggregates:
            legacy=analyze_historical_cases(args.legacy_case_aggregates,models=args.legacy_models,seed_blocks=args.legacy_seed_blocks,repetitions=args.bootstrap_repetitions,null_repetitions=args.null_repetitions,seed=args.seed)
            output["separate_historical_cases"]=write_historical_analysis(legacy,args.output_dir,figures=not args.no_figures)
    except (OSError,ValueError,RuntimeError,TypeError) as error:
        print(str(error),file=sys.stderr);return 1
    print(json.dumps(output,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
