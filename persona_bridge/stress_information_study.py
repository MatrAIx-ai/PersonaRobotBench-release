"""Versioned harder Task 1 profile inference; frozen historical studies stay intact.

Preparation and inspection are CPU-only. Evaluation reuses the existing Astra
mapper. Answerable challenges and missing-information controls have separate
endpoints; the desired difficulty is never substituted for an observed score.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import information_study as base
from .context_study import _load_study, _select
from .memory import DEFAULT_INSTRUCTION, build_inference_request
from .memory_pipeline import file_hash, json_hash, read_json
from .profile_information_metrics import validate_contract


VERSION = "profile-stress-information-study/2.0"
PRIMARY = ("context_level_2_neutral", "context_stress_level_0", "context_stress_level_1")
UNCERTAINTY = ("vague", "no_task_evidence")
CONDITIONS = PRIMARY + UNCERTAINTY


def implementation_hashes():
    root = Path(__file__).parent
    return {name: file_hash(root / name) for name in (
        "stress_information_study.py", "profile_context_stress.py",
        "profile_context_challenge.py", "context_information_study.py")}


def selection_ids(paths):
    """Read explicit prior selections, never infer exclusions from outcomes."""
    excluded = set()
    for path in paths:
        item = read_json(path)
        users = item.get("global_user_ids", item.get("user_ids"))
        if not isinstance(users, list) or any(not isinstance(u, str) or not u for u in users):
            raise ValueError("Selection file needs a list of nonempty user IDs")
        excluded.update(users)
    return excluded


def prepare(source_study, output_dir, *, selection_size=20, seed=202611061,
            variants=tuple(range(8)), exclude_user_ids=(), role="development"):
    from .profile_context_challenge import transform_context
    from .profile_context_stress import (neutralize_evidence_ids, randomize_generated_record_times,
                                         transform_stress, transform_uncertainty)

    if type(seed) is not int or role not in ("development", "held_out"):
        raise ValueError("Require an integer seed and an explicit study role")
    variants = tuple(variants)
    if (not variants or len(set(variants)) != len(variants)
            or any(type(v) is not int or v < 0 for v in variants)):
        raise ValueError("Select distinct nonnegative wording variants")
    if isinstance(exclude_user_ids, str):
        raise ValueError("Excluded users must be a collection")
    exclusions = set(exclude_user_ids)
    if any(not isinstance(u, str) or not u for u in exclusions):
        raise ValueError("Excluded user IDs must be nonempty strings")
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Preparation output must be empty")
    source_manifest, source_pairs = _load_study(source_study)
    eligible = [(q, c) for q, c in source_pairs if c["user_id"] not in exclusions]
    selected, selection = _select(eligible, selection_size, seed, 0, 1, ("context_default",))
    if len(selected) != selection_size:
        raise ValueError("Require exactly one baseline query per selected user")
    queries, contracts, requests, audits = [], [], [], []
    for index, (original, private) in enumerate(selected):
        variant = variants[index % len(variants)]
        neutral = neutralize_evidence_ids(
            *randomize_generated_record_times(
                *transform_context(original, private, level=2, variant=variant), variant=variant), variant=variant)
        transforms = [(PRIMARY[0], neutral)]
        transforms.extend((PRIMARY[level + 1], transform_stress(original, private, level=level, variant=variant))
                          for level in (0, 1))
        transforms.extend((condition, neutralize_evidence_ids(
            *transform_uncertainty(original, private, condition, variant=variant), variant=variant))
                          for condition in UNCERTAINTY)
        for condition, (query, contract, audit) in transforms:
            checked = validate_contract(contract)
            if checked["identifiable"] != (condition in PRIMARY):
                raise ValueError("Answerability differs from the predeclared condition")
            if query["instruction"] != DEFAULT_INSTRUCTION:
                raise ValueError("Every condition must use the same user instruction")
            identifier = f"stress-v2-{index:06d}-{condition}"
            query["query_id"] = contract["query_id"] = identifier
            query["condition"] = contract["condition"] = condition
            query["template_variant"] = contract["template_variant"] = variant
            request = build_inference_request(query["evidence"], query["instruction"])
            queries.append(query)
            contracts.append(contract)
            requests.append({"query_id": identifier, "request": request, "request_sha256": json_hash(request)})
            audits.append({"query_id": identifier, "audit": audit,
                           "frozen_public_sha256": json_hash(query),
                           "assembled_mapper_request_sha256": json_hash(request)})
    files = {"public/queries.jsonl": queries, "private/contracts.jsonl": contracts,
             "public/mapper_requests.jsonl": requests, "private/authoring_audits.jsonl": audits}
    for name, rows in files.items():
        base._write_rows(root / name, rows)
    base._write(root / "private/selection.json", selection)
    manifest = {
        "protocol": base.VERSION, "stress_protocol": VERSION, "study_role": role,
        "family": "scoped_personal_context_with_neutral_record_ids",
        "frozen_before_inference": True, "target": "accuracy_on_answerable_profiles",
        "desired_answerable_accuracy": 0.75, "target_is_not_an_observed_result": True,
        "users": len(selected), "queries": len(queries), "conditions": list(CONDITIONS),
        "primary_answerable_conditions": list(PRIMARY), "ambiguity_conditions": list(UNCERTAINTY),
        "variants": list(variants), "seed": seed,
        "source_manifest_sha256": json_hash(source_manifest),
        "source_cohort_sha256": source_manifest.get("source_cohort_sha256"),
        "source_users": source_manifest["users"], "excluded_users": len(exclusions),
        "excluded_user_ids_sha256": json_hash(sorted(exclusions)),
        "selection_summary": {key: selection[key] for key in ("method", "global_strata", "selection_size")},
        "implementation_sha256": base.implementation_hashes(),
        "stress_implementation_sha256": implementation_hashes(),
        "input_modality": "text", "new_robot_executions": 0, "new_simulator_runs": 0,
        "native_profile_dimensions_preserved": 20,
        "profile_extensions": "Authored task evidence; not additional measured MatrAIx attributes",
        "record_ids": "Neutral per-case identifiers; all constructed records reach the mapper",
        "mapper_plan": {"backend": "astra", "model": "gpt-6-astra", "reasoning_effort": "medium"},
        "files": {name: file_hash(root / name) for name in (*files, "private/selection.json")},
        "scoring": "All three answerable conditions are retained; vague and absent evidence are separate. No fitted mixture or test-error selection.",
        "data_note": "Source-derived profiles remain local research artifacts under upstream terms",
    }
    base._write(root / "manifest.json", manifest)
    return manifest


def _load(study_dir):
    from .profile_context_stress import derive_neutral_context_support, derive_stress_support

    manifest = read_json(Path(study_dir) / "manifest.json")
    if manifest.get("stress_protocol") != VERSION:
        raise ValueError("Unsupported stress information study")
    if manifest.get("stress_implementation_sha256") != implementation_hashes():
        raise ValueError("Frozen stress implementation changed; prepare a new version")
    manifest, pairs = base._load(study_dir)
    for query, contract in pairs:
        checked = validate_contract(contract)
        if query["condition"] not in CONDITIONS or checked["identifiable"] != (query["condition"] in PRIMARY):
            raise ValueError("Frozen stress answerability differs from its declared condition")
        if query["instruction"] != DEFAULT_INSTRUCTION:
            raise ValueError("Frozen stress instruction changed")
        if query["condition"] in PRIMARY:
            derive = derive_neutral_context_support if query["condition"] == PRIMARY[0] else derive_stress_support
            supported, _ = derive(query["evidence"])
            if supported != checked["supported"]:
                raise ValueError("Frozen target disagrees with independently derived public support")
    return manifest, pairs


def inspect(study_dir):
    manifest, _ = _load(study_dir)
    report = base.inspect(study_dir)
    report["stress_family"] = {key: manifest[key] for key in (
        "stress_protocol", "study_role", "family", "primary_answerable_conditions",
        "ambiguity_conditions", "stress_implementation_sha256", "mapper_plan")}
    report["achieved_accuracy"] = None
    return report


def response_coverage(pairs, records):
    """Expose malformed completed answers separately from unanswered errors.

    Valid-output accuracy is accompanied by an endpoint counting invalid model
    completions as incorrect. Missing receipts leave completion unverified.
    """
    result = {}
    for label, selected in (("answerable", [(q, c) for q, c in pairs if c["public_target_identifiable"]]),
                            ("uncertainty", [(q, c) for q, c in pairs if not c["public_target_identifiable"]])):
        valid = invalid = unclassified = errors = pending = correct = 0
        for query, contract in selected:
            record = records.get(query["query_id"])
            if record is None:
                pending += 1
            elif record.get("status") == "completed":
                rescored = base.score(record["inference"], contract)
                valid += 1
                correct += int(rescored["answerable_accuracy"] if label == "answerable"
                               else rescored["exact_supported_response"])
            elif record.get("status") == "error":
                if any(r.get("completed_turns", 0) or r.get("agent_messages", 0)
                       for r in record.get("mapper_receipts", [])):
                    if record.get("error_kind") in ("invalid_schema", "invalid_output", "invalid_response", "response_validation"):
                        invalid += 1
                    else:
                        unclassified += 1
                else:
                    errors += 1
            else:
                raise ValueError("Unknown saved inference status")
        answered = valid + invalid + unclassified
        result[label] = {
            "selected": len(selected), "valid_completed": valid, "model_completed_invalid": invalid,
            "model_completed_postprocessing_or_unclassified_error": unclassified,
            "unanswered_or_completion_unverified_errors": errors, "pending": pending,
            "correct": correct, "valid_response_coverage_selected": valid / len(selected) if selected else None,
            "accuracy_valid_responses": correct / valid if valid else None,
            "accuracy_all_confirmed_model_completions": correct / answered if answered and not unclassified else None,
            "accuracy_bounds_with_unclassified_completed_errors":
                [correct / answered, (correct + unclassified) / answered] if answered else None,
            "correct_recovery_fraction_selected": correct / len(selected) if selected else None,
        }
    return result


def evaluate(study_dir, output_dir, *, model="gpt-6-astra", effort="medium", **kwargs):
    manifest, pairs = _load(study_dir)
    if model != "gpt-6-astra" or effort != "medium":
        raise ValueError("This study fixes Astra medium; another mapper needs a new protocol")
    backend = kwargs.pop("backend", "astra")
    if backend != "astra" or kwargs.pop("resolver", None) is not None:
        raise ValueError("This study requires the existing Astra mapper; custom/rules resolvers are outside its protocol")
    original = base.evaluate(study_dir, output_dir, backend="astra", model=model, effort=effort, **kwargs)
    records = {r["query_id"]: r for path in (Path(output_dir) / "records").glob("*.json")
               for r in [read_json(path)]}
    sidecar = {"protocol": VERSION, "study_role": manifest["study_role"],
               "study_manifest_sha256": json_hash(manifest),
               "response_coverage": response_coverage(pairs, records),
               "original_report": "report.json", "desired_answerable_accuracy": 0.75,
               "target_is_not_an_observed_result": True,
               "metric_note": "Target agreement; citation membership alone does not establish semantic grounding.",
               "new_robot_executions": 0}
    base._write(Path(output_dir) / "stress_report.json", sidecar)
    return {**original, "stress_evaluation": sidecar}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source-study", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--users", type=int, default=20)
    p.add_argument("--seed", type=int, default=202611061)
    p.add_argument("--variants", nargs="+", type=int, default=list(range(8)))
    p.add_argument("--exclude-selection", action="append", default=[])
    p.add_argument("--role", choices=("development", "held_out"), default="development")
    p = sub.add_parser("inspect")
    p.add_argument("--study", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--study", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-launches", type=int, required=True)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--min-ram-gib", type=float, default=2)
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--max-new-requests", type=int)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.source_study, args.output, selection_size=args.users, seed=args.seed,
                         variants=args.variants, exclude_user_ids=selection_ids(args.exclude_selection), role=args.role)
    elif args.command == "inspect":
        result = inspect(args.study)
    else:
        result = evaluate(args.study, args.output, backend="astra", max_launches=args.max_launches,
                          timeout_s=args.timeout, min_ram_gib=args.min_ram_gib,
                          retry_errors=args.retry_errors, max_new_requests=args.max_new_requests)
    import json
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
