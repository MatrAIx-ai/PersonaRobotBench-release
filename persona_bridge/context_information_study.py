"""Frozen context-composition challenges using the existing information runner.

This wrapper adds a separately pinned challenge family without changing the
implementation used by earlier frozen information studies. It never starts a
robot policy or simulator. All model settings and recovery controls are delegated
to ``information_study.evaluate``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import information_study as base
from .context_study import _load_study, _select
from .memory import DEFAULT_INSTRUCTION, build_inference_request
from .memory_pipeline import file_hash, json_hash, read_json
from .profile_information import transform_profile
from .profile_information_metrics import validate_contract


CONTEXT_VERSION = "profile-context-information-study/1.0"
DEFAULT_LEVELS = (0, 1, 2)
AMBIGUITY_CONDITIONS = ("vague", "no_task_evidence")


def context_implementation_hashes():
    """Pin only this extension; the base runner retains its own source hashes."""
    root = Path(__file__).parent
    return {name: file_hash(root / name) for name in
            ("context_information_study.py", "profile_context_challenge.py")}


def prepare(source_study, output_dir, *, selection_size=4, seed=20261105,
            levels=DEFAULT_LEVELS, include_ambiguity=True, exclude_user_ids=(),
            variants=(0, 1, 2)):
    """Freeze paired context levels and optional ambiguity controls per user."""
    from .profile_context_challenge import LEVELS, transform_context

    if type(seed) is not int:
        raise ValueError("Selection seed must be an integer")
    levels, variants = tuple(levels), tuple(variants)
    if (not levels or any(type(level) is not int or level not in LEVELS for level in levels)
            or len(set(levels)) != len(levels)):
        raise ValueError("Select distinct supported context levels")
    if (not variants or any(type(variant) is not int or variant < 0 for variant in variants)
            or len(set(variants)) != len(variants)):
        raise ValueError("Select distinct nonnegative integer wording variants")
    if type(include_ambiguity) is not bool:
        raise ValueError("include_ambiguity must be a boolean")
    if isinstance(exclude_user_ids, str):
        raise ValueError("Excluded user IDs must be a collection, not a string")
    exclusions = set(exclude_user_ids)
    if any(not isinstance(user, str) or not user for user in exclusions):
        raise ValueError("Excluded user IDs must be nonempty strings")
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Preparation output must be empty")
    source_manifest, source_pairs = _load_study(source_study)
    eligible = [(query, contract) for query, contract in source_pairs
                if contract["user_id"] not in exclusions]
    selected, selection = _select(eligible, selection_size, seed, 0, 1, ("context_default",))
    primary_conditions = ["context_level_" + str(level) for level in levels]
    conditions = primary_conditions + (list(AMBIGUITY_CONDITIONS) if include_ambiguity else [])
    queries, contracts, requests, audits = [], [], [], []
    for index, (original, original_contract) in enumerate(selected):
        variant = variants[index % len(variants)]
        transforms = []
        for level in levels:
            query, contract, audit = transform_context(original, original_contract, level=level, variant=variant)
            transforms.append(("context_level_" + str(level), query, contract, audit))
        if include_ambiguity:
            for condition in AMBIGUITY_CONDITIONS:
                query, contract, audit = transform_profile(original, original_contract, condition, variant=variant)
                transforms.append((condition, query, contract, audit))
        for condition, query, contract, audit in transforms:
            if query["instruction"] != DEFAULT_INSTRUCTION:
                raise ValueError("Context challenges must preserve the shared user instruction")
            validate_contract(contract)
            if condition in primary_conditions and not contract["public_target_identifiable"]:
                raise ValueError("Primary context levels must have a supported complete persona")
            if condition in AMBIGUITY_CONDITIONS and contract["public_target_identifiable"]:
                raise ValueError("Ambiguity controls must not receive a forced complete public target")
            transformed_public_sha256 = json_hash(query)
            identifier = f"context-information-{index:06d}-{condition}"
            query["query_id"] = contract["query_id"] = identifier
            query["condition"] = contract["condition"] = condition
            query["template_variant"] = contract["template_variant"] = variant
            request = build_inference_request(query["evidence"], query["instruction"])
            queries.append(query)
            contracts.append(contract)
            requests.append({"query_id": identifier, "request": request, "request_sha256": json_hash(request)})
            audits.append({"query_id": identifier, "audit": audit,
                           "transformed_public_sha256": transformed_public_sha256,
                           "frozen_public_sha256": json_hash(query),
                           "assembled_mapper_request_sha256": json_hash(request)})
    files = {"public/queries.jsonl": queries, "private/contracts.jsonl": contracts,
             "public/mapper_requests.jsonl": requests, "private/authoring_audits.jsonl": audits}
    for name, rows in files.items():
        base._write_rows(root / name, rows)
    base._write(root / "private/selection.json", selection)
    manifest = {
        "protocol": base.VERSION,
        "context_protocol": CONTEXT_VERSION,
        "family": "context_composition_with_separate_ambiguity_controls",
        "frozen_before_inference": True,
        "target": "accuracy_on_answerable_profiles",
        "desired_answerable_accuracy": 0.75,
        "target_is_not_an_observed_result": True,
        "users": len(selected), "queries": len(queries), "conditions": conditions,
        "levels": list(levels), "include_ambiguity": include_ambiguity,
        "primary_answerable_conditions": primary_conditions,
        "ambiguity_conditions": list(AMBIGUITY_CONDITIONS) if include_ambiguity else [],
        "variants": list(variants), "seed": seed,
        "source_manifest_sha256": json_hash(source_manifest),
        "source_cohort_sha256": source_manifest.get("source_cohort_sha256"),
        "source_users": source_manifest["users"], "excluded_users": len(exclusions),
        "excluded_user_ids_sha256": json_hash(sorted(exclusions)),
        "selection_summary": {key: selection[key] for key in ("method", "global_strata", "selection_size")},
        "implementation_sha256": base.implementation_hashes(),
        "context_implementation_sha256": context_implementation_hashes(),
        "input_modality": "text", "new_robot_executions": 0, "new_simulator_runs": 0,
        "files": {name: file_hash(root / name) for name in (*files, "private/selection.json")},
        "scoring": "Primary answerable accuracy uses identifiable context levels; ambiguity is scored separately. No fitted 75-percent mixture.",
        "data_note": "Source-derived profiles remain local research artifacts under upstream terms",
    }
    base._write(root / "manifest.json", manifest)
    return manifest


def _load(study_dir):
    """Validate the extension source pin before handing data to the base loader."""
    manifest = read_json(Path(study_dir) / "manifest.json")
    if manifest.get("context_protocol") != CONTEXT_VERSION:
        raise ValueError("Unsupported context information study")
    if manifest.get("context_implementation_sha256") != context_implementation_hashes():
        raise ValueError("Frozen context implementation changed; prepare a new study")
    return base._load(study_dir)


def evaluate(study_dir, output_dir, **kwargs):
    """Validate this family, then use the unchanged mapper, metrics and recovery."""
    _load(study_dir)
    return base.evaluate(study_dir, output_dir, **kwargs)


def inspect(study_dir):
    manifest, _ = _load(study_dir)
    result = base.inspect(study_dir)
    result["context_family"] = {key: manifest[key] for key in
                                ("context_protocol", "family", "levels", "primary_answerable_conditions",
                                 "ambiguity_conditions", "context_implementation_sha256")}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source-study", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--users", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261105)
    p.add_argument("--levels", nargs="+", type=int, choices=DEFAULT_LEVELS, default=list(DEFAULT_LEVELS))
    p.add_argument("--no-ambiguity", action="store_true")
    p.add_argument("--variants", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--exclude-selection", action="append", default=[])
    p = sub.add_parser("inspect")
    p.add_argument("--study", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--study", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--backend", choices=("rules", "astra"), required=True)
    p.add_argument("--model", default="gpt-6-astra")
    p.add_argument("--effort", default="medium")
    p.add_argument("--max-launches", type=int)
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--min-ram-gib", type=float, default=2)
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--max-new-requests", type=int)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        exclusions = set()
        for name in args.exclude_selection:
            selection = read_json(name)
            users = selection.get("global_user_ids", selection.get("user_ids"))
            if not isinstance(users, list):
                parser.error("Selection file needs global_user_ids or user_ids")
            exclusions.update(users)
        result = prepare(args.source_study, args.output, selection_size=args.users, seed=args.seed,
                         levels=args.levels, include_ambiguity=not args.no_ambiguity,
                         exclude_user_ids=exclusions, variants=args.variants)
    elif args.command == "inspect":
        result = inspect(args.study)
    else:
        if args.backend == "astra" and not args.max_launches:
            parser.error("Astra needs an explicit --max-launches budget")
        result = evaluate(args.study, args.output, backend=args.backend, model=args.model, effort=args.effort,
                          max_launches=args.max_launches, timeout_s=args.timeout, min_ram_gib=args.min_ram_gib,
                          retry_errors=args.retry_errors, max_new_requests=args.max_new_requests)
    import json
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
