"""Immutable snapshots of existing Task 1 labels before profile corruption.

Canonical defaults and the original conditional records are separate artifacts.
This module never edits a profile, reassigns a persona, or starts inference.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil

from .memory_pipeline import file_hash, json_hash, read_json

VERSION = "persona-label-freeze/task1/1.0"
FILES = (
    "private/source_manifest.json", "private/source_queries.jsonl",
    "private/source_contracts.jsonl", "private/canonical_labels.jsonl",
    "private/canonical_contracts.jsonl", "public_task_personas.json",
)


def _rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_rows(path, rows):
    with Path(path).open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def freeze_source_task1(source_study, output_dir):
    """Copy the existing source bytes and bind every canonical label to them."""
    from .context_study import _load_study
    from .profile_study import _native_preferences

    source, out = Path(source_study), Path(output_dir)
    if out.exists():
        raise ValueError("Gold snapshot output must not exist")
    source_manifest, pairs = _load_study(source)
    options = _native_preferences()
    canonical = [(q, c) for q, c in pairs if q["condition"] == "context_default"]
    if len(canonical) != source_manifest["users"] or len({c["user_id"] for _, c in canonical}) != len(canonical):
        raise ValueError("Require one current canonical contract per source user")
    labels = []
    for query, contract in canonical:
        label = contract.get("intended_case")
        if label not in options or contract.get("expected_preferences") != options[label]:
            raise ValueError("An existing canonical label disagrees with native persona definitions")
        labels.append({"user_id": contract["user_id"], "task_id": 1,
                       "frozen_persona": label, "frozen_preferences": deepcopy(contract["expected_preferences"]),
                       "source_query_id": query["query_id"], "source_query_sha256": json_hash(query),
                       "source_contract_sha256": json_hash(contract)})
    (out / "private").mkdir(parents=True)
    for name, relative in ((FILES[0], "manifest.json"), (FILES[1], "public/queries.jsonl"),
                           (FILES[2], "private/contracts.jsonl")):
        shutil.copyfile(source / relative, out / name)
        if file_hash(source / relative) != file_hash(out / name):
            raise ValueError("Source changed while its snapshot was copied")
    _write_rows(out / FILES[3], labels)
    _write_rows(out / FILES[4], [c for _, c in canonical])
    with (out / FILES[5]).open("x") as stream:
        json.dump(options, stream, sort_keys=True, indent=2)
    manifest = {
        "protocol": VERSION, "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_source": "Existing context-study condition=context_default",
        "source_manifest_sha256": json_hash(source_manifest),
        "source_cohort_sha256": source_manifest.get("source_cohort_sha256"),
        "source_users": source_manifest["users"], "canonical_task_id": 1,
        "canonical_labels": len(labels), "class_counts": dict(Counter(r["frozen_persona"] for r in labels)),
        "retained_source_conditional_rows": len(pairs),
        "conditional_row_note": "All conditional contracts remain byte-identical; canonical defaults do not replace switched or unresolved targets.",
        "labels_changed": 0, "before_corruption_or_inference": True,
        "source_preferences_origin": "Existing authored synthetic Task1 preferences; not inferred from demographic values",
        "native_persona_sources_sha256": source_manifest["task_source_sha256"],
        "files": {name: file_hash(out / name) for name in FILES},
    }
    with (out / "manifest.json").open("x") as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2)
    # Hash validation is authoritative; read-only permissions also prevent
    # accidental writes by ordinary tooling.
    for name in (*FILES, "manifest.json"):
        os.chmod(out / name, 0o444)
    load_freeze(out)
    return manifest


def load_freeze(snapshot_dir):
    """Validate immutable source/target binding; return manifest, labels, options."""
    root = Path(snapshot_dir)
    manifest = read_json(root / "manifest.json")
    if (manifest.get("protocol") != VERSION or manifest.get("canonical_task_id") != 1
            or manifest.get("labels_changed") != 0 or manifest.get("before_corruption_or_inference") is not True
            or set(manifest.get("files", {})) != set(FILES)):
        raise ValueError("Unsupported or altered persona-label freeze")
    for name, expected in manifest["files"].items():
        if file_hash(root / name) != expected:
            raise ValueError("Frozen source/ground-truth file changed: " + name)
    original = read_json(root / FILES[0])
    if (json_hash(original) != manifest.get("source_manifest_sha256")
            or original.get("source_cohort_sha256") != manifest.get("source_cohort_sha256")
            or original.get("users") != manifest.get("source_users")
            or original.get("task_source_sha256") != manifest.get("native_persona_sources_sha256")
            or original.get("files", {}).get("public/queries.jsonl") != manifest["files"][FILES[1]]
            or original.get("files", {}).get("private/contracts.jsonl") != manifest["files"][FILES[2]]):
        raise ValueError("Frozen source manifest binding differs")
    options = read_json(root / FILES[5])
    if set(options) != {"A", "B"} or options["A"] == options["B"]:
        raise ValueError("Require the original two distinct native Task1 personas")
    queries, contracts = _rows(root / FILES[1]), _rows(root / FILES[2])
    if len(queries) != len(contracts) or len(queries) != manifest.get("retained_source_conditional_rows"):
        raise ValueError("Frozen conditional source counts differ")
    canonical, seen = {}, set()
    for query, contract in zip(queries, contracts):
        identifier = query.get("query_id")
        if (identifier in seen or identifier != contract.get("query_id")
                or ("condition" in contract and query.get("condition") != contract["condition"])
                or query.get("evidence", {}).get("user_id") != contract.get("user_id")):
            raise ValueError("Frozen conditional query/user bindings differ")
        seen.add(identifier)
        if query["condition"] == "context_default":
            user = contract["user_id"]
            if user in canonical:
                raise ValueError("Duplicate canonical source user")
            canonical[user] = (query, contract)
    labels, stored = {}, _rows(root / FILES[4])
    label_rows = _rows(root / FILES[3])
    expected_count = manifest["source_users"]
    if not len(canonical) == len(stored) == len(label_rows) == manifest.get("canonical_labels") == expected_count:
        raise ValueError("Frozen canonical label counts differ")
    for row, retained in zip(label_rows, stored):
        user = row.get("user_id")
        if user in labels or user not in canonical:
            raise ValueError("Frozen label source identity differs")
        query, contract = canonical[user]
        label = row.get("frozen_persona")
        if (retained != contract or row.get("task_id") != 1
                or row.get("source_query_id") != query["query_id"]
                or row.get("source_query_sha256") != json_hash(query)
                or row.get("source_contract_sha256") != json_hash(contract)
                or label != contract.get("intended_case") or label not in options
                or row.get("frozen_preferences") != contract.get("expected_preferences")
                or row["frozen_preferences"] != options[label]):
            raise ValueError("Frozen persona/target was relabeled or disconnected from its source")
        labels[user] = deepcopy(row)
    if dict(Counter(row["frozen_persona"] for row in labels.values())) != manifest.get("class_counts"):
        raise ValueError("Frozen class counts differ")
    return manifest, labels, options


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("freeze")
    p.add_argument("--source-study", required=True)
    p.add_argument("--output", required=True)
    p = commands.add_parser("inspect")
    p.add_argument("--snapshot", required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        manifest = freeze_source_task1(args.source_study, args.output)
    else:
        manifest, _, _ = load_freeze(args.snapshot)
    print(json.dumps({key: manifest[key] for key in (
        "protocol", "source_users", "canonical_task_id", "canonical_labels", "class_counts",
        "retained_source_conditional_rows", "labels_changed", "source_cohort_sha256")}, indent=2))


if __name__ == "__main__":
    main()
