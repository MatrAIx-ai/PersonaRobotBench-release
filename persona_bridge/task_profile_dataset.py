"""Task-scoped preference tests over unchanged, previously frozen users.

The existing cohort freezes Task 1 labels only. Task 2's frozen-only arm
therefore measures clarification under missing evidence, not A/B accuracy.
An optional, separately declared synthetic-memory extension creates new Task 2
labels independently of Task 1. This module never writes files or calls models.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from .catalog import case_preferences, load_task
from scripts.task_registry import ALL_TASKS


PROTOCOL = "task-profile-pilot/1.0"
ARMS = ("frozen_only", "task2_extension")
DEFAULT_SEED = 20261109
_TASK2_TERMS = re.compile(
    r"\b(?:glass(?:es)?|cabinet(?:s)?|rack(?:s)?|cupboard(?:s)?|shelf|shelves|"
    r"drinkware|tumbler(?:s)?|storage)\b", re.IGNORECASE)
_TASK2_EPISODES = {
    "A": (
        "After drying the everyday drinking vessels, I shut two wooden doors in front of them. "
        "Before pouring water the next morning, I opened those same doors to take one out.",
        "When the clean everyday tumblers had dried, I left them behind a pair of closed doors. "
        "At breakfast I opened the doors, took one out, and closed them again.",
    ),
    "B": (
        "After drying the everyday drinking vessels, I left each in the slots of an uncovered "
        "upright stand. Before pouring water the next morning, I lifted one directly from that stand.",
        "When the clean everyday tumblers had dried, I left them on an exposed slotted stand. "
        "At breakfast I took one directly from the stand without opening any doors.",
    ),
}


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_native_catalog(repo_root):
    """Read all registered native alternatives without a simulator dependency.

    Native alternatives are task-local and do not establish user ground truth.
    Legacy history-only cases are retained with ``preferences=None`` and an
    explicit adapter status rather than being advertised as mapping-ready.
    """
    root = Path(repo_root)
    rows = []
    for task_id, _, folder in ALL_TASKS:
        task = load_task(task_id, repo_root=root)
        config_dir = root / "tasks" / folder / "config"
        options = {label: case_preferences(record)
                   for label, record in task.cases.items()}
        rows.append({
            "task_id": task.id, "folder": folder, "title": task.title,
            "instruction": task.instruction, "case_options": options,
            "native_case_count": len(options),
            "native_case_labels": sorted(options),
            "option_adapter_status": ("structured_preferences_available"
                                      if all(v is not None for v in options.values())
                                      else "legacy_case_adapter_required"),
            "user_ground_truth_status": "not_established_by_native_cases",
            "task_config_sha256": file_hash(config_dir / "task.json"),
            "personas_config_sha256": file_hash(config_dir / "personas.json"),
        })
    rows.sort(key=lambda row: row["task_id"])
    ids = [row["task_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("The native registry has duplicate task IDs")
    return {"protocol": "native-task-profile-contract-audit/1.0",
            "task_count": len(rows),
            "native_case_count": sum(row["native_case_count"] for row in rows),
            "identity_scope": "Task-local alternatives; A/B are not cross-task user IDs",
            "tasks": rows}


def _load_source(source_rows):
    if isinstance(source_rows, (str, Path)):
        path = Path(source_rows)
        raw = path.read_bytes()
        lines = [line for line in raw.splitlines(keepends=True) if line.strip()]
        rows = [json.loads(line) for line in lines]
        source = {"kind": "frozen_jsonl_file", "path": str(path.resolve()),
                  "file_sha256": hashlib.sha256(raw).hexdigest()}
        raw_hashes = [hashlib.sha256(line).hexdigest() for line in lines]
    else:
        if not isinstance(source_rows, (list, tuple)):
            raise TypeError("source_rows must be a frozen JSONL path or a sequence of rows")
        rows = deepcopy(list(source_rows))
        source = {"kind": "in_memory_rows", "file_sha256": None,
                  "canonical_rows_sha256": json_hash(rows)}
        raw_hashes = [None] * len(rows)
    if not rows:
        raise ValueError("Frozen source rows must not be empty")
    ids = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("contract"), dict):
            raise ValueError("Each frozen row needs a private contract")
        user_id = row["contract"].get("user_id")
        if not isinstance(user_id, str) or not user_id:
            raise ValueError("Each frozen row needs a nonempty user ID")
        ids.append(user_id)
        request = row.get("request")
        if not isinstance(request, dict):
            raise ValueError("Each frozen row needs its original mapper request")
        for field in ("background", "history"):
            if (not isinstance(request.get(field), list)
                    or any(not isinstance(item, str) or not item.strip()
                           for item in request[field])):
                raise ValueError("Frozen narrative fields must be lists of nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("Select one frozen source row per unique user")
    return rows, source, raw_hashes


def audit_task2_evidence(source_rows):
    """Conservatively flag potential glass-storage mentions for human review.

    Absence of these words is a check for the known frozen Task 1-only corpus,
    not a general semantic recognizer for arbitrary future profiles.
    """
    rows, _, _ = _load_source(source_rows)
    matched = []
    for row in rows:
        hits = []
        for field in ("background", "history"):
            for index, text in enumerate(row["request"][field]):
                terms = sorted({hit.group(0).lower() for hit in _TASK2_TERMS.finditer(text)})
                if terms:
                    hits.append({"field": field, "index": index, "terms": terms})
        if hits:
            matched.append({"user_id": row["contract"]["user_id"], "mentions": hits})
    return {"audited_users": len(rows), "users_with_potential_task2_evidence": len(matched),
            "matched_users": matched,
            "interpretation": "Keyword safety check for the frozen Task1-only corpus; possible matches require review"}


def build_task2_labels(source_rows, *, seed=DEFAULT_SEED):
    """Create a new balanced synthetic label table, independent of Task 1 gold.

    These labels are a benchmark extension. They are not recovered preferences
    from the native MatrAIx attributes or inherited Task 1 case letters.
    Callers should persist this returned private table before inference.
    """
    rows, _, _ = _load_source(source_rows)
    ordered = sorted((row["contract"]["user_id"] for row in rows),
                     key=lambda uid: json_hash([PROTOCOL, "task2-labels", seed, uid]))
    split = (len(ordered) + 1) // 2
    labels = []
    for index, uid in enumerate(ordered):
        label = "A" if index < split else "B"
        variant = int(json_hash(["task2-template", seed, uid]), 16) % len(_TASK2_EPISODES[label])
        history = [_TASK2_EPISODES[label][variant]]
        labels.append({"user_id": uid, "task_id": 2,
                       "expected_persona": label,
                       "expected_preferences": {"glass_storage": "cabinet" if label == "A" else "rack"},
                       "label_status": "new_authored_task2_extension",
                       "authored_task2_history": history,
                       "authored_task2_history_sha256": json_hash(history)})
    return labels


def build_dataset(source_rows, repo_root, *, task_id=2, arms=("frozen_only",),
                  n=20, seed=DEFAULT_SEED):
    """Return ``(manifest, private_rows)``; no files or model calls are made.

    Only Task 2 has an audited missing-evidence contract. Preparing another
    task requires its own user-evidence audit; the generic native catalog is
    available separately. Extension-arm requests append one authored episode
    while preserving the original background and history prefix exactly.
    """
    if type(task_id) is not int or task_id != 2:
        raise ValueError("This pilot currently has an audited contract for Task 2 only")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if not isinstance(arms, (list, tuple)) or not arms or len(set(arms)) != len(arms):
        raise ValueError("Select unique, nonempty arms")
    if any(arm not in ARMS for arm in arms):
        raise ValueError("Unsupported pilot arm")
    source, origin, raw_hashes = _load_source(source_rows)
    if n is None:
        n = len(source)
    if type(n) is not int or not 1 <= n <= len(source):
        raise ValueError("n must be a positive integer no larger than the frozen cohort")
    evidence_audit = audit_task2_evidence(source)
    if evidence_audit["users_with_potential_task2_evidence"]:
        raise ValueError("Source contains potential Task2 evidence; review before assigning a missing-evidence contract")
    task = load_task(task_id, repo_root=repo_root)
    options = {label: case_preferences(case) for label, case in task.cases.items()}
    if options != {"A": {"glass_storage": "cabinet"}, "B": {"glass_storage": "rack"}}:
        raise ValueError("Task2 native alternatives differ from the audited cabinet/rack contract")
    # Freeze the entire task-specific label/evidence pool before sampling users.
    extension_labels = (build_task2_labels(source, seed=seed)
                        if "task2_extension" in arms else None)
    label_by_user = ({item["user_id"]: item["expected_persona"] for item in extension_labels}
                     if extension_labels is not None else {})
    extension_by_user = ({item["user_id"]: item for item in extension_labels}
                         if extension_labels is not None else {})
    ranked = sorted(range(len(source)),
                    key=lambda index: json_hash([PROTOCOL, "sample", seed,
                                                 source[index]["contract"]["user_id"]]))
    if extension_labels is not None:
        strata = {label: [index for index in ranked
                          if label_by_user[source[index]["contract"]["user_id"]] == label]
                  for label in ("A", "B")}
        selected = set(strata["A"][:(n + 1) // 2] + strata["B"][:n // 2])
        indices = [index for index in ranked if index in selected]
    else:
        indices = ranked[:n]
    out = []
    for index in indices:
        original = source[index]
        user_id = original["contract"]["user_id"]
        original_request = original["request"]
        for arm in arms:
            request = {"instruction": task.instruction,
                       "background": deepcopy(original_request["background"]),
                       "history": deepcopy(original_request["history"]),
                       "case_options": deepcopy(options)}
            expected = label_by_user[user_id] if arm == "task2_extension" else None
            if expected is not None:
                request["history"].extend(deepcopy(extension_by_user[user_id]["authored_task2_history"]))
            out.append({
                "query_id": "task-002-" + arm + "-" + json_hash([user_id])[:20],
                "user_id": user_id, "task_id": task_id, "arm": arm,
                "request": request,
                "contract": {"task_id": task_id, "expected_persona": expected,
                             "expected_preferences": deepcopy(options[expected]) if expected else None,
                             "expected_clarification": expected is None,
                             "public_target_identifiable": expected is not None,
                             "label_status": ("new_authored_task2_extension" if expected else "unassigned"),
                             "source_task1_label": original["contract"].get("frozen_label"),
                             "source_task1_contract_sha256": json_hash(original["contract"])},
                "preservation": {"source_row_sha256": json_hash(original),
                                 "source_raw_line_sha256": raw_hashes[index],
                                 "source_request_sha256": json_hash(original_request),
                                 "source_background_sha256": json_hash(original_request["background"]),
                                 "source_history_sha256": json_hash(original_request["history"]),
                                 "source_history_length": len(original_request["history"]),
                                 "background_unchanged": request["background"] == original_request["background"],
                                 "frozen_history_prefix_unchanged": request["history"][:len(original_request["history"])] == original_request["history"],
                                 "appended_task2_history_events": int(expected is not None)},
            })
    config_root = Path(repo_root) / "tasks" / task.folder / "config"
    manifest = {"protocol": PROTOCOL, "task_id": task_id, "task_folder": task.folder,
                "instruction": task.instruction, "case_options": options,
                "source": origin, "source_user_count": len(source),
                "selected_user_count": n, "query_count": len(out), "arms": list(arms),
                "seed": seed,
                "sampling": ("Seeded hash-ranked sample without replacement, balanced by independently frozen Task2 label; same users in each arm"
                             if extension_labels is not None
                             else "Seeded hash-ranked sample without replacement; same users in each arm"),
                "evidence_audit": evidence_audit,
                "source_task1_label_counts": dict(Counter(row["contract"].get("frozen_label") for row in source)),
                "new_task2_labels_sha256": json_hash(extension_labels) if extension_labels is not None else None,
                "task2_label_pool": extension_labels,
                "new_task2_label_counts": (dict(Counter(item["expected_persona"] for item in extension_labels))
                                          if extension_labels is not None else None),
                "selected_task2_label_counts": (dict(Counter(label_by_user[source[i]["contract"]["user_id"]] for i in indices))
                                               if extension_labels is not None else None),
                "task_config_sha256": file_hash(config_root / "task.json"),
                "personas_config_sha256": file_hash(config_root / "personas.json"),
                "private_rows_sha256": json_hash(out),
                "frozen_only_scoring": "Clarification/unsupported-choice behavior; no Task2 A/B accuracy denominator",
                "extension_scoring": "Agreement with new separately authored Task2 labels, not inherited Task1 gold",
                "private_payloads": True, "model_calls": 0, "simulator_runs": 0}
    return manifest, out
