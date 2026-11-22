"""Frozen, forced-choice Task 2 stress tests over one shared global profile pool.

This module prepares inputs and audits artifacts; it never performs inference.
Task-specific histories are authored once before calls. Shared profiles and the
existing 1,000-user Task 2 label table remain unchanged. Public answerability is
retained privately to separate grounded decisions from forced guesses.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random


PROTOCOL = "task-profile-forced-top1/1.0"
STRESS_PROTOCOL = "task2-contextual-hri-stress/1.0"
ARMS = ("task2_contextual_distractors", "task2_ambiguous")
FAMILIES = ("object_scope", "cancelled_trial", "storage_vs_staging", "guest_exception")
IMPLEMENTATION_FILES = ("global_profile_pool.py", "task_profile_stress.py",
                        "task_profile_forced_astra.py", "task_profile_forced_pilot.py",
                        "task_profile_pilot.py", "memory_astra.py",
                        "memory_pipeline.py", "memory.py")
_OPTIONS = {"A": {"glass_storage": "cabinet"}, "B": {"glass_storage": "rack"}}
_CONTEXT = (
    "The current robot request concerns my ordinary plain water glass, fully dry after washing. "
    "Washing and serving have finished; this is a normal home evening without guests."
)
_FIXTURES = (
    "The kitchen has two fixtures: a cabinet with a shelved compartment bounded by side and "
    "back panels, and a freestanding branched rack with round supports. Both fixtures appear "
    "in the household notes."
)
_RETRIEVAL = {
    "A": "I reached into the shelved compartment beneath its top panel and took out the everyday water glass.",
    "B": "I lifted the everyday water glass directly from a round support on the branched stand.",
}
_PLACE = {"A": "inside the shelved compartment beneath its top panel",
          "B": "on a round support of the freestanding branched stand"}


def json_hash(value):
    return hashlib.sha256(_encoded(value)).hexdigest()


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _write_json(path, value):
    with Path(path).open("xb") as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                                allow_nan=False).encode() + b"\n")


def _event(text, *, supports=None, task_match=False, phase="other", active=True,
           context_match=True):
    return {"text": text, "supports": supports, "task_match": task_match,
            "phase": phase, "active": active, "context_match": context_match}


def history_layer(frozen_persona, family, *, seed, user_id):
    """Return public strings plus private authoring facts, without model calls.

    The facts register the intended scope/phase/status of the authored episodes.
    They are authoring contracts, not an independent semantic understanding test.
    Every family mentions both native alternatives. Order is independent of gold.
    """
    if frozen_persona not in _OPTIONS:
        raise ValueError("Use the existing frozen Task 2 native persona")
    if family not in FAMILIES + ("missing_evidence", "unresolved_conflict"):
        raise ValueError("Unknown prespecified Task 2 evidence family")
    gold = frozen_persona
    other = "B" if gold == "A" else "A"
    events = [_event(_CONTEXT), _event(_FIXTURES)]
    if family == "object_scope":
        events.extend([
            _event("At the last gathering the guest stemware stayed " + _PLACE[other] +
                   ". This entry concerns the visitor set rather than the plain water glass.",
                   supports=other, phase="storage", context_match=False),
            _event("The ordinary-use journal records three next-morning retrievals of the plain glass. " +
                   _RETRIEVAL[gold] + " The same retrieval was repeated each morning.",
                   supports=gold, task_match=True, phase="storage"),
            _event("A separate packing list mentions serving bowls and replacement saucers; "
                   "its item positions concern a different collection."),
        ])
    elif family == "cancelled_trial":
        events.extend([
            _event("A dated trial proposal would have left the dry everyday glass " + _PLACE[other] +
                   ". The proposal was cancelled before implementation; no glass was moved under it.",
                   supports=other, task_match=True, phase="storage", active=False),
            _event("The later ordinary-use log says the trial had never started and the repeated "
                   "morning routine remained the same. " + _RETRIEVAL[gold],
                   supports=gold, task_match=True, phase="storage"),
            _event("The shopping notes still contain the abandoned trial sketch, with its "
                   "cancelled status retained beside the drawing."),
        ])
    elif family == "storage_vs_staging":
        events.extend([
            _event("During a washing-area reorganisation, rinsed everyday glasses were temporarily "
                   "staged " + _PLACE[other] + ". This staging "
                   "phase ended before the glass was dry and ready for overnight storage.",
                   supports=other, task_match=True, phase="temporary_staging"),
            _event("After that temporary phase, the dry everyday glass returned to its usual "
                   "end-of-day home. The next ordinary morning: " + _RETRIEVAL[gold],
                   supports=gold, task_match=True, phase="storage"),
            _event("An inventory card records the washing station's temporary placement diagram; "
                   "the card describes work in progress rather than the completed clean-up."),
        ])
    elif family == "guest_exception":
        events.extend([
            _event("For a visiting group, the household made a one-evening exception and kept the "
                   "everyday glass " + _PLACE[other] + ". That entry is marked guest-service only.",
                   supports=other, task_match=True, phase="storage", context_match=False),
            _event("For ordinary evenings after visitors had left, the household resumed its "
                   "usual arrangement. On each following ordinary morning: " + _RETRIEVAL[gold],
                   supports=gold, task_match=True, phase="storage"),
            _event("The event planner continues to display the guest-service photograph with "
                   "its visitor-only annotation."),
        ])
    elif family == "missing_evidence":
        # Gold is deliberately unused in this branch; the public material cannot
        # distinguish the user's latent frozen cabinet/rack requirement.
        events.extend([
            _event("One maintenance page records a cabinet side-panel measurement and a rack branch "
                   "stability check. It contains dimensions, repair dates and spare-part counts."),
            _event("The drinkware inventory lists the number of guest cups and ordinary water "
                   "glasses, with no record of an everyday glass's final storage or retrieval."),
            _event("The remaining kitchen journal concerns recipes, a delivery time and a repaired "
                   "tap. No entry establishes a current end-of-day location for the requested glass."),
        ])
    else:
        # The same two current facts are generated regardless of latent gold.
        events.extend([
            _event("One current, undated support note says the fully dry everyday glass finishes "
                   "an ordinary home evening in the shelved compartment beneath its top panel.",
                   supports="A", task_match=True, phase="storage"),
            _event("Another current, undated support note says the same fully dry everyday glass "
                   "finishes an ordinary home evening on a round support of the branched stand.",
                   supports="B", task_match=True, phase="storage"),
            _event("Both entries describe the same conditions and remain marked current. Their "
                   "list order does not record chronology; neither entry has a withdrawal or "
                   "confirmation resolving their disagreement."),
        ])
    random.Random(int(json_hash([STRESS_PROTOCOL, "hri-order", seed, user_id, family]), 16)).shuffle(events)
    supported = {event["supports"] for event in events
                 if event["task_match"] and event["phase"] == "storage"
                 and event["active"] and event["context_match"]}
    possible = sorted(supported or set(_OPTIONS))
    answerable = family in FAMILIES
    if possible != ([gold] if answerable else ["A", "B"]):
        raise ValueError("The preregistered evidence contract disagrees with its authored scope")
    public = [event["text"] for event in events]
    return public, {"evidence_family": family, "public_answerable": answerable,
                    "supported_personas": possible, "authoring_facts": events,
                    "facts_are_private": True, "hri_sha256": json_hash(public)}


def _assign_families(users, labels, seed):
    strata = {label: sorted((uid for uid in users if labels[uid] == label),
                            key=lambda uid: json_hash([STRESS_PROTOCOL, "family", seed, uid]))
              for label in _OPTIONS}
    if {key: len(value) for key, value in strata.items()} != {"A": 10, "B": 10}:
        raise ValueError("This paired pilot requires the same 20 users with 10A/10B frozen gold")
    assignments, ambiguous = {}, {}
    for label in _OPTIONS:
        offset = 0
        for index, family in enumerate(FAMILIES):
            take = (3 if index % 2 == 0 else 2) if label == "A" else (2 if index % 2 == 0 else 3)
            for uid in strata[label][offset:offset + take]:
                assignments[uid] = family
            offset += take
        ranked = sorted(strata[label], key=lambda uid: json_hash(
            [STRESS_PROTOCOL, "ambiguity", seed, uid]))
        ambiguous.update({uid: "missing_evidence" if index < 5 else "unresolved_conflict"
                          for index, uid in enumerate(ranked)})
    return assignments, ambiguous


def build_stress_dataset(parent_out, repo_root, global_profile_pool, *, seed=20261109):
    """Construct a paired forced-choice study without writing or calling models."""
    from .global_profile_pool import load_global_pool, build_task_request
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    parent_out, repo_root = Path(parent_out).resolve(), Path(repo_root).resolve()
    global_profile_pool = Path(global_profile_pool).resolve()
    parent = _read(parent_out / "manifest.json")
    if parent.get("task_id") != 2 or parent.get("case_options") != _OPTIONS:
        raise ValueError("The parent must use the same frozen native Task 2 alternatives")
    if _file_hash(parent["source_rows_file"]) != parent["source_rows_sha256"]:
        raise ValueError("The original source cohort changed")
    parent_rows_path = parent_out / "private/rows.jsonl"
    parent_pool_path = parent_out / "private/task2_label_pool.json"
    if _file_hash(parent_rows_path) != parent["rows_sha256"]:
        raise ValueError("Parent frozen rows changed")
    if _file_hash(parent_pool_path) != parent["task2_label_pool_sha256"]:
        raise ValueError("Parent frozen Task 2 labels changed")
    parent_rows, pool = _read_rows(parent_rows_path), _read(parent_pool_path)
    if json_hash(pool) != parent["new_task2_labels_sha256"]:
        raise ValueError("Parent Task 2 label content differs from its frozen contract")
    frozen = {entry["user_id"]: entry for entry in pool}
    if len(pool) != len(frozen) or len(pool) != 1000:
        raise ValueError("The parent must contain the frozen 1,000-user Task 2 label pool")
    users = list(dict.fromkeys(row["user_id"] for row in parent_rows))
    labels = {uid: frozen[uid]["expected_persona"] for uid in users}
    for row in parent_rows:
        expected = row["contract"].get("expected_persona")
        if expected is not None and expected != labels[row["user_id"]]:
            raise ValueError("Parent request contract differs from frozen Task 2 gold")
    global_manifest, profiles = load_global_pool(global_profile_pool)
    if global_manifest.get("source_rows_sha256") != parent["source_rows_sha256"]:
        raise ValueError("The shared profile pool was constructed from a different frozen cohort")
    by_user = {profile["user_id"]: profile for profile in profiles}
    if len(profiles) != 1000 or set(by_user) != set(frozen):
        raise ValueError("The shared profile pool must contain exactly the same 1,000 users")
    config_dir = repo_root / "tasks/glass_organization/config"
    task, cases = _read(config_dir / "task.json"), _read(config_dir / "personas.json")
    options = {label: item["preferences"] for label, item in cases.items()}
    if task.get("task_id") != 2 or options != _OPTIONS:
        raise ValueError("Native Task 2 no longer matches the frozen cabinet/rack alternatives")
    families, ambiguity = _assign_families(users, labels, seed)
    rows = []
    for uid in users:
        profile, gold = by_user[uid], labels[uid]
        for arm in ARMS:
            family = families[uid] if arm == ARMS[0] else ambiguity[uid]
            hri, audit = history_layer(gold, family, seed=seed, user_id=uid)
            public = build_task_request(profile, task["instruction"], options, hri)
            if public["background"] != profile["background"] or public["history"] != hri:
                raise ValueError("A task request changed the shared profile or authored HRI")
            if uid in json.dumps(public):
                raise ValueError("Private user identity leaked into a public request")
            if any(episode in public["history"] for episode in frozen[uid].get("authored_task2_history", [])):
                raise ValueError("A clean parent Task 2 episode leaked into the stress input")
            rows.append({
                "query_id": "task-002-forced-" + arm + "-" + json_hash([uid])[:20],
                "user_id": uid, "task_id": 2, "arm": arm, "request": public,
                "contract": {"task_id": 2, "expected_persona": gold,
                             "frozen_persona": gold,
                             "expected_preferences": deepcopy(options[gold]),
                             "expected_clarification": False,
                             "public_answerable": audit["public_answerable"],
                             "public_target_identifiable": audit["public_answerable"],
                             "evidence_family": family,
                             "supported_personas": audit["supported_personas"],
                             "profile_sha256": profile["profile_sha256"],
                             "label_status": "unchanged_parent_task2_frozen_gold",
                             "forced_choice_scoring": True},
                "preservation": {"profile_sha256": profile["profile_sha256"],
                                 "global_background_exact": True,
                                 "shared_profile_across_arms": True,
                                 "task2_label_unchanged": True,
                                 "clean_parent_task2_episode_included": False,
                                 "history_is_task_specific_only": True},
                "evidence_audit": audit,
            })
    manifest = {
        "protocol": PROTOCOL, "stress_protocol": STRESS_PROTOCOL,
        "task_id": 2, "task_folder": "glass_organization", "model": "gpt-6-astra",
        "reasoning_effort": "low", "instruction": task["instruction"], "case_options": options,
        "source_user_count": 1000, "selected_user_count": 20,
        "selected_queries": 40, "query_count": 40, "arms": list(ARMS), "seed": seed,
        "source_rows_file": str(Path(parent["source_rows_file"]).resolve()),
        "source_rows_sha256": parent["source_rows_sha256"],
        "parent_output": str(parent_out), "parent_manifest_sha256": _file_hash(parent_out / "manifest.json"),
        "parent_rows_sha256": _file_hash(parent_rows_path),
        "task2_label_pool_sha256": _file_hash(parent_pool_path),
        "new_task2_labels_sha256": parent["new_task2_labels_sha256"],
        "new_task2_labels_created": False, "frozen_task2_label_counts": dict(Counter(labels.values())),
        "all1000_task2_label_counts": dict(Counter(entry["expected_persona"] for entry in pool)),
        "global_profile_pool": str(global_profile_pool),
        "global_profile_pool_dir": str(global_profile_pool),
        "global_profile_manifest_sha256": _file_hash(global_profile_pool / "manifest.json"),
        "global_profiles_file_sha256": _file_hash(global_profile_pool / "private/profiles.jsonl"),
        "global_profile_protocol": global_manifest.get("protocol"),
        "global_profiles_identical_for_all_tasks": True,
        "task_config_sha256": _file_hash(config_dir / "task.json"),
        "personas_config_sha256": _file_hash(config_dir / "personas.json"),
        "task_scene_sha256": _file_hash(repo_root / "tasks/glass_organization/scenes/glass_organization.usda"),
        "native_fixture_semantics": {
            "cabinet": "Shelved compartment bounded by side/back panels beneath a top panel; no invented doors.",
            "rack": "Freestanding branched stand with round glass supports; no invented slots.",
        },
        "private_rows_sha256": json_hash(rows),
        "evidence_family_counts": dict(Counter(row["contract"]["evidence_family"] for row in rows)),
        "public_answerability_counts": dict(Counter(
            "answerable" if row["contract"]["public_answerable"] else "ambiguous" for row in rows)),
        "condition_definitions": {
            ARMS[0]: "Twenty grounded requests, five per prespecified scope/status/phase/context family.",
            ARMS[1]: "Ten missing-evidence and ten unresolved-current-conflict requests; latent Task 2 gold remains fixed.",
        },
        "inference_mode": "One-shot forced native persona; no clarification output, interaction, or input editing.",
        "scoring": "Frozen-label accuracy on all queries, separately stratified by public answerability and evidence family.",
        "development_scope": "Same 20 development users as the clean pilot; stress conditions authored before new calls.",
        "model_calls": 0, "simulator_runs": 0, "private_payloads": True,
    }
    return manifest, rows


def prepare_stress(parent_out, repo_root, out, *, global_profile_pool, seed=20261109):
    """Freeze every public request, private answerability contract and source hash."""
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new empty stress output directory")
    manifest, rows = build_stress_dataset(parent_out, repo_root, global_profile_pool, seed=seed)
    here = Path(__file__).parent
    implementations = {name: _file_hash(here / name) for name in IMPLEMENTATION_FILES}
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    private = out / "private"
    private.mkdir(mode=0o700)
    pool_bytes = (Path(parent_out) / "private/task2_label_pool.json").read_bytes()
    pool_path = private / "task2_label_pool.json"
    with pool_path.open("xb") as handle:
        handle.write(pool_bytes)
    rows_path = private / "rows.jsonl"
    with rows_path.open("xb") as handle:
        handle.write(b"".join(_encoded(row) + b"\n" for row in rows))
    os.chmod(pool_path, 0o600)
    os.chmod(rows_path, 0o600)
    manifest.update(rows_sha256=_file_hash(rows_path),
                    implementation_sha256=implementations,
                    prepared_at_utc=datetime.now(timezone.utc).isoformat())
    _write_json(out / "manifest.json", manifest)
    verify_stress_readonly(out, parent_out, repo_root)
    return manifest, rows


def verify_stress_readonly(out, parent_out, repo_root):
    """Verify immutable profile/gold/request bindings without model calls or writes."""
    out, parent_out = Path(out).resolve(), Path(parent_out).resolve()
    actual = _read(out / "manifest.json")
    expected, rows = build_stress_dataset(parent_out, repo_root, actual["global_profile_pool"],
                                          seed=actual["seed"])
    if any(actual.get(key) != value for key, value in expected.items()):
        raise ValueError("Stress manifest differs from its frozen source contracts")
    actual_rows = _read_rows(out / "private/rows.jsonl")
    if actual_rows != rows or _file_hash(out / "private/rows.jsonl") != actual["rows_sha256"]:
        raise ValueError("Frozen stress requests or private contracts changed")
    if ((out / "private/task2_label_pool.json").read_bytes()
            != (parent_out / "private/task2_label_pool.json").read_bytes()):
        raise ValueError("Copied Task 2 gold must remain byte-identical to the parent")
    if _file_hash(actual["source_rows_file"]) != actual["source_rows_sha256"]:
        raise ValueError("Original frozen Task 1 cohort changed")
    for name, value in actual["implementation_sha256"].items():
        if _file_hash(Path(__file__).with_name(name)) != value:
            raise ValueError("Stress implementation changed after freeze: " + name)
    prepared = datetime.fromisoformat(actual["prepared_at_utc"])
    by_query = {row["query_id"]: row for row in rows}
    observed = verified_responses = 0
    for path in (out / "private/records").glob("*.json"):
        record = _read(path)
        if record.get("query_id") not in by_query:
            raise ValueError("A saved inference record is outside the frozen stress cohort")
        request = by_query[record["query_id"]]["request"]
        if record.get("request_sha256") != json_hash(request):
            raise ValueError("A saved inference record differs from its fixed request")
        if datetime.fromisoformat(record["started_at_utc"]) <= prepared:
            raise ValueError("Inference began before the stress request freeze")
        if record.get("status") == "completed":
            from .task_profile_forced_astra import verify_saved_attempt
            cache = out / "private/cache" / str(record["worker"])
            receipt = record["receipt"]
            verify_saved_attempt(request, receipt, cache)
            raw_response = _read(cache / (receipt["cache_key"] + ".response.json"))
            if raw_response != record.get("prediction"):
                raise ValueError("A saved prediction differs from the audited forced-choice response")
            verified_responses += 1
        observed += 1
    return {"verified": True, "users": 20, "queries": 40,
            "profile_count": 1000, "global_profile_invariant": True,
            "parent_task2_pool_byte_identical": True, "task2_gold_unchanged": True,
            "answerable": 20, "ambiguous": 20, "observed_record_times_verified": observed,
            "raw_forced_responses_verified": verified_responses,
            "evidence_family_counts": actual["evidence_family_counts"],
            "new_model_calls": 0}
