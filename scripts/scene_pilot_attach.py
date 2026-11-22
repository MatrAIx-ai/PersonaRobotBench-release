"""Bind optional authored scenery to the exact replay and released sample identity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote


def canonical_dataset(value):
    # Explicit released display names; never normalize subject/sample IDs.
    return {"Gait3D": "gait3d", "WLASL": "wlasl", "NTU RGB+D 120": "ntu120",
            "ActionSense": "actionsense", "AUTSL": "autsl", "ARCTIC": "arctic",
            "EPIC-KITCHENS-100": "epic_kitchens"}.get(value, value)


def v2d_source_identity(data, source_files):
    """Read identity from actual V2D sequence metadata, never from the scene plan.

    Directory reads expose the Hive sequence_id column; direct Parquet-file
    reads may omit it. In that case the input's sequence_id= partition supplies
    the same released identifier. Conflicting row/partition values fail closed.
    Only the two documented generic-object routes are supported here.
    """
    ids = set()
    row_id = data.get("sequence_id")
    if row_id is not None:
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("Invalid V2D source sequence_id")
        ids.add(row_id)
    for filename in source_files:
        partitions = {unquote(p.name.split("=", 1)[1]) for p in Path(filename).parents
                      if p.name.startswith("sequence_id=")}
        if len(partitions) > 1:
            raise ValueError("Conflicting V2D source sequence_id partitions")
        ids.update(partitions)
    if len(ids) != 1:
        raise ValueError("Require one unambiguous V2D source sequence_id")
    sequence_id = ids.pop()
    arctic = re.fullmatch(r"dataset_(s[0-9]+)_([A-Za-z0-9_]+_(?:grab|use)_[0-9]+)", sequence_id)
    actionsense = re.fullmatch(r"((S[0-9]+)_split[0-9]+_label[0-9]+)_rgb_reconstruction", sequence_id)
    if arctic:
        user, sequence = arctic.groups()
        identity = {"source_dataset": "arctic", "sample_id": user + "/" + sequence, "user_id": user}
    elif actionsense:
        sample, user = actionsense.groups()
        identity = {"source_dataset": "actionsense", "sample_id": sample, "user_id": user}
    else:
        raise ValueError("Unsupported V2D source sequence_id for authored scene identity")
    return {**identity, "source_sequence_id": sequence_id}


def load_verified_plan(path, report):
    if path is None:
        return None
    path = Path(path).resolve()
    plan = json.loads(path.read_text())
    manifest_path = Path(plan["sample_manifest"]).resolve()
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != plan["sample_manifest_sha256"]:
        raise ValueError("Scene source manifest changed")
    manifest = json.loads(manifest_path.read_text())
    if canonical_dataset(manifest.get("dataset")) != canonical_dataset(plan["dataset"]):
        raise ValueError("Scene dataset does not match manifest")
    samples = [s for s in manifest["samples"] if s["sample_id"] == plan["sample_id"]]
    if len(samples) != 1 or samples[0]["user_id"] != plan["user_id"]:
        raise ValueError("Scene requires the exact released sample/user identity")
    for key, plan_key in (("source_dataset", "dataset"), ("sample_id", "sample_id"), ("user_id", "user_id")):
        actual, expected = report.get(key), plan[plan_key]
        if not isinstance(actual, str) or not actual:
            raise ValueError(f"Scene requires source-verified replay identity: {key}")
        if key == "source_dataset":
            actual, expected = canonical_dataset(actual), canonical_dataset(expected)
        if actual != expected:
            raise ValueError(f"Scene/replay identity mismatch: {key}")
    replay_hashes = {s["sha256"] for s in report.get("source_files", [])}
    if report.get("motion_sha256"):
        replay_hashes.add(report["motion_sha256"])
    if plan["source_motion_sha256"] not in replay_hashes:
        raise ValueError("Scene plan belongs to a different motion artifact")
    if (plan.get("environment_kind") != "authored_standard_test_environment"
            or plan.get("source_environment_reconstructed") is not False
            or plan.get("actor_motion_modified") is not False
            or plan.get("physical_interaction_validated") is not False
            or plan.get("personalized_goal_state_task_success") != "NOT_EVALUATED"):
        raise ValueError("Authored scenery must not claim reconstruction or physical task success")
    report["source_dataset"] = plan["dataset"]
    report["sample_id"] = plan["sample_id"]
    report["user_id"] = plan["user_id"]
    report["semantic_action"] = samples[0]["action"]
    report["explicit_persona"] = samples[0].get("explicit_persona", {})
    report["primary_metric"] = {"name": "personalized_goal_state_task_success", "status": "NOT_EVALUATED", "value": None}
    report["scene_environment"] = {"plan_file": str(path),
        "plan_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "plan": plan}
    return plan


def attach_verified_plan(stage, plan, report):
    if plan is None:
        return
    from scene_pilot_environment import add_authored_environment
    paths = add_authored_environment(stage, plan)
    report["scene_environment"]["authored_prim_paths"] = paths
