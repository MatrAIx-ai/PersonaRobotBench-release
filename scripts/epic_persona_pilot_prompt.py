"""Export descriptive EPIC505 history to the existing public handoff schema.

CPU-only preparation. This helper never reads a score, private criterion or robot
trace, and does not claim that the saved episode used the exported input.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from persona_bridge.memory import validate_user_evidence
from persona_bridge.profiles import normalize_profile
from v2d_profile_handoff import json_hash, load_public_handoff

BASE = ROOT / "reports/v2d_persona_small_pilot_20261114/epic"
INPUTS = {
    "template": (ROOT / "reports/v2d_criteria_prompt_completion_20261114/manipulation/run03/clip505/public_input.json", "6679d6fabaa921c4640984f89493a413015ed8d3f9f80ebe93a56ef2449ab623"),
    "context": (BASE / "future_context_v1.json", "37e8f09950e454d4fd3d985c2117e18a829a38814e3e60e36ee2b3cbf3fdb35e"),
    "annotation": (BASE / "source_annotation_v1.json", "522d7911dbe08936933df1fefe53939440f8f80f4d8d7c3cffe1c6fb2432b6f5"),
    "manifest": (ROOT / "manifests/epic_kitchens.json", "a9e080c1b2e2dac0d048118f8478da0f00585358ba1269dd06ce21449bb1e102"),
}
HISTORIES = ("P01_15_19", "P01_14_28")
QUERY = {"clip_id": 505, "sample_id": "P01_12_1", "user_id": "P01"}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(data):
    return (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def build_public(template, context, annotation, manifest):
    if context["query"] != QUERY or context["future_only"] is not True:
        raise ValueError("Expected the future-only own505 context")
    if context["private_criterion_included"] is not False or context["applied_to_saved_action"] is not False:
        raise ValueError("Context must exclude private criteria and saved-action use")
    if tuple(x["sample_id"] for x in context["history"]) != HISTORIES:
        raise ValueError("Expected exactly the two independent source histories")
    if {k: annotation["query"][k] for k in QUERY} != QUERY:
        raise ValueError("Annotation has foreign query identity")
    if annotation["query"]["query_video_used"] is not False:
        raise ValueError("Query video cannot supply history evidence")
    if template["binding"]["query_id"] != QUERY["sample_id"] or template["binding"]["user_id"] != "P01":
        raise ValueError("Template has foreign query identity")
    result = deepcopy(template)
    records = {str(r["sample_id"]): r for r in manifest["samples"]}
    annotations = {x["sample_id"]: x for x in annotation["supports"]}
    new_memories = []
    for item in context["history"]:
        if set(item) != {"sample_id", "source_video_id", "observation", "effector_observation", "video_sha256"}:
            raise ValueError("Only descriptive history fields may enter the public input")
        source = records[item["sample_id"]]
        annotated = annotations[item["sample_id"]]
        if source["user_id"] != "P01" or source["action"] != "open drawer":
            raise ValueError("History source belongs to another user or action")
        if source["source_video_id"] == annotation["query"]["source_video_id"]:
            raise ValueError("History must exclude the query recording")
        if (item["source_video_id"] != source["source_video_id"]
                or annotated["source_record_sha256"] != json_hash(source)
                or item["video_sha256"] != source["provenance"]["video_sha256"]
                or item["video_sha256"] != annotated["video_sha256"]
                or item["observation"] != annotated["observation"]
                or item["effector_observation"] != annotated["visible_effector"]):
            raise ValueError("History description or source provenance changed")
        evidence_id = "visual-history-" + item["sample_id"]
        memory = {
            "evidence_id": evidence_id, "user_id": "epic_kitchens:P01",
            "event": ("Assistant visual annotation of sampled original RGB frames from "
                      + item["sample_id"] + ": " + item["observation"] + " "
                      + item["effector_observation"]),
            "source_kind": "verified_user_record",
            "source_ref": "sha256:" + item["video_sha256"],
            "task_scope": "dataset:epic_kitchens", "event_time": None,
        }
        new_memories.append(memory)
        result["support"].append({
            "evidence_id": evidence_id, "support_id": item["sample_id"],
            "semantic_action": "open drawer", "source_record_sha256": json_hash(source),
            "modalities": ["rgb"], "source_video_id": item["source_video_id"],
            "video_sha256": item["video_sha256"],
            "annotation_kind": "assistant_visual_annotation_of_sampled_original_rgb",
        })
    result["user_evidence"]["memories"].extend(new_memories)
    result["history_protocol"] = {
        "mode": "support_set", "heldout_actions": [], "past_to_future_claim": False,
        "original_other_action_support_count": len(template["support"]),
        "additional_same_action_support_ids": list(HISTORIES),
        "query_recording_excluded_from_additional_support": True,
        "scope": "Two same-action observations from other recordings supplement the original other-action inventory; chronology is not established.",
    }
    result["unknowns"] = [
        "Released records provide wearer identity, RGB, action narration and segment times, but no explicit behavioral preference.",
        "The additional observations are assistant annotations of sparse frames; brief or small intervening movements remain uncertain.",
        "Two observations do not establish a stable preference, population specificity, or a behavior unique to this participant.",
        "Hand use differs across the two observations; no fixed handedness, speed or robot-hand preference is inferred.",
        "Chronological precedence relative to the query is not established.",
    ]
    result["personalized_instruction"] += (
        "\nAdditional descriptive history from independent recordings (assistant visual annotations):\n"
        + "\n".join(m["event"] for m in new_memories)
        + "\n" + context["scope"]
        + " Sparse sampled frames may miss brief movements. Hand use differs across these observations; do not treat it as a fixed hand preference."
    )
    return result


def export(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError("Refusing to overwrite output: " + str(out))
    captured, values = {}, {}
    for key, (path, expected) in INPUTS.items():
        raw = path.read_bytes()
        if sha(raw) != expected:
            raise ValueError("Pinned public source changed: " + str(path))
        captured[path] = expected
        values[key] = json.loads(raw)
    validator_paths = [ROOT / "motion_player/index.json", Path(__file__),
                       ROOT / "scripts/v2d_profile_handoff.py",
                       ROOT / "persona_bridge/memory.py", ROOT / "persona_bridge/profiles.py"]
    for path in validator_paths:
        captured[path] = sha(path.read_bytes())
    public = build_public(**values)
    raw = encode(public)
    with tempfile.TemporaryDirectory(prefix="epic505-public-") as temporary:
        path = Path(temporary) / "public_input.json"
        path.write_bytes(raw)
        loaded, checked_bytes = load_public_handoff(path, 505, ROOT)
        evidence = validate_user_evidence(loaded["user_evidence"])
        profile = normalize_profile(loaded["profile"])
        if checked_bytes != raw or evidence != loaded["user_evidence"] or profile["persona_id"] != "epic_kitchens:P01":
            raise ValueError("Validated public data changed")
    for path, digest in captured.items():
        if sha(path.read_bytes()) != digest:
            raise ValueError("Input changed during export: " + str(path))
    receipt = {
        "schema": "epic_persona_pilot.public_handoff_validation.v1",
        "status": "READY_FOR_FUTURE_INPUT_ONLY", "query": QUERY,
        "public_input_sha256": sha(raw),
        "validators": {"load_public_handoff_505": "PASS", "validate_user_evidence": "PASS", "normalize_profile": "PASS"},
        "existing_supports_preserved": 17, "added_descriptive_histories": list(HISTORIES),
        "total_supports": len(public["support"]),
        "private_criterion_or_score_read": False, "private_thresholds_in_public_input": False,
        "applied_to_saved_action": False, "model_calls": 0, "simulations": 0,
        "history_scope": "Same-action support from other recordings, not an action-held-out or chronological protocol.",
        "inputs": [{"path": str(p), "sha256": h} for p, h in captured.items()],
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "public_input.json").write_bytes(raw)
    (out / "validation.json").write_bytes(encode(receipt))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = export(args.out)
    print(json.dumps({"status": result["status"], "public_input_sha256": result["public_input_sha256"]}))


if __name__ == "__main__":
    main()
