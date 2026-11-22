"""Reuse reviewed, frozen native-gesture support criteria without recalibration.

This is a robot-transfer proxy based on independent recordings of the same user,
not proof of persistent identity style. Raw source-feature extraction and its
population reliability analysis are historical evidence, not rerun here.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

from .v2d_run import read, sha, write

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = {
    651: {
        "criteria": "reports/v2d_tasks/interface_snapshots/20261107/clip_651/criteria.json",
        "criteria_sha256": "82cfa972b5791433ebc19c6b6b8e60de3962eda2d064349e1914fe36cc0fdb65",
        "request": "reports/v2d_tasks/interface_snapshots/20261107/clip_651/requests/0ce09ee0b9a5f7ea_request.json",
        "request_sha256": "2d6120a10299968460f6454f27cc28e1c26bc1bc7cbed4aade6b2bb0be09a784",
    },
    658: {
        "criteria": "reports/v2d_tasks/interface_snapshots/20261107/clip_658/criteria.json",
        "criteria_sha256": "0ffa89bad6bcdc0d5d549c6778b8eca33e9e0548b2e2f542f6c9e34ac68a4fe4",
        "request": "reports/v2d_tasks/interface_snapshots/20261107/clip_658/requests/aa91e4a0a4eccd05_request.json",
        "request_sha256": "f1c385b74918e45abe7388036d8104457f475606c1220000565525b69bedc874",
    },
}
SCORER_FILES = ("v2d_persona_contract.py", "v2d_persona_validity.py",
                "v2d_robot_motion_features.py", "v2d_source_motion_features.py")
SCOPE = ("Frozen independent same-user support consistency on measured robot wrist motion; "
         "not identity recognition or independently revalidated persistent style. "
         "The fixed-pelvis gesture fixture does not validate full-body physical interaction.")


def freeze(number, public, destination, *, requested=None, handoff_path=None, root=ROOT):
    """Bind a reviewed snapshot to current released identity/support before inference.

    The archived request supplies its original public feature summary. It contains
    no private intervals. The production adapter supplies handoff_path and must
    match the original frozen handoff bytes as well as its released source and
    support records. Binding-only callers without a file do not attest this check.
    """
    if number not in SNAPSHOTS:
        if requested is not None:
            raise ValueError("No calibrated source-persona criterion registered for this native gesture")
        return None
    from v2d_profile_handoff import json_hash
    root, destination = Path(root), Path(destination)
    entry = SNAPSHOTS[number]
    path = Path(requested).expanduser().resolve() if requested is not None else root / entry["criteria"]
    archive = root / entry["request"]
    if sha(path) != entry["criteria_sha256"] or sha(archive) != entry["request_sha256"]:
        raise ValueError("Frozen gesture criterion or original public evidence changed; no automatic recalibration")
    criteria = read(path)
    if handoff_path is not None and sha(handoff_path) != criteria.get("handoff_sha256"):
        raise ValueError("Frozen gesture criterion requires its original public handoff bytes")
    request = read(archive)
    historic = request["task"]["source_user_context"]
    binding = public["binding"]
    if (criteria.get("schema") != "v2d_persona_criteria.v2" or criteria.get("status") != "FROZEN"
            or criteria["binding"] != binding or binding["source_dataset"] != "ntu120"
            or request["task"]["clip_id"] != number
            or historic["source"] != dict(dataset="ntu120", user_id=binding["user_id"])):
        raise ValueError("Frozen gesture criterion belongs to a different source identity")
    records = {str(row["sample_id"]): row for row in read(root / "manifests/ntu120.json")["samples"]}
    query = records[binding["query_id"]]
    if (str(query["user_id"]) != binding["user_id"] or query["action"] != public["semantic_action"]
            or json_hash(query) != binding["source_record_sha256"]):
        raise ValueError("Frozen gesture query source record changed")
    current = {row["support_id"]: row for row in public["support"]}
    original = {row["support_id"]: row for row in historic["support_inventory"]}
    for rule in criteria["constraints"]:
        evidence = rule["evidence"]
        if (rule["side"] != "right" or rule["timing"] != "after the checker ready state"
                or rule["feature"] not in ("frontal_path", "vertical_range", "lateral_range")
                or len(evidence) < 6 or len({e["sample_id"] for e in evidence}) != len(evidence)
                or len({e["action"] for e in evidence}) < 3):
            raise ValueError("Unsupported frozen gesture measurement or insufficient independent support")
        for e in evidence:
            key = e["sample_id"]
            record = records.get(key)
            if (key == binding["query_id"] or e["action"] == public["semantic_action"]
                    or key not in current or key not in original or record is None
                    or str(record["user_id"]) != binding["user_id"] or record["action"] != e["action"]
                    or any(s["semantic_action"] != e["action"] or s["source_record_sha256"] != json_hash(record)
                           for s in (current[key], original[key]))):
                raise ValueError("Frozen gesture criterion uses missing, changed or held-out-action support")
        if (not all(type(rule[k]) in (int, float) and math.isfinite(rule[k])
                    for k in ("minimum", "maximum", "neutral_value"))
                or not 0 < rule["neutral_value"] or not 0 <= rule["minimum"] <= rule["maximum"]
                or rule["validity"]["coverage"] < .6 or rule["validity"]["other_user_rejection"] < .4):
            raise ValueError("Frozen gesture criterion fails its existing numerical/reliability bounds")
    if not criteria["constraints"] or criteria["neutral"]["start_s"] != 0.0:
        raise ValueError("Frozen gesture criterion has no supported full-cycle measurement window")
    # Preserve the original bounded public summaries, not private thresholds or
    # measurements from the target action. The historical task profile stays
    # separate from the new pipeline's public profile_memory_context.
    context = copy.deepcopy(historic)
    context["profile_memory_context"] = public
    context["source_persona_evaluation"] = "FROZEN_INDEPENDENT_SUPPORT_CONSISTENCY"
    destination.mkdir(parents=True, exist_ok=True)
    frozen = destination / "criteria.private.json"
    frozen.write_bytes(path.read_bytes())
    frozen.chmod(0o600)
    measurement_sources = [root / "scripts" / name for name in SCORER_FILES]
    measurement_sources.append(root / "persona_bridge/v2d_gesture_persona.py")
    inputs = {str(p.resolve()): sha(p) for p in (path, archive, frozen, *measurement_sources)}
    audit = dict(status="FROZEN_SOURCE_AND_SUPPORT_BINDING", clip_id=number, binding=binding,
        criteria_sha256=sha(frozen), original_request_sha256=sha(archive),
        original_handoff_sha256=criteria["handoff_sha256"], original_handoff_bytes_revalidated=handoff_path is not None,
        source_binding_and_support_revalidated=True, thresholds_recalibrated=False,
        original_features_sha256=criteria["features_sha256"], original_validity_sha256=criteria["validity_sha256"],
        source_feature_extraction_revalidated=False, robot_measurement_start_s=0.0,
        public_measured_support_summary=historic["measured_support_summary"], scope=SCOPE)
    write(destination / "binding.json", audit)
    return dict(criteria=criteria, criteria_path=str(frozen), context=context, audit=audit, input_sha256=inputs)


def evaluate(frozen, evidence, task_success):
    """Existing scorer, unchanged intervals, measured trace; task failure cannot pass."""
    from v2d_persona_contract import score
    raw = score(frozen["criteria"], evidence, dict(metrics=dict(ready_s=0.0)), task_success)
    checks = raw.get("checks", [])
    evaluable = bool(checks) and all(row.get("status") in ("PASS", "FAIL") for row in checks)
    passed = (task_success and all(row["status"] == "PASS" for row in checks)) if evaluable else None
    return dict(native_score=raw, source_persona_success=passed,
                status="NOT_EVALUATED" if passed is None else "PASS" if passed else "FAIL",
                scope=SCOPE, criteria_sha256=frozen["audit"]["criteria_sha256"])
