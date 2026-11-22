"""Frozen source-support criteria, separate from V2D public policy inputs.

This measures a narrow geometry/event style proxy, never sign semantics or
physical task success. A caller must provide independently measured task success.
Thresholds are the observed support range, frozen before the policy episode;
two support examples are a minimum for this implementation, not statistical
evidence that a feature identifies a person. Calibration records stay private.
"""
from dataclasses import dataclass
import json
import math

from .instructions import json_hash
from .v2d import _hash


BODY_FRAME = "body_local_y_up"
BODY_UNITS = "body_height"
FEATURES = {
    "left_wrist_path_length": ("body_height", BODY_FRAME, "left_wrist", "path"),
    "right_wrist_path_length": ("body_height", BODY_FRAME, "right_wrist", "path"),
    "left_wrist_vertical_range": ("body_height", BODY_FRAME, "left_wrist", "range_y"),
    "right_wrist_vertical_range": ("body_height", BODY_FRAME, "right_wrist", "range_y"),
    "left_ankle_vertical_range": ("body_height", BODY_FRAME, "left_ankle", "range_y"),
    "right_ankle_vertical_range": ("body_height", BODY_FRAME, "right_ankle", "range_y"),
    "first_contact_hand": ("category", "event_stream", "object_contact", "first_hand"),
    "selected_tool": ("category", "event_stream", "tool_acquired", "first_tool"),
}
_WRISTS = {k for k in FEATURES if "wrist" in k}
DATASET_FEATURES = {
    "gait3d": {k for k in FEATURES if "ankle" in k},
    "actionsense": _WRISTS | {"first_contact_hand", "selected_tool"},
    "autsl": _WRISTS, "wlasl": _WRISTS,
    "arctic": _WRISTS | {"first_contact_hand"},
    "epic_kitchens": {"first_contact_hand", "selected_tool"},
    "ntu120": _WRISTS | {k for k in FEATURES if "ankle" in k},
}


def measure_trace(trace, feature):
    """Measure actual/released state, not commanded targets or video filenames.

    For geometric features an upstream adapter must supply finite coordinates
    in a body-local, y-up frame normalized by measured body height, with its
    transform and observation provenance. No time scale is presumed. Path
    length is sampling-sensitive: calibration and prediction must share the
    same resampling protocol, checked by the scorer.
    """
    if feature not in FEATURES:
        raise ValueError("Unsupported measured feature: " + feature)
    provenance = trace.get("measurement_provenance", {})
    if provenance.get("kind") not in ("released_motion", "measured_simulator_state"):
        raise ValueError("Only released motion or measured simulator state may be scored")
    _hash(provenance.get("source_sha256"), "Measured source")
    if not provenance.get("extractor") or not provenance.get("sampling_protocol"):
        raise ValueError("Trace needs extractor and sampling protocol")
    units, frame, target, op = FEATURES[feature]
    if frame == "event_stream":
        events = trace.get("events", [])
        matches = [e for e in events if e.get("kind") == target]
        if not matches:
            raise ValueError("Measured contact/tool event is absent")
        if any(not isinstance(e.get("time_s"), (int, float)) or isinstance(e["time_s"], bool)
               or not math.isfinite(e["time_s"]) or e["time_s"] < 0 for e in matches):
            raise ValueError("Event timestamps must be finite nonnegative seconds")
        stamps = [e["time_s"] for e in matches]
        if stamps != sorted(stamps) or len(stamps) != len(set(stamps)):
            raise ValueError("First-event order must be unambiguous and chronological")
        value = matches[0].get("hand" if op == "first_hand" else "tool")
        if not isinstance(value, str) or not value or (op == "first_hand" and value not in ("left", "right", "both")):
            raise ValueError("Categorical event is missing or invalid")
        return value
    if trace.get("units") != units or trace.get("coordinate_frame") != frame:
        raise ValueError("Trace frame/units do not match the feature")
    if not provenance.get("frame_transform"):
        raise ValueError("Body-frame transform provenance is required")
    points = [f.get("joints", {}).get(target) for f in trace.get("frames", [])]
    if len(points) < 2 or any(not isinstance(p, list) or len(p) != 3 or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in p) for p in points):
        raise ValueError("Feature requires at least two fully observed finite joint positions")
    if op == "range_y":
        return max(p[1] for p in points) - min(p[1] for p in points)
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


@dataclass(frozen=True)
class FrozenV2DCriteria:
    serialized: str

    @property
    def payload(self):
        return json.loads(self.serialized)

    @property
    def sha256(self):
        return json_hash(self.payload)


def freeze_support_criteria(handoff, *, feature=None, support_traces=()):
    """Freeze one concrete source-derived proxy; empty input means unknown.

    This method never looks at the query/reference or prediction trajectory.
    The evaluator retains the returned contract; policy code gets only the
    independently compiled handoff. Call before collecting the prediction.
    """
    p = handoff.payload
    payload = {"schema_version": "persona_bridge.v2d_criteria.v1", "binding": p["binding"],
               "handoff_sha256": handoff.sha256, "constraints": [],
               "status": "NOT_EVALUATED", "reason": "No independently calibrated source-persona constraint.",
               "semantic_validation": "NOT_PROVIDED",
               "criterion_scope": "Measured support-range consistency proxy; not proof of preference or identity-specific style."}
    if feature is None:
        if support_traces:
            raise ValueError("Support traces require an explicit feature")
    else:
        dataset = p["binding"]["source_dataset"]
        if feature not in DATASET_FEATURES[dataset]:
            raise ValueError("Feature is not supported for this dataset")
        allowed = {s["support_id"]: s["source_record_sha256"] for s in p["support"]}
        evidence, values, ids, trajectory_hashes, protocols = [], [], set(), set(), set()
        for trace in support_traces:
            binding = trace.get("binding", {})
            sid = binding.get("sample_id")
            if sid not in allowed or sid in ids:
                raise ValueError("Calibration contains duplicate, query or inadmissible support")
            if binding.get("source_dataset") != dataset or binding.get("user_id") != p["binding"]["user_id"]:
                raise ValueError("Calibration belongs to another user/dataset")
            if binding.get("source_record_sha256") != allowed[sid]:
                raise ValueError("Calibration source record differs from admitted support")
            if trace.get("measurement_provenance", {}).get("kind") != "released_motion":
                raise ValueError("Calibration must derive from released support motion")
            value = measure_trace(trace, feature)
            provenance = trace["measurement_provenance"]
            source_hash = provenance["source_sha256"]
            if source_hash in trajectory_hashes:
                raise ValueError("Duplicate trajectory bytes cannot count as independent support")
            ids.add(sid); trajectory_hashes.add(source_hash)
            protocols.add(provenance["sampling_protocol"])
            values.append(value)
            evidence.append({"sample_id": sid, "source_record_sha256": allowed[sid],
                             "trace_sha256": json_hash(trace), "measurement": value,
                             "measurement_provenance": provenance})
        if len(ids) < 2:
            raise ValueError("At least two admissible independent source measurements are required")
        if len(protocols) != 1:
            raise ValueError("Calibration sampling protocols differ")
        units, frame, _, _ = FEATURES[feature]
        constraint = {"feature": feature, "units": units, "coordinate_frame": frame,
                      "sampling_protocol": next(iter(protocols)), "evidence": evidence,
                      "method": "observed_support_range_v1"}
        if units == "category":
            if len(set(values)) != 1:
                raise ValueError("Support choices disagree; do not invent a categorical preference")
            constraint.update(kind="equals", expected=values[0])
        else:
            constraint.update(kind="range", minimum=min(values), maximum=max(values))
        payload.update(status="FROZEN", reason=None, constraints=[constraint])
    return FrozenV2DCriteria(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False))


def score_v2d_episode(contract, handoff, trace, *, task_success, task_checker_evidence):
    """Keep task/semantic goal, source persona, and their conjunction distinct.

    Missing measurements yield NOT_EVALUATED; violating measured constraints
    yield FAIL. A wrong user/binding is an error, not a failed policy trial.
    """
    c, p = contract.payload, handoff.payload
    if c["handoff_sha256"] != handoff.sha256 or c["binding"] != p["binding"]:
        raise ValueError("Frozen criterion belongs to another handoff")
    if task_success is not None and type(task_success) is not bool:
        raise ValueError("task_success must be boolean or unknown/null")
    if task_success is not None and not isinstance(task_checker_evidence, dict):
        raise ValueError("Known task outcome requires actual checker evidence")
    if task_success is not None:
        _hash(task_checker_evidence.get("sha256"), "Task checker output")
        if not task_checker_evidence.get("checker"):
            raise ValueError("Task checker identity is required")
    checks = []
    if c["constraints"] and trace is None:
        checks = [{"feature": r["feature"], "status": "NOT_EVALUATED", "reason": "No measured episode trace supplied."}
                  for r in c["constraints"]]
    elif c["constraints"]:
        binding = trace.get("binding", {})
        expected = {"source_dataset": p["binding"]["source_dataset"], "user_id": p["binding"]["user_id"],
                    "sample_id": p["binding"]["query_id"], "source_record_sha256": p["binding"]["source_record_sha256"]}
        if binding != expected:
            raise ValueError("Measured episode is not bound to the intended query/user")
        if trace.get("measurement_provenance", {}).get("kind") != "measured_simulator_state":
            raise ValueError("Predictions require actual simulator measurements")
        for rule in c["constraints"]:
            try:
                if trace["measurement_provenance"].get("sampling_protocol") != rule["sampling_protocol"]:
                    raise ValueError("Prediction/calibration sampling protocols differ")
                value = measure_trace(trace, rule["feature"])
                passed = value == rule["expected"] if rule["kind"] == "equals" else rule["minimum"] <= value <= rule["maximum"]
                checks.append({"feature": rule["feature"], "measured": value, "status": "PASS" if passed else "FAIL"})
            except ValueError as exc:
                checks.append({"feature": rule["feature"], "status": "NOT_EVALUATED", "reason": str(exc)})
    status = "NOT_EVALUATED" if not checks or any(x["status"] == "NOT_EVALUATED" for x in checks) else (
        "PASS" if all(x["status"] == "PASS" for x in checks) else "FAIL")
    persona_success = None if status == "NOT_EVALUATED" else status == "PASS"
    # Failure of either known required component is enough to fail the joint
    # goal. Otherwise missing criteria cannot silently become success.
    overall = False if task_success is False or persona_success is False else (
        True if task_success is True and persona_success is True else None)
    return {"schema_version": "persona_bridge.v2d_score.v1", "task_success": task_success,
            "task_checker_evidence": task_checker_evidence, "persona_status": status,
            "persona_success": persona_success, "personalized_goal_state_success": overall,
            "criterion_scope": "source_support_consistency_proxy",
            "benchmark_persona_validated": False,
            "interpretation": "Success is relative to the supplied proxy contract. Identity specificity, semantic validity and confound control require independent validation.",
            "checks": checks, "criteria_sha256": contract.sha256, "handoff_sha256": handoff.sha256,
            "semantic_validation": "Delegated to the independent task checker; geometry is not sign semantics."}
