"""Prospective fixed-pair grasp quality, separate from the original task checker.

This CPU checker does not authenticate sensor data, raw-tail selection, freeze
chronology, physical execution or model provenance. Its contract must be frozen
before a new trial. A historical diagnostic application never upgrades that
trial's original outcome. No SDK, numerical package or model is imported.
"""
from __future__ import annotations

from collections import deque
import copy
import hashlib
import json
import math


QUALITY_CONTRACT = {
    "schema_version": "arctic.fixed_pair_grasp_quality/1",
    "version": 1,
    "scope": "ADDITIONAL_PROSPECTIVE_PHYSICAL_QUALITY_NOT_ORIGINAL_TASK_OR_SOURCE_FIDELITY",
    "window": {"fixed_tail_rows": 32, "minimum_span_s": .5,
               "selection": "last_32_consecutive_raw_trace_rows_only_no_passing_window_search"},
    "criteria": {"min_selected_normal_force_N": 1., "min_opposing_normal_force_N": 1.,
                 "max_force_vector_cosine": -.5, "max_selected_slip_speed_m_s": .03,
                 "max_opposing_slip_speed_m_s": .03},
    "measurement_requirements": {"contact_measurements_valid": True, "both_patch_valid": True,
                                 "all_declared_object_parts_awake": True,
                                 "fixed_selected_opposing_and_object_body_ids": True,
                                 "force_vector_reference": "force_on_object_in_world_axes",
                                 "defined_force_vector_cosine_every_row": True},
    "grasp_contact_aggregation": "forbidden_single_frozen_object_part_only",
    "original_numeric_task_thresholds_modified": False,
    "success_composition": "original_task_PASS_AND_quality_PASS_AND_independent_runtime_and_input_and_inference_authentication",
}


def quality_contract_sha256():
    return hashlib.sha256(json.dumps(QUALITY_CONTRACT, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


class QualityIssue(ValueError):
    def __init__(self, code, field, message, row=None):
        super().__init__(message)
        self.code, self.field, self.row = code, field, row


def _fail(code, field, message, row=None):
    raise QualityIssue(code, field, message, row)


def _number(value):
    if type(value) not in (int, float): return False
    try: return math.isfinite(value)
    except OverflowError: return False


def _binding(value):
    required = {"selected_body", "opposing_body", "object_body", "object_bodies"}
    if not isinstance(value, dict) or set(value) != required:
        _fail("BINDING", "binding", "Declare exactly the fixed selected/opposing/object IDs and all object bodies")
    for key in ("selected_body", "opposing_body", "object_body"):
        if not isinstance(value[key], str) or not value[key].startswith("/") or len(value[key]) < 2:
            _fail("BINDING", "binding."+key, "Actual absolute body paths are required")
    if len({value[k] for k in ("selected_body", "opposing_body", "object_body")}) != 3:
        _fail("BINDING", "binding", "Selected, opposing and object bodies must be distinct")
    parts = value["object_bodies"]
    if (not isinstance(parts, list) or not parts or
            not all(isinstance(p, str) and p.startswith("/") and len(p) > 1 for p in parts) or
            len(set(parts)) != len(parts) or value["object_body"] not in parts or
            value["selected_body"] in parts or value["opposing_body"] in parts):
        _fail("BINDING", "binding.object_bodies", "All native object parts must be unique and include the frozen target")


def _patch(frame, key, hand, binding, row):
    patch = frame.get(key)
    if not isinstance(patch, dict):
        _fail("MISSING_PATCH", key, "Missing actual fixed-pair contact patch", row)
    if patch.get("body_pair") != [binding["object_body"], hand]:
        _fail("CONTACT_BINDING", key+".body_pair", "Contact body pair differs from the frozen object/hand pair", row)
    if any(k in patch for k in ("components", "body_pairs", "aggregation")):
        _fail("CONTACT_AGGREGATION", key, "Grasp quality cannot aggregate or choose among object parts", row)
    if patch.get("valid") is not True:
        _fail("INVALID_PATCH", key+".valid", "Actual contact patch must be explicitly valid", row)
    if patch.get("force_vector_reference") != "force_on_object_in_world_axes":
        _fail("FORCE_REFERENCE", key+".force_vector_reference", "Both force vectors must act on the bound object in world axes", row)
    force, slip, vector = patch.get("normal_force_N"), patch.get("slip_speed_m_s"), patch.get("force_vector_N")
    if not _number(force) or force < 0 or not _number(slip) or slip < 0:
        _fail("INVALID_MEASUREMENT", key, "Measured force magnitude and slip must be finite and nonnegative", row)
    if not isinstance(vector, list) or len(vector) != 3 or not all(_number(v) for v in vector):
        _fail("INVALID_VECTOR", key+".force_vector_N", "A finite measured world force vector is required", row)
    return force, slip, vector


def check_quality(frame_window, binding):
    """Check exactly 32 supplied raw tail rows; never search or rescore a task.

    Invalid/missing sensor identities, validity, sleep state or time evidence
    produce NOT_EVALUABLE. Valid no-contact/zero-vector measurements produce
    FAIL. The caller must independently prove these are the unmodified raw last
    32 rows and that this exact contract was declared before model evaluation.
    """
    result = {"status": "NOT_EVALUABLE", "scope": QUALITY_CONTRACT["scope"],
        "contract_version": QUALITY_CONTRACT["version"], "contract_sha256": quality_contract_sha256(),
        "binding": copy.deepcopy(binding), "window": {"rows": None,
            "selection_authenticity": "CALLER_MUST_PROVE_RAW_FIXED_TAIL"},
        "metrics": {}, "margins": {}, "checks": {}, "issues": [],
        "input_authenticity": "NOT_VERIFIED", "freeze_chronology": "NOT_VERIFIED",
        "task_success_not_implied": True, "source_persona_success_not_implied": True}
    try:
        _binding(binding)
        size = QUALITY_CONTRACT["window"]["fixed_tail_rows"]
        if not isinstance(frame_window, (list, tuple)) or len(frame_window) != size:
            _fail("FIXED_WINDOW", "frame_window", "Exactly the fixed 32 raw tail rows are required")
        times = []
        for i, frame in enumerate(frame_window):
            if not isinstance(frame, dict) or not _number(frame.get("t")) or frame["t"] < 0:
                _fail("TIMESTAMP", "t", "Every raw row needs a finite measured nonnegative timestamp", i)
            times.append(frame["t"])
        if any(b <= a for a, b in zip(times, times[1:])):
            _fail("TIMESTAMP_ORDER", "t", "Raw tail timestamps must increase strictly")
        span = times[-1]-times[0]
        result["window"].update(rows=size, first_t_s=times[0], last_t_s=times[-1], span_s=span)
        if span < QUALITY_CONTRACT["window"]["minimum_span_s"]:
            _fail("WINDOW_SPAN", "frame_window", "The fixed tail does not cover at least 0.5 measured seconds")
        forces, slips, cosines = {"selected": [], "opposing": []}, {"selected": [], "opposing": []}, []
        for i, frame in enumerate(frame_window):
            if frame.get("contact_measurements_valid") is not True:
                _fail("INVALID_OBSERVATION", "contact_measurements_valid", "All actual contact measurements must be valid", i)
            sleep = frame.get("object_sleep_states")
            if (not isinstance(sleep, dict) or set(sleep) != set(binding["object_bodies"]) or
                    any(type(v) is not bool for v in sleep.values()) or any(sleep.values())):
                _fail("SLEEP_STATE", "object_sleep_states", "Every declared object part requires an actual awake readback", i)
            vectors = []
            for role, key, hand in [("selected", "selected_contact_patch", binding["selected_body"]),
                                    ("opposing", "thumb_contact_patch", binding["opposing_body"])]:
                force, slip, vector = _patch(frame, key, hand, binding, i)
                forces[role].append(force); slips[role].append(slip); vectors.append(vector)
            norms = [math.hypot(*vector) for vector in vectors]
            if not all(math.isfinite(v) for v in norms):
                _fail("INVALID_VECTOR", "force_vector_N", "Force vector normalization overflowed finite readback", i)
            cosine = None if not all(norms) else math.fsum(
                (a/norms[0])*(b/norms[1]) for a, b in zip(*vectors))
            cosines.append(None if cosine is None else min(1., max(-1., cosine)))
        metrics = {"selected_force_min_N": min(forces["selected"]), "opposing_force_min_N": min(forces["opposing"]),
                   "force_vector_cosine_max": max((v for v in cosines if v is not None), default=None),
                   "selected_slip_max_m_s": max(slips["selected"]), "opposing_slip_max_m_s": max(slips["opposing"])}
        criteria = QUALITY_CONTRACT["criteria"]
        rules = [("selected_force_min_N", "min_selected_normal_force_N", ">=", forces["selected"]),
                 ("opposing_force_min_N", "min_opposing_normal_force_N", ">=", forces["opposing"]),
                 ("force_vector_cosine_max", "max_force_vector_cosine", "<=", cosines),
                 ("selected_slip_max_m_s", "max_selected_slip_speed_m_s", "<=", slips["selected"]),
                 ("opposing_slip_max_m_s", "max_opposing_slip_speed_m_s", "<=", slips["opposing"])]
        result["metrics"] = metrics
        for name, criterion, relation, values in rules:
            observed, threshold = metrics[name], criteria[criterion]
            defined = observed is not None and all(v is not None for v in values)
            margin = None if observed is None else (observed-threshold if relation == ">=" else threshold-observed)
            worst = None if observed is None else values.index(observed)
            result["checks"][name] = {"observed": observed, "relation": relation, "threshold": threshold,
                "margin": margin, "passed": bool(defined and margin >= 0), "worst_row": worst,
                "undefined_rows": [i for i,v in enumerate(values) if v is None]}
            result["margins"][name] = margin
        result["status"] = "PASS" if all(c["passed"] for c in result["checks"].values()) else "FAIL"
    except QualityIssue as exc:
        result["issues"].append({"code": exc.code, "field": exc.field, "row": exc.row, "message": str(exc)})
    return result


def check_trace_tail(raw_trace_rows, binding):
    """Deterministically take the last 32 rows; never choose a passing window."""
    return check_quality(list(deque(raw_trace_rows, maxlen=QUALITY_CONTRACT["window"]["fixed_tail_rows"])), binding)
