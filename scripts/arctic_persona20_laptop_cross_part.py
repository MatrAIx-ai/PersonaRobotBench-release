"""Prospective laptop grasp v2: two frozen hand/part relations, no force sum.

This separate adapter does not replace the existing single-part sensor/checker.
It can only become qualification evidence after a new, predeclared native run.
An old-trace diagnostic never promotes an old control or model outcome.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

from arctic_grasp_quality import QUALITY_CONTRACT as ORIGINAL_QUALITY


VERSION = "arctic.laptop_fixed_cross_part_grasp/2"
CONTRACT = copy.deepcopy(ORIGINAL_QUALITY)
CONTRACT.update(
    schema_version=VERSION,
    version=2,
    scope="PROSPECTIVE_TWO_FIXED_RELATIONS_ON_ONE_ARTICULATED_LAPTOP_NOT_HISTORICAL_RESCORING",
    grasp_contact_aggregation="forbidden_each_force_is_one_frozen_hand_part_pair",
    slip_rule="worst_measured_patch_over_all_object_parts_for_each_frozen_hand_body",
    original_task_rule="unchanged_original_checker_per_frozen_relation_AND",
    original_numeric_task_thresholds_modified=False,
    qualification="fresh_prospectively_bound_positive_and_matched_negatives_required",
    task_scope="table_supported_stable_grasp_require_lift_false_not_free_object_control",
)
CONTRACT["measurement_requirements"]["fixed_selected_opposing_and_object_body_ids"] = True


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_binding(binding):
    fields = {"selected_body", "opposing_body", "selected_object_body", "opposing_object_body",
              "object_bodies", "support_body"}
    require(isinstance(binding, dict) and set(binding) == fields, "Exact fixed cross-part binding required")
    for key in fields - {"object_bodies"}:
        require(isinstance(binding[key], str) and binding[key].startswith("/") and len(binding[key]) > 1,
                "Actual absolute body IDs required: " + key)
    parts = binding["object_bodies"]
    require(isinstance(parts, list) and len(parts) == 2 and len(set(parts)) == 2,
            "Exactly two distinct native laptop object parts required")
    require(set(parts) == {binding["selected_object_body"], binding["opposing_object_body"]},
            "The two frozen target relations must cover the two different actual object bodies")
    require(len({binding[k] for k in fields - {"object_bodies"}}) == 5,
            "Hands, both object parts and support must all be distinct")
    return binding


def binding_from_spec(spec):
    require(spec.get("schema_version") == VERSION and spec.get("object_family") == "laptop",
            "Explicit prospective laptop-v2 sensor spec required")
    require(spec.get("physical_quality_contract") == CONTRACT, "Frozen v2 contract differs")
    require(spec.get("grasp_object_body") == spec.get("selected_grasp_object_body")
            and spec.get("grasp_object_part") == spec.get("selected_grasp_object_part")
            and spec.get("selected_grasp_object_part") in ("base", "top")
            and spec.get("opposing_grasp_object_part") in ("base", "top")
            and spec.get("opposing_grasp_object_part") != spec.get("selected_grasp_object_part"),
            "Legacy selected readback fields must agree with explicit v2 parts")
    for role in ("selected", "opposing"):
        index = 0 if spec[role + "_grasp_object_part"] == "base" else 1
        require(spec[role + "_grasp_object_body"] == spec["object_bodies"][index],
                "Frozen part name/body mapping differs from original native ordering")
    return validate_binding({"selected_body": spec["contact_body"], "opposing_body": spec["thumb_contact_body"],
        "selected_object_body": spec["selected_grasp_object_body"],
        "opposing_object_body": spec["opposing_grasp_object_body"],
        "object_bodies": list(spec["object_bodies"]), "support_body": spec["support_body"]})


def measured_patch(frame, body, hand):
    patches = frame.get("explicit_hand_body_other_part_contact_patches")
    require(isinstance(patches, dict) and isinstance(patches.get(body), dict)
            and isinstance(patches[body].get(hand), dict), "Missing actual named hand/part patch")
    patch = patches[body][hand]
    require(patch.get("body_pair") == [body, hand], "Raw patch identity differs from fixed pair")
    require(not any(k in patch for k in ("components", "body_pairs", "aggregation")),
            "Grasp force cannot aggregate, relabel or choose object parts")
    require(patch.get("valid") is True, "Invalid contact patch must remain NOT_EVALUABLE")
    require(patch.get("force_vector_reference") == "force_on_object_in_world_axes",
            "Both raw force vectors must use force-on-object world axes")
    for key in ("normal_force_N", "slip_speed_m_s"):
        require(finite(patch.get(key)) and patch[key] >= 0, "Invalid raw force/slip measurement")
    vector = patch.get("force_vector_N")
    require(isinstance(vector, list) and len(vector) == 3 and all(finite(v) for v in vector),
            "Finite raw world force vector required")
    return patch


def validate_frame(frame, binding):
    require(isinstance(frame, dict) and finite(frame.get("t")) and frame["t"] >= 0,
            "Finite measured raw timestamp required")
    require(frame.get("contact_measurements_valid") is True, "Invalid observation cannot be dropped or cached")
    sleep = frame.get("object_sleep_states")
    require(isinstance(sleep, dict) and set(sleep) == set(binding["object_bodies"])
            and all(type(v) is bool and not v for v in sleep.values()),
            "Both original object parts require actual awake observations")
    # Every real object-part patch for each frozen finger is required, including
    # valid zero-contact patches. No force-based filtering or best-part choice.
    for hand in (binding["selected_body"], binding["opposing_body"]):
        for body in binding["object_bodies"]:
            measured_patch(frame, body, hand)


def check_quality(frame_window, binding):
    result = {"schema_version": VERSION, "status": "NOT_EVALUABLE", "contract_sha256": digest(CONTRACT),
              "binding": copy.deepcopy(binding), "metrics": {}, "checks": {}, "issues": [],
              "window": {"selection_authenticity": "CALLER_MUST_PROVE_RAW_FIXED_TAIL"},
              "input_authenticity": "NOT_VERIFIED", "freeze_chronology": "NOT_VERIFIED",
              "task_success_not_implied": True, "source_persona_success_not_implied": True}
    try:
        validate_binding(binding)
        require(isinstance(frame_window, (list, tuple)) and len(frame_window) == CONTRACT["window"]["fixed_tail_rows"],
                "Exactly the original fixed 32 consecutive raw tail rows required")
        for frame in frame_window:
            validate_frame(frame, binding)
        times = [f["t"] for f in frame_window]
        require(all(b > a for a, b in zip(times, times[1:])), "Raw timestamps must strictly increase")
        span = times[-1] - times[0]
        require(span >= CONTRACT["window"]["minimum_span_s"], "Original fixed-tail hold span below 0.5 s")
        result["window"].update(rows=len(times), first_t_s=times[0], last_t_s=times[-1], span_s=span)
        forces, slips, cosines = {"selected": [], "opposing": []}, {"selected": [], "opposing": []}, []
        for frame in frame_window:
            vectors = []
            for role in ("selected", "opposing"):
                hand = binding[role + "_body"]
                patch = measured_patch(frame, binding[role + "_object_body"], hand)
                forces[role].append(patch["normal_force_N"])
                slips[role].append(max(measured_patch(frame, body, hand)["slip_speed_m_s"]
                                       for body in binding["object_bodies"]))
                vectors.append(patch["force_vector_N"])
            norms = [math.hypot(*v) for v in vectors]
            require(all(math.isfinite(v) for v in norms), "Force-vector norm overflow")
            cosine = None if not all(norms) else math.fsum((a / norms[0]) * (b / norms[1]) for a, b in zip(*vectors))
            cosines.append(None if cosine is None else min(1., max(-1., cosine)))
        criteria = CONTRACT["criteria"]
        rules = [("selected_force_min_N", forces["selected"], ">=", criteria["min_selected_normal_force_N"]),
                 ("opposing_force_min_N", forces["opposing"], ">=", criteria["min_opposing_normal_force_N"]),
                 ("force_vector_cosine_max", cosines, "<=", criteria["max_force_vector_cosine"]),
                 ("selected_slip_max_m_s", slips["selected"], "<=", criteria["max_selected_slip_speed_m_s"]),
                 ("opposing_slip_max_m_s", slips["opposing"], "<=", criteria["max_opposing_slip_speed_m_s"])]
        for name, values, op, threshold in rules:
            available = [v for v in values if v is not None]
            observed = (min(available) if op == ">=" else max(available)) if available else None
            passed = len(available) == len(values) and (observed >= threshold if op == ">=" else observed <= threshold)
            result["metrics"][name] = observed
            result["checks"][name] = {"observed": observed, "relation": op, "threshold": threshold,
                "passed": bool(passed), "worst_row": values.index(observed) if observed is not None else None,
                "undefined_rows": [i for i, v in enumerate(values) if v is None]}
        result["status"] = "PASS" if all(c["passed"] for c in result["checks"].values()) else "FAIL"
    except (ValueError, KeyError, TypeError) as exc:
        result["issues"].append({"message": str(exc)})
    return result


def sensor_spec(stage, candidate, *, selected, opposing, selected_part, opposing_part):
    import arctic_g1_grasp_sensors as original
    require({selected_part, opposing_part} == {"base", "top"}, "Two explicit different object parts required")
    spec = original.sensor_spec(stage, candidate, selected=selected, opposing=opposing, part=selected_part)
    require(spec["object_family"] == "laptop", "Exact registry source is not laptop")
    spec.update(schema_version=VERSION, scope=CONTRACT["scope"],
                selected_grasp_object_body=spec["grasp_object_body"],
                opposing_grasp_object_body=spec["object_bodies"][0 if opposing_part == "base" else 1],
                selected_grasp_object_part=selected_part, opposing_grasp_object_part=opposing_part,
                physical_quality_contract=copy.deepcopy(CONTRACT))
    binding_from_spec(spec)
    return spec


def project_frame(frame, binding, role):
    """Derived per-relation telemetry view; raw frame and pair IDs never change."""
    require(role in ("selected", "opposing"), "One frozen role required")
    validate_frame(frame, binding)
    patch = measured_patch(frame, binding[role + "_object_body"], binding[role + "_body"])
    result = dict(frame)
    result.update(selected_contact_patch=patch, hand_contact_force_N=patch["normal_force_N"],
                  contact_slip_speed_m_s=patch["slip_speed_m_s"])
    return result


def original_pair_scores(spec, initial, final, *, run_id):
    """Invoke the original checker twice with identical config numeric bytes."""
    import arctic_grasp_physx as native
    from arctic_grasp_measurements import SCHEMA_V2, evaluate
    binding = binding_from_spec(spec)
    require(native.sha(spec["config"]) == spec["config_sha256"], "Original source checker changed")
    config = json.loads(Path(spec["config"]).read_text())
    require(config["task_group_id"] == "laptop_grab" and config["task_rules"]["require_lift"] is False
            and set(config["target_rules"]) == {"_unassigned"}, "Original logical laptop-grasp semantics required")
    scores, telemetries, pair_bindings = {}, {}, {}
    for role in ("selected", "opposing"):
        pair = {"entity_id": role + "_laptop_fixed_relation_v2", "hand_body": binding[role + "_body"],
                "object_body": binding[role + "_object_body"], "support_body": binding["support_body"],
                "support_object_bodies": list(binding["object_bodies"])}
        telemetry = {"schema_version": SCHEMA_V2, "sample": config["sample"],
            "provenance": {"kind": "robot_execution", "run_id": run_id,
                           "producer": "arctic_laptop_fixed_cross_part_v2", "clock": "measured"},
            "control": {"actuation": "joint_motor_targets", "object_motion": "dynamic_contact",
                "direct_state_writes": False, "audit_scope": "after_declared_reset_boundary",
                "teleportation": False, "kinematic_state_replay": False, "object_kinematic": False},
            "initial": native.export_telemetry_frame(project_frame(initial, binding, role), pair),
            "final_window": [native.export_telemetry_frame(project_frame(f, binding, role), pair) for f in final]}
        scores[role] = evaluate(config, telemetry, pair)
        telemetries[role], pair_bindings[role] = telemetry, pair
    outcomes = [v["task_outcome"] for v in scores.values()]
    outcome = "NOT_EVALUABLE" if "NOT_EVALUABLE" in outcomes else "PASS" if all(v == "PASS" for v in outcomes) else "FAIL"
    require(native.sha(spec["config"]) == spec["config_sha256"], "Original source checker changed during scoring")
    return {"task_outcome": outcome, "pair_scores": scores, "telemetry": telemetries, "pair_bindings": pair_bindings}


def score_trace(spec, initial, trace, *, run_id):
    """New-run finalizer; never accepts absent full-episode validity counters."""
    import arctic_grasp_physx as native
    binding = binding_from_spec(spec)
    require(trace.invalid_count == 0 and trace.sleeping_count == 0,
            "Any invalid/sleeping raw row remains unscorable, including rows outside final tail")
    final = native.completion_window(trace.tail)
    require(all(f.get("cross_part_binding") == binding for f in [initial, *final]),
            "Historical v1 rows cannot become prospective v2 qualification")
    original = original_pair_scores(spec, initial, final, run_id=run_id)
    quality = check_quality(final, binding)
    no_overlap = trace.initial_penetration_max <= .002
    return {"strict_task_outcome": original["task_outcome"] if no_overlap else "NOT_EVALUABLE",
        "unchanged_checker_outcome": original["task_outcome"], "checker": original["pair_scores"],
        "physical_quality": quality, "binding": binding, "telemetry": original["telemetry"],
        "original_pair_bindings": original["pair_bindings"],
        "initial_contact_penetration_max_m": trace.initial_penetration_max,
        "initial_overlap_guard_pass": no_overlap, "source_persona_outcome": "NOT_VALIDATED",
        "designed_persona_outcome": "N/A", "final_tail_rows": len(final),
        "historical_qualification_reusable": False}


def contact_reader_class():
    """Reuse the exact native raw-contact readback, without SDK import on CPU."""
    from arctic_g1_grasp_sensors import ContactReader as OriginalReader

    class CrossPartContactReader(OriginalReader):
        def __init__(self, spec):
            self.fixed_binding = binding_from_spec(spec)
            super().__init__(spec)

        def frame(self, t, phase):
            raw = super().frame(t, phase)
            # Invalid/sleeping values are retained exactly. The scorer rejects
            # them; the reader must not replace them with cached/zero contacts.
            patches = raw["explicit_hand_body_other_part_contact_patches"]
            opposing = patches[self.fixed_binding["opposing_object_body"]][self.fixed_binding["opposing_body"]]
            raw["thumb_contact_patch"] = opposing
            raw["cross_part_binding"] = copy.deepcopy(self.fixed_binding)
            return raw

    return CrossPartContactReader
