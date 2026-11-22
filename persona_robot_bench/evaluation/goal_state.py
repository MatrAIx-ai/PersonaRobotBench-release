"""Evidence-qualified personalized task success, independent of any simulator.

This module combines independently evaluated contract predicates. It does not
derive goal contracts from demonstrations, retrieval scores or trajectory error.
"""
from copy import deepcopy

PRIMARY_METRIC = "personalized_goal_state_task_success"
RESULT_VERSION = "1.0"
STATUSES = {"PASS", "FAIL", "NOT_EVALUATED", "NOT_APPLICABLE"}


def predicate_result(value, *, verifier, observations, reason=None):
    """An independently measured Boolean predicate; None means missing evidence."""
    if value is not None and type(value) is not bool:
        raise TypeError("Predicate value must be bool or None")
    return {"status": "NOT_EVALUATED" if value is None else ("PASS" if value else "FAIL"),
            "value": value, "reason": reason,
            "evidence": {"verifier": verifier, "observations": deepcopy(observations),
                         "independent": True}}


def policy_eligibility(provenance=None, *, scope="unavailable"):
    """Exclude fixtures/manual control/replay from policy trial denominators."""
    p = provenance or {}
    reasons = []
    if p.get("kind") != "policy_execution":
        reasons.append("not_a_policy_execution_episode")
    if scope != "runtime":
        reasons.append("not_runtime_outcome_evidence")
    if not p.get("policy"):
        reasons.append("policy_identity_unavailable")
    if p.get("started_from_initial") is not True:
        reasons.append("common_initial_state_not_verified")
    if p.get("initial_layout", "initial") != "initial" or p.get("reference_fixture"):
        reasons.append("reference_fixture")
    if p.get("manual_control"):
        reasons.append("manual_control")
    if p.get("replay"):
        reasons.append("replay")
    # A no-op policy is still an evaluated attempt. Do not inflate success by
    # excluding failed trials merely because their action dictionaries were empty.
    count = p.get("policy_steps_executed", p.get("policy_actions_executed"))
    if type(count) is not int or count < 1:
        reasons.append("no_verified_policy_step_attempt")
    return {"policy_episode": not reasons, "exclusion_reasons": reasons}


def _envelope(status, value, *, reason=None, components=None, scope="unavailable",
              provenance=None, contract=None, auxiliary_metrics=None):
    aux = deepcopy(auxiliary_metrics or {})
    if PRIMARY_METRIC in aux:
        raise ValueError("Primary task success cannot also be an auxiliary metric")
    return {
        "result_version": RESULT_VERSION,
        "primary_metric": {"name": PRIMARY_METRIC, "status": status, "value": value,
                           "reason": reason, "components": deepcopy(components or {}),
                           "scope": scope,
                           "eligibility": policy_eligibility(provenance, scope=scope)},
        "auxiliary_metrics": aux,
        "provenance": deepcopy(provenance or {"kind": "unknown"}),
        "goal_contract": deepcopy(contract),
    }


def unevaluated_result(reason, auxiliary_metrics=None, *, scope="unavailable",
                       provenance=None, contract=None, components=None):
    """Public adapter for reconstruction/replay/retrieval or missing contracts."""
    return _envelope("NOT_EVALUATED", None, reason=reason,
                     auxiliary_metrics=auxiliary_metrics, scope=scope,
                     provenance=provenance, contract=contract, components=components)


def evaluate_goal_state(*, semantic_end_state, persona_execution=None, contract=None,
                        scope="unavailable", provenance=None, auxiliary_metrics=None):
    """Endpoint AND applicable persona execution, under a predeclared contract.

    A missing required component dominates an observed component failure: the
    incomplete episode stays unevaluated and the observed failure is retained in
    components. This prevents incomplete evidence from masquerading as a full
    primary evaluation. No trajectory-error threshold is invented here.
    """
    components = {"semantic_end_state": deepcopy(semantic_end_state),
                  "persona_execution": deepcopy(persona_execution)}
    context = dict(scope=scope, provenance=provenance, contract=contract,
                   components=components, auxiliary_metrics=auxiliary_metrics)
    if not isinstance(contract, dict) or not all(contract.get(k) for k in
            ("id", "version", "source", "semantic_verifier")) or contract.get("validated") is not True:
        return unevaluated_result("No validated, versioned goal contract", **context)
    mode = contract.get("personalization")
    applicable = contract.get("persona_execution_applicable")
    if mode not in ("what_to_do", "how_to_do") or type(applicable) is not bool:
        return unevaluated_result("Goal contract has no explicit persona-execution applicability", **context)
    if mode == "how_to_do" and not applicable:
        return unevaluated_result("How-to-do task requires validated persona execution constraints", **context)
    if not applicable:
        reason = contract.get("persona_execution_inapplicable_reason")
        if not reason:
            return unevaluated_result("Persona execution inapplicability is undocumented", **context)
        components["persona_execution"] = {"status": "NOT_APPLICABLE", "value": None,
                                             "reason": reason, "evidence": {}}
    required = [("semantic_end_state", contract["semantic_verifier"])]
    if applicable:
        required.append(("persona_execution", contract.get("persona_execution_verifier")))
    for name, expected_verifier in required:
        component = components.get(name)
        if not isinstance(component, dict):
            return unevaluated_result(f"Required {name} evidence unavailable", **context)
        status, value = component.get("status"), component.get("value")
        evidence = component.get("evidence") or {}
        if (status not in ("PASS", "FAIL") or type(value) is not bool or
                (status == "PASS") != value or not expected_verifier or
                evidence.get("verifier") != expected_verifier or
                evidence.get("independent") is not True or not evidence.get("observations")):
            return unevaluated_result(f"Required {name} verifier/observations unavailable or inconsistent", **context)
    value = all(components[name]["value"] for name, _ in required)
    return _envelope("PASS" if value else "FAIL", value, **context)


def aggregate_goal_results(results):
    """Report measured success and missing coverage without dropping failures."""
    counts = {"total": 0, "policy_eligible": 0, "evaluated": 0, "unavailable": 0,
              "not_applicable": 0, "excluded": 0, "successes": 0, "failures": 0,
              "excluded_evaluated": 0, "excluded_unavailable": 0}
    status_counts = {status: 0 for status in sorted(STATUSES)}
    for result in results:
        metric = result.get("primary_metric", {})
        if metric.get("name") != PRIMARY_METRIC or metric.get("status") not in STATUSES:
            raise ValueError("Cannot aggregate a non-goal-state or malformed result")
        status, value = metric["status"], metric.get("value")
        if status in ("PASS", "FAIL"):
            if type(value) is not bool or value != (status == "PASS"):
                raise ValueError("Primary Boolean/status mismatch")
            components = metric.get("components") or {}
            qualified = evaluate_goal_state(
                semantic_end_state=components.get("semantic_end_state"),
                persona_execution=components.get("persona_execution"),
                contract=result.get("goal_contract"), scope=metric.get("scope"),
                provenance=result.get("provenance"))["primary_metric"]
            if qualified["status"] != status or qualified["value"] != value:
                raise ValueError("Evaluated result is not supported by its contract components")
        elif value is not None:
            raise ValueError("Unevaluated primary values must remain null")
        # Recompute eligibility from provenance, rather than trust a cached flag.
        eligible = policy_eligibility(result.get("provenance"), scope=metric.get("scope"))["policy_episode"]
        counts["total"] += 1
        status_counts[status] += 1
        if not eligible:
            counts["excluded"] += 1
            counts["excluded_evaluated"] += int(status in ("PASS", "FAIL"))
            counts["excluded_unavailable"] += int(status == "NOT_EVALUATED")
            continue
        counts["policy_eligible"] += 1
        if status == "NOT_EVALUATED":
            counts["unavailable"] += 1
        elif status == "NOT_APPLICABLE":
            counts["not_applicable"] += 1
        else:
            counts["evaluated"] += 1
            counts["successes" if value else "failures"] += 1
    measured = counts["evaluated"]
    eligible = counts["policy_eligible"]
    return {"name": PRIMARY_METRIC, "status": "EVALUATED" if measured else "NOT_EVALUATED",
            "counts": counts, "all_status_counts": status_counts,
            "success_rate": counts["successes"] / measured if measured else None,
            "denominator": measured, "denominator_definition": "evaluated eligible policy episodes",
            "evaluation_coverage": measured / eligible if eligible else None,
            "complete_policy_coverage": bool(eligible and measured == eligible),
            "missing_results_are_not_failures_or_successes": True}
