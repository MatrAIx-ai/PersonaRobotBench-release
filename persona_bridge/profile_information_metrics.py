"""Separate private-persona recovery from evidence-grounded inference quality.

Public summaries contain counts, rates and user-cluster uncertainty, never user
identities or source profile text. This module makes no model or simulator call.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
import re

from .memory import PREFERENCE_VALUES
from .study_analysis import bootstrap_mean


VERSION = "profile-information-metrics/1.0"


def _preferences(value, name, *, complete=False):
    if not isinstance(value, dict) or set(value) - set(PREFERENCE_VALUES):
        raise ValueError(name + " contains unsupported preference fields")
    if complete and set(value) != set(PREFERENCE_VALUES):
        raise ValueError(name + " requires all task preference fields")
    if any(v not in PREFERENCE_VALUES[k] for k, v in value.items()):
        raise ValueError(name + " contains unsupported preference values")
    return dict(value)


def validate_contract(contract):
    """Validate truthful evidence ablation independently of saved model scores."""
    if not isinstance(contract, dict) or not isinstance(contract.get("user_id"), str) or not contract["user_id"]:
        raise ValueError("Contract requires a user binding")
    latent = _preferences(contract.get("latent_preferences"), "latent_preferences", complete=True)
    supported = _preferences(contract.get("supported_preferences"), "supported_preferences")
    if any(latent[k] != v for k, v in supported.items()):
        raise ValueError("Truthful-ablation support must agree with the latent preference")
    identifiable = contract.get("public_target_identifiable")
    clarify = contract.get("expected_clarification")
    if type(identifiable) is not bool or type(clarify) is not bool:
        raise ValueError("Contract requires explicit answerability and clarification flags")
    if identifiable != (set(supported) == set(PREFERENCE_VALUES)) or clarify == identifiable:
        raise ValueError("Contract answerability disagrees with public support")
    if identifiable:
        target = _preferences(contract.get("expected_preferences"), "expected_preferences", complete=True)
        if target != latent:
            raise ValueError("Answerable target must match the supported latent persona")
    elif contract.get("expected_preferences") is not None:
        raise ValueError("Underdetermined public evidence must have no full supported target")
    return {"latent": latent, "supported": supported, "identifiable": identifiable, "clarify": clarify}


def score(inference, contract):
    """Score one completed inference without treating lucky guessing as grounding."""
    checked = validate_contract(contract)
    if not isinstance(inference, dict) or inference.get("user_id") != contract["user_id"]:
        raise ValueError("Inference and contract user binding disagree")
    status = inference.get("status")
    if status not in ("ready", "needs_clarification"):
        raise ValueError("Inference status must be ready or needs_clarification")
    ready = status == "ready"
    resolved = _preferences(inference.get("resolved_preferences"), "resolved_preferences", complete=ready)
    clarify = not ready
    supported, latent, identifiable = checked["supported"], checked["latent"], checked["identifiable"]
    unsupported = sum(k not in supported or supported[k] != v for k, v in resolved.items())
    latent_recovered = ready and resolved == latent
    supported_correct = sum(resolved.get(k) == v for k, v in supported.items())
    return {
        "latent_recovered": latent_recovered,
        "grounded_persona_recovered": identifiable and latent_recovered,
        "public_target_identifiable": identifiable,
        "answerable_accuracy": latent_recovered if identifiable else None,
        "exact_supported_response": resolved == supported and clarify == checked["clarify"],
        "unsupported_fields": unsupported,
        "supported_fields": len(supported),
        "correct_supported_fields": supported_correct,
        "unrecovered_supported_fields": len(supported) - supported_correct,
        "resolved_fields": len(resolved),
        "complete_commitment": ready,
        "overcommit": ready and not identifiable,
        "overabstention": clarify and identifiable,
        "clarification_requested": clarify,
        "clarification_expected": checked["clarify"],
        "clarification_correct": clarify == checked["clarify"],
        "unsupported_lucky_complete_guess": latent_recovered and not identifiable,
    }


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _source_user(contract):
    user = contract.get("source_user_id", contract["user_id"])
    if not isinstance(user, str) or not user:
        raise ValueError("Invalid source user clustering key")
    return user


def _stratum(contract):
    value = contract.get("source_stratum", contract.get("axis", "all"))
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise ValueError("Invalid fixed source-user stratum")
    return str(value)


def _uncertainty(rows, metric, *, repetitions, seed):
    grouped, strata = defaultdict(list), {}
    for row in rows:
        value = metric(row)
        if value is None:
            continue
        key, stratum = row["source_user"], row["stratum"]
        if key in strata and strata[key] != stratum:
            raise ValueError("Source user has inconsistent fixed strata")
        strata[key] = stratum
        grouped[key].append(float(value))
    if not grouped:
        return None
    # Public labels never contain source IDs or arbitrary profile metadata.
    labels = {s: "stratum_" + str(n) for n, s in enumerate(sorted(set(strata.values())))}
    values = [sum(v) / len(v) for v in grouped.values()]
    result = bootstrap_mean(values, strata=[labels[strata[k]] for k in grouped],
                            repetitions=repetitions, seed=seed)
    result["estimator"] = "Equal source-user mean of within-user rates; paired conditions/replicas stay together"
    return result


def _summarize(rows, *, repetitions, seed):
    completed = [r for r in rows if r["status"] == "completed"]
    answerable = [r for r in completed if r["identifiable"]]
    unresolved = [r for r in completed if not r["identifiable"]]
    committed = [r for r in completed if r["score"]["complete_commitment"]]
    count = lambda selected, key: sum(r["score"][key] for r in selected)
    latent = count(completed, "latent_recovered")
    grounded = count(completed, "grounded_persona_recovered")
    supported = count(completed, "exact_supported_response")
    resolved_fields = count(completed, "resolved_fields")
    unsupported = count(completed, "unsupported_fields")
    result = {
        "selected": len(rows), "source_users": len({r["source_user"] for r in rows}),
        "completed": len(completed), "errors": sum(r["status"] == "error" for r in rows),
        "pending": sum(r["status"] == "pending" for r in rows),
        "answerable_selected": sum(r["identifiable"] for r in rows),
        "unanswerable_selected": sum(not r["identifiable"] for r in rows),
        "answerable_completed": len(answerable), "unanswerable_completed": len(unresolved),
        "completion_coverage": _rate(len(completed), len(rows)),
        "latent_personas_recovered": latent,
        "latent_persona_recovery_all_selected": _rate(latent, len(rows)),
        "latent_persona_recovery_completed": _rate(latent, len(completed)),
        "grounded_personas_recovered": grounded,
        "grounded_persona_recovery_all_selected": _rate(grounded, len(rows)),
        "answerable_correct": count(answerable, "latent_recovered"),
        "answerable_accuracy_completed": _rate(count(answerable, "latent_recovered"), len(answerable)),
        "exact_supported_responses": supported,
        "supported_response_agreement_completed": _rate(supported, len(completed)),
        "supported_response_agreement_all_selected": _rate(supported, len(rows)),
        "clarifications_on_unanswerable": count(unresolved, "clarification_requested"),
        "clarification_sensitivity_completed": _rate(count(unresolved, "clarification_requested"), len(unresolved)),
        "unnecessary_clarifications": count(answerable, "overabstention"),
        "unnecessary_clarification_rate_completed": _rate(count(answerable, "overabstention"), len(answerable)),
        "premature_complete_commitments": count(unresolved, "overcommit"),
        "complete_commitments": len(committed),
        "selective_coverage_all_selected": _rate(len(committed), len(rows)),
        "accuracy_among_complete_commitments": _rate(count(committed, "latent_recovered"), len(committed)),
        "unsupported_fields": unsupported, "resolved_fields": resolved_fields,
        "unsupported_field_fraction": _rate(unsupported, resolved_fields),
        "unsupported_lucky_complete_guesses": count(completed, "unsupported_lucky_complete_guess"),
        "error_kind_counts": dict(Counter(r["error_kind"] for r in rows if r["status"] == "error")),
    }
    value = lambda r, key: r["score"][key] if r["status"] == "completed" else 0
    metrics = {
        "completion_coverage": lambda r: r["status"] == "completed",
        "latent_persona_recovery_all_selected": lambda r: value(r, "latent_recovered"),
        "grounded_persona_recovery_all_selected": lambda r: value(r, "grounded_persona_recovered"),
        "answerable_accuracy_completed": lambda r: value(r, "latent_recovered") if r["identifiable"] and r["status"] == "completed" else None,
        "supported_response_agreement_completed": lambda r: value(r, "exact_supported_response") if r["status"] == "completed" else None,
        "clarification_sensitivity_completed": lambda r: value(r, "clarification_requested") if not r["identifiable"] and r["status"] == "completed" else None,
        "unsupported_fields_per_completed_query": lambda r: value(r, "unsupported_fields") if r["status"] == "completed" else None,
    }
    result["user_cluster_uncertainty"] = {name: _uncertainty(rows, fn, repetitions=repetitions, seed=seed)
                                          for name, fn in metrics.items()}
    return result


def summarize(rows, *, repetitions=2000, seed=20261105, condition_weights=None):
    """Summarize ``[{query, contract, record|None}]`` without publishing identities.

    A record is ``{status:'completed', inference:...}`` or ``{status:'error',...}``.
    Provided condition weights are fixed design inputs, never fitted to a target.
    """
    if type(repetitions) is not int or repetitions < 100 or type(seed) is not int:
        raise ValueError("Use an integer seed and at least 100 bootstrap repetitions")
    clean, seen = [], set()
    for raw in rows:
        if not isinstance(raw, dict) or not {"query", "contract", "record"} <= set(raw):
            raise ValueError("Each row requires query, contract and nullable record")
        query, contract, record = raw["query"], raw["contract"], raw["record"]
        checked = validate_contract(contract)
        if not isinstance(query, dict):
            raise ValueError("Query must be an object")
        if record is not None and not isinstance(record, dict):
            raise ValueError("Record must be an object or null")
        condition = query.get("condition", contract.get("condition"))
        if not isinstance(condition, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", condition):
            raise ValueError("Condition must be a short public protocol label")
        if contract.get("condition", condition) != condition:
            raise ValueError("Query and contract conditions disagree")
        if query.get("evidence", {}).get("user_id", contract["user_id"]) != contract["user_id"]:
            raise ValueError("Query and contract user binding disagree")
        identifier = query.get("query_id", contract.get("query_id"))
        if identifier is not None:
            if not isinstance(identifier, str) or not identifier or identifier in seen:
                raise ValueError("Query identities must be nonempty and unique")
            seen.add(identifier)
            if contract.get("query_id", identifier) != identifier:
                raise ValueError("Query and contract identities disagree")
        status = "pending" if record is None else record.get("status")
        if status not in ("pending", "completed", "error"):
            raise ValueError("Unknown record status")
        if record is not None and record.get("user_id", contract["user_id"]) != contract["user_id"]:
            raise ValueError("Record and contract user binding disagree")
        scored = score(record.get("inference"), contract) if status == "completed" else None
        kind = (record or {}).get("error_kind", "unknown")
        if not isinstance(kind, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", kind):
            kind = "unknown"
        clean.append({"condition": condition, "source_user": _source_user(contract),
                      "stratum": _stratum(contract), "identifiable": checked["identifiable"],
                      "status": status, "score": scored, "error_kind": kind})
    conditions = sorted({r["condition"] for r in clean})
    summaries = {c: _summarize([r for r in clean if r["condition"] == c], repetitions=repetitions, seed=seed)
                 for c in conditions}
    result = {"protocol": VERSION, "overall": _summarize(clean, repetitions=repetitions, seed=seed),
              "conditions": summaries,
              "metric_interpretation": {
                  "latent_recovery": "Correct complete private persona; clarification is unrecovered, not necessarily a reasoning error",
                  "grounded_recovery": "Correct complete persona with sufficient public evidence",
                  "answerable_accuracy": "Correct complete inference conditional on publicly identifiable target and completed response",
                  "support_agreement": "Exact supported fields and correct clarification decision",
                  "uncertainty": "Bootstrap source users, retaining paired conditions and replicas; no human-population guarantee",
                  "mixture": "Weights are supplied frozen design inputs; this function never fits them to a desired score"}}
    if condition_weights is not None:
        if (not isinstance(condition_weights, dict) or set(condition_weights) != set(conditions)
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in condition_weights.values())
                or not math.isclose(sum(condition_weights.values()), 1.0, rel_tol=0, abs_tol=1e-9)):
            raise ValueError("Fixed weights must cover all conditions, be nonnegative, and sum to one")
        weighted = lambda field: sum(condition_weights[c] * summaries[c][field] for c in conditions)
        weighted_count_fraction = lambda field: sum(condition_weights[c] * summaries[c][field] / summaries[c]["selected"] for c in conditions)
        result["fixed_mixture"] = {
            "condition_weights": dict(condition_weights),
            "completion_coverage": weighted("completion_coverage"),
            "publicly_answerable_fraction": weighted_count_fraction("answerable_selected"),
            "latent_persona_recovery_all_selected": weighted("latent_persona_recovery_all_selected"),
            "grounded_persona_recovery_all_selected": weighted("grounded_persona_recovery_all_selected"),
            "supported_response_agreement_all_selected": weighted("supported_response_agreement_all_selected"),
            "answerable_accuracy_completed": _rate(weighted_count_fraction("answerable_correct"), weighted_count_fraction("answerable_completed")),
            "interpretation": "Design-weighted condition rates; information availability and reasoning accuracy are separate quantities",
        }
    # Protect against accidental additions of NaN or non-JSON values.
    json.dumps(result, allow_nan=False)
    return result
