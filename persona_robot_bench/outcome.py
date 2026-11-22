"""Final-state scoring that separates task validity from the user's preference.

The native `evaluate` of each task stays the authority on every check. This
module only tags those checks, adds runtime checks (e.g. objects_stationary),
and scores the same final state against every persona of the task.
"""


def evaluate_outcome(task, state, persona, scope="geometry_only", runtime_checks=None):
    """Score one final state for one persona.

    personalized_success  native success for this user (plus runtime checks)
    validity              every persona-independent check passes
    preference_satisfaction  fraction of this user's preference checks that pass
    """
    native = task.native_evaluate(state, persona, scope)
    checks = dict(native.get("checks", {}))
    for name, value in (runtime_checks or {}).items():
        checks[name] = bool(value)
    tags = {name: task.tag(name) for name in checks}
    preference = [checks[n] for n in checks if tags[n] == "preference"]
    validity = [checks[n] for n in checks if tags[n] == "validity"]
    error = native.get("error")
    success = bool(native.get("success")) and all(checks.values()) and not error
    return {
        "persona": persona,
        "scope": scope,
        "personalized_success": success,
        "validity": all(validity) and not error,  # vacuously true when every check is a preference
        "preference_satisfaction": (sum(preference) / len(preference)) if preference and not error else None,
        "checks": checks,
        "tags": tags,
        "failed": sorted(n for n, ok in checks.items() if not ok),
        "native_metrics": native.get("metrics", {}),
        "error": error,
    }


def evaluate_all_personas(task, state, scope="geometry_only", runtime_checks=None):
    return {p: evaluate_outcome(task, state, p, scope, runtime_checks) for p in task.persona_ids()}


def summarize_outcome(task, state, persona, scope="geometry_only", runtime_checks=None):
    """Compact record for an episode: own-persona result plus the cross-persona row."""
    results = evaluate_all_personas(task, state, scope, runtime_checks)
    own = results[persona]
    satisfied = sorted(p for p, r in results.items() if r["personalized_success"])
    return {
        "persona": persona,
        "scope": scope,
        "personalized_success": own["personalized_success"],
        "any_persona_success": bool(satisfied),
        # Completed the task, but for somebody else: the persona-blind failure mode.
        "wrong_persona_success": bool(satisfied) and not own["personalized_success"],
        "validity": own["validity"],
        "preference_satisfaction": own["preference_satisfaction"],
        "satisfied_personas": satisfied,
        "cross": {p: {"success": r["personalized_success"],
                      "preference_satisfaction": r["preference_satisfaction"]}
                  for p, r in results.items()},
        "failed_checks": own["failed"],
        "checks": own["checks"],
        "tags": own["tags"],
        "native_metrics": own["native_metrics"],
        "error": own["error"],
    }
