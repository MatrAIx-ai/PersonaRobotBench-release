"""Express a benchmark result in the goal-state envelope of `pilot/real-human-persona`.

That branch reports `personalized_goal_state_task_success` as PASS / FAIL /
NOT_EVALUATED / NOT_APPLICABLE with the evidence behind each component
(`persona_robot_bench/evaluation/goal_state.py` there). This adapter fills the
same fields from a `result.json` record without importing the pilot code:

  semantic_end_state  the task's native checks for this user (personalized_success)
  persona_execution   the user's process preferences, or NOT_APPLICABLE when the
                      task declares none

Seeded layouts other than seed 0 are labelled `seeded_variant`; the pilot's
eligibility rule currently counts only the common initial layout.
"""
import copy

PRIMARY_METRIC = "personalized_goal_state_task_success"
RESULT_VERSION = "1.0"
SEMANTIC_VERIFIER = "task_logic.evaluate"
EXECUTION_VERIFIER = "persona_robot_bench.process.evaluate_process"


def _predicate(value, verifier, observations):
    return {"status": "PASS" if value else "FAIL", "value": bool(value), "reason": None,
            "evidence": {"verifier": verifier, "observations": copy.deepcopy(observations), "independent": True}}


def contract(task, persona):
    preferences = task.process_preferences(persona).get("preferences", {})
    out = {"id": f"{task.key}:{persona}", "version": task.spec.get("schema", ""),
           "source": f"{task.entry.folder}/task_logic.py + config/benchmark.json",
           "semantic_verifier": SEMANTIC_VERIFIER, "validated": True, "personalization": "what_to_do",
           "persona_execution_applicable": bool(preferences)}
    if preferences:
        out["persona_execution_verifier"] = EXECUTION_VERIFIER
    else:
        out["persona_execution_inapplicable_reason"] = "The task declares no process preferences for this user."
    return out


def to_goal_state(task, result, episode_meta=None):
    meta = episode_meta or {}
    outcome, process = result["outcome"], result["process"]
    agreed = contract(task, result["persona"])
    semantic = _predicate(outcome["personalized_success"], SEMANTIC_VERIFIER,
                          {"checks": outcome["checks"], "failed_checks": outcome["failed_checks"],
                           "final_state": meta.get("final_state")})
    if agreed["persona_execution_applicable"]:
        prefs = {k: v for k, v in process["checks"].items() if process["tags"].get(k) == "preference"}
        execution = _predicate(bool(process["preference_success"]), EXECUTION_VERIFIER,
                               {"checks": prefs, "metrics": process.get("metrics", {})})
        value = semantic["value"] and execution["value"]
    else:
        execution = {"status": "NOT_APPLICABLE", "value": None,
                     "reason": agreed["persona_execution_inapplicable_reason"], "evidence": {}}
        value = semantic["value"]
    seed = result.get("seed")
    scope = "runtime" if result.get("physics") else "geometry_only"
    provenance = {"kind": "policy_execution", "policy": result.get("policy"),
                  "started_from_initial": True, "initial_layout": "initial" if seed in (0, None) else "seeded_variant",
                  "seed": seed, "manual_control": False, "replay": False,
                  "privileged": bool(result.get("outcome", {}).get("privileged_policy")),
                  "assisted_grasp": result.get("assisted_grasp"), "physics": result.get("physics"),
                  "policy_steps_executed": len(meta.get("skills", [])) or None}
    return {"result_version": RESULT_VERSION,
            "primary_metric": {"name": PRIMARY_METRIC, "status": "PASS" if value else "FAIL", "value": bool(value),
                               "reason": None, "scope": scope,
                               "components": {"semantic_end_state": semantic, "persona_execution": execution}},
            "auxiliary_metrics": {"validity": outcome["validity"],
                                  "preference_satisfaction": outcome["preference_satisfaction"],
                                  "wrong_persona_success": outcome["wrong_persona_success"],
                                  "process_validity": process.get("validity"),
                                  "faithful_execution": result.get("execution", {}).get("faithful")},
            "provenance": provenance, "goal_contract": agreed}
