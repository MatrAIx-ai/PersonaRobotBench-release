"""Score one recorded episode into the per-episode `result.json` record."""
from .evidence import evaluation_fixture, with_evidence
from .outcome import summarize_outcome
from .physics_report import physics_report
from .process import summarize_process
from .protocol import time_limit_s


def score_episode(task, episode, runtime_checks=None):
    meta = episode.meta
    persona = meta["persona"]
    scope = meta.get("scope", "geometry_only")
    checks = dict(meta.get("runtime_checks") or {})
    checks.update(runtime_checks or {})
    outcome = summarize_outcome(task, with_evidence(task.native, meta["final_state"], episode), persona, scope, checks)
    process = summarize_process(task, episode, persona)
    execution = physics_report(episode)
    if (meta.get("physics") is True or scope == "runtime") and hasattr(task.native, "execution_audit"):
        audit = task.native.execution_audit(episode)
        execution["native_audit"] = audit
        execution["checks"].update({f"native_{name}": bool(value) for name, value in audit["checks"].items()})
        execution["faithful"] = execution["faithful"] is True and all(audit["checks"].values())
    duration = episode.duration()
    limit = time_limit_s(task)
    result = {
        "format": "persona_robot_bench.result/1",
        "episode_id": meta.get("episode_id"),
        "task": task.key,
        "persona": persona,
        "seed": meta.get("seed"),
        "split": meta.get("split"),
        "conditioning": meta.get("conditioning"),
        "track": meta.get("track"),
        "policy": meta.get("policy"),
        "assisted_grasp": meta.get("assisted_grasp"),
        "physics": meta.get("physics", False),
        "scope": scope,
        "duration_s": duration,
        "time_limit_s": limit,
        "timeout": bool(meta.get("timeout", duration > limit + 1e-6)),
        "outcome": outcome,
        "process": process,
        "execution": execution,
    }
    if evaluation_fixture(meta):
        result["evaluation_fixture"] = True
    return result
