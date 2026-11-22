"""Aggregate per-episode results into benchmark tables.

Input rows are the `result.json` records written per episode (see `score_episode`).
Headline numbers per (policy, track, conditioning):

  personalized_success   task done the way *this* user wants (Wilson 95% CI)
  wrong_persona_rate     done, but the way another user wants
  process_success        all of this user's process preferences met
  discrimination         mean diagonal - mean off-diagonal of the persona
                         confusion matrix; 0 for a persona-blind policy
  identification_acc     the user whose preferences the outcome best matches is
                         the conditioned user (ties count as wrong)
  blind_gap              personalized_success minus the same policy's score
                         with conditioning "none"
"""
import json
import math
from collections import defaultdict
from pathlib import Path

GROUP = ("policy", "track", "conditioning")


def wilson(successes, n, z=1.96):
    if n == 0:
        return None, None
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _rate(rows, key):
    values = [bool(r[key]) for r in rows if r.get(key) is not None]
    k, n = sum(values), len(values)
    low, high = wilson(k, n)
    return {"rate": k / n if n else None, "n": n, "ci95": [low, high]}


def flatten(result):
    """One flat row per episode for grouping."""
    outcome, process = result["outcome"], result.get("process") or {}
    return {
        "policy": result["policy"], "track": result["track"], "conditioning": result["conditioning"],
        "task": result["task"], "persona": result["persona"], "seed": result["seed"],
        "personalized_success": outcome["personalized_success"],
        "any_persona_success": outcome["any_persona_success"],
        "wrong_persona_success": outcome["wrong_persona_success"],
        "validity": outcome["validity"],
        "preference_satisfaction": outcome["preference_satisfaction"],
        "process_validity": process.get("validity"),
        "process_success": process.get("preference_success"),
        "process_satisfaction": process.get("preference_satisfaction"),
        "cross": outcome["cross"],
        "process_cross": process.get("cross", {}),
        "duration_s": result.get("duration_s"),
        "timeout": result.get("timeout"),
    }


def confusion(rows, key="success", source="cross"):
    """C[i][j] = mean over episodes conditioned on i of (outcome satisfies persona j)."""
    personas = sorted({r["persona"] for r in rows} | {p for r in rows for p in r[source]})
    matrix = {}
    for i in personas:
        mine = [r for r in rows if r["persona"] == i]
        matrix[i] = {j: _mean([float(bool(r[source].get(j, {}).get(key))) for r in mine]) for j in personas}
    diag = [matrix[i][i] for i in personas if matrix[i][i] is not None]
    off = [matrix[i][j] for i in personas for j in personas if i != j and matrix[i][j] is not None]
    discrimination = (_mean(diag) - _mean(off)) if diag and off else None
    return {"personas": personas, "matrix": matrix, "discrimination": discrimination}


def identification_accuracy(rows):
    hits = []
    for r in rows:
        scores = {p: v.get("preference_satisfaction") for p, v in r["cross"].items()
                  if v.get("preference_satisfaction") is not None}
        if not scores:
            continue
        best = max(scores.values())
        winners = [p for p, s in scores.items() if s == best]
        hits.append(winners == [r["persona"]])
    return _mean([float(h) for h in hits])


def summarize(results):
    rows = [flatten(r) for r in results]
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in GROUP)].append(r)
    summary = []
    for key, members in sorted(groups.items()):
        tasks = defaultdict(list)
        for r in members:
            tasks[r["task"]].append(r)
        per_task = {}
        for task, task_rows in sorted(tasks.items()):
            per_task[task] = {
                "personalized_success": _rate(task_rows, "personalized_success"),
                "wrong_persona_rate": _rate(task_rows, "wrong_persona_success"),
                "validity": _rate(task_rows, "validity"),
                "preference_satisfaction": _mean([r["preference_satisfaction"] for r in task_rows]),
                "process_validity": _rate(task_rows, "process_validity"),
                "process_success": _rate(task_rows, "process_success"),
                "process_satisfaction": _mean([r["process_satisfaction"] for r in task_rows]),
                "outcome_confusion": confusion(task_rows),
                "process_confusion": confusion(task_rows, "preference_success", "process_cross"),
                "identification_accuracy": identification_accuracy(task_rows),
                "mean_duration_s": _mean([r["duration_s"] for r in task_rows]),
                "timeouts": sum(bool(r["timeout"]) for r in task_rows),
                "episodes": len(task_rows),
            }
        macro = {name: _mean([t[name]["rate"] for t in per_task.values()])
                 for name in ("personalized_success", "wrong_persona_rate", "validity", "process_validity", "process_success")}
        macro["preference_satisfaction"] = _mean([t["preference_satisfaction"] for t in per_task.values()])
        macro["process_satisfaction"] = _mean([t["process_satisfaction"] for t in per_task.values()])
        macro["discrimination"] = _mean([t["outcome_confusion"]["discrimination"] for t in per_task.values()])
        macro["process_discrimination"] = _mean([t["process_confusion"]["discrimination"] for t in per_task.values()])
        macro["identification_accuracy"] = _mean([t["identification_accuracy"] for t in per_task.values()])
        summary.append({**dict(zip(GROUP, key)), "episodes": len(members), "macro": macro, "tasks": per_task})
    _add_blind_gap(summary)
    return {"groups": summary}


def _add_blind_gap(summary):
    blind = {(g["policy"], g["track"]): g for g in summary if g["conditioning"] == "none"}
    for g in summary:
        base = blind.get((g["policy"], g["track"]))
        if base is None or base is g:
            continue
        mine, theirs = g["macro"]["personalized_success"], base["macro"]["personalized_success"]
        g["macro"]["blind_gap"] = None if mine is None or theirs is None else mine - theirs


def to_markdown(summary):
    lines = ["| Policy | Track | Conditioning | Episodes | Personalized success | Wrong-persona | Validity | "
             "Pref. satisfaction | Process success | Discrimination | Process discrim. | Ident. acc. | Blind gap |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def f(v):
        return "–" if v is None else f"{v:.2f}"

    for g in summary["groups"]:
        m = g["macro"]
        lines.append(f"| {g['policy']} | {g['track']} | {g['conditioning']} | {g['episodes']} | "
                     f"{f(m['personalized_success'])} | {f(m['wrong_persona_rate'])} | {f(m['validity'])} | "
                     f"{f(m['preference_satisfaction'])} | {f(m['process_success'])} | {f(m['discrimination'])} | "
                     f"{f(m['process_discrimination'])} | {f(m['identification_accuracy'])} | {f(m.get('blind_gap'))} |")
    return "\n".join(lines) + "\n"


def load_results(paths):
    results = []
    for path in paths:
        path = Path(path)
        files = sorted(path.rglob("result.json")) if path.is_dir() else [path]
        for file in files:
            if file.suffix == ".jsonl":
                results.extend(json.loads(line) for line in file.read_text().splitlines() if line.strip())
            else:
                results.append(json.loads(file.read_text()))
    return results
