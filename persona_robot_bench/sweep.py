"""Expert yield sweep on the kinematic backend, in parallel processes.

    python -m persona_robot_bench sweep --seeds 0-2 [--tasks glass lamp] [--workers 32] [--out sweep.jsonl]

One JSON line per episode (success, failed checks, failed skills, furniture
penetration) and a per-task, per-user yield table at the end.
"""
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed


def run_one(job):
    key, persona, seed, policy = job
    from .backends.kinematic import KinematicBackend
    from .env import PersonaEnv
    from .experts import make_policy, run_episode
    from .task_api import load_task
    started = time.time()
    try:
        task = load_task(key)
        episode = run_episode(PersonaEnv(task, KinematicBackend(task)), make_policy(policy, task, persona),
                              persona, seed, policy_name=policy)
        result = episode.outcome
        penetration = result["execution"]["furniture_penetration"] or {}
        return {"task": key, "persona": persona, "seed": seed, "ok": result["outcome"]["personalized_success"],
                "failed": result["outcome"]["failed_checks"],
                "process_failed": [k for k, v in result["process"]["checks"].items() if not v],
                "skills_failed": [s["action"]["skill"] + ": " + s["result"].get("reason", "")
                                  for s in episode.meta["skills"] if s["result"]["status"] != "ok"],
                "penetration_m": round(penetration.get("max_m", 0.0), 3), "collider": penetration.get("collider"),
                "held_penetration_m": round((result["execution"].get("held_object_penetration") or {}).get("max_m", 0.0), 3),
                "held_collider": (result["execution"].get("held_object_penetration") or {}).get("collider"),
                "faithful": result["execution"].get("faithful"),
                "events": [{k: v for k, v in e.items() if k != "time"} for e in episode.events
                           if e["kind"] in ("place_path_blocked", "place_path_planned", "carry_into_furniture", "release_handle")],
                "sim_s": round(episode.duration(), 1), "wall_s": round(time.time() - started, 1)}
    except Exception as exc:
        return {"task": key, "persona": persona, "seed": seed, "ok": False, "error": repr(exc),
                "trace": traceback.format_exc()[-800:]}


def sweep(tasks, seeds, policy="expert", workers=None, out=None, resume=False):
    """With `resume`, episodes already in `out` are kept and not run again (preempted jobs)."""
    from .task_api import load_task
    jobs = [(k, p, s, policy) for k in tasks for p in load_task(k).persona_ids() for s in seeds]
    workers = workers or int(os.environ.get("PRB_WORKERS", 0)) or os.cpu_count()
    rows = []
    if resume and out and os.path.exists(out):
        index = {job[:3]: i for i, job in enumerate(jobs)}
        with open(out) as f:
            previous = [json.loads(line) for line in f if line.strip()]
        rows = [(index[key], r) for r in previous if (key := (r["task"], r["persona"], r["seed"])) in index]
        done = {jobs[i][:3] for i, _ in rows}
        jobs_left = [(i, job) for i, job in enumerate(jobs) if job[:3] not in done]
    else:
        jobs_left = list(enumerate(jobs))
    sink = open(out, "a" if resume else "w") if out else None
    with ProcessPoolExecutor(max(1, min(workers, len(jobs_left)))) as pool:
        # Write rows as they finish, so one slow episode does not hold back the others.
        futures = {pool.submit(run_one, job): i for i, job in jobs_left}
        for future in as_completed(futures):
            row = future.result()
            rows.append((futures[future], row))
            if sink:
                sink.write(json.dumps(row) + "\n")
                sink.flush()
    if sink:
        sink.close()
    return [row for _, row in sorted(rows, key=lambda r: r[0])]


def table(rows):
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], {}).setdefault(r["persona"], []).append(r)
    columns = sorted({r["persona"] for r in rows})
    lines = ["| Task | " + " | ".join(f"User {p}" for p in columns) + " | Max penetration (m) |",
             "|---" * (len(columns) + 2) + "|"]
    total = ok = 0
    for key, personas in by_task.items():
        cells = []
        for persona in columns:
            rs = personas.get(persona, [])
            cells.append(f"{sum(r['ok'] for r in rs)}/{len(rs)}" if rs else "-")
            total += len(rs)
            ok += sum(r["ok"] for r in rs)
        depth = max((r.get("penetration_m", 0.0) for rs in personas.values() for r in rs), default=0.0)
        lines.append(f"| {key} | {' | '.join(cells)} | {depth:.3f} |")
    lines.append(f"\nPersonalized success: {ok}/{total}")
    return "\n".join(lines)
