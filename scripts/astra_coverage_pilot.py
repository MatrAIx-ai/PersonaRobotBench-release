#!/usr/bin/env python3
"""Single-seed Astra coverage pilot; isolated from the formal ten-seed protocol.

The explicit run command starts one resource-guarded Isaac episode at a time.
Completed failures and interrupted slots are never resampled automatically.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.model_rollouts import (atomic_json, binding, digest, process_identity,
                                   read_plan, simulator_environment, source_files,
                                   stop_process, verify_source)

GIB = 1024 ** 3


def now():
    return datetime.now(timezone.utc).isoformat()


def validate_plan(plan):
    from persona_robot_bench.model_evaluation import plan_fingerprint
    if plan.get("plan_id") != plan_fingerprint(plan):
        raise ValueError("Plan fingerprint mismatch")
    protocol = plan["protocol"]
    if (protocol["name"] != "astra_single_seed_coverage_pilot"
            or protocol["seeds"] != [100] or protocol["trials_per_persona"] != 1
            or protocol["effort"] not in ("low", "medium") or protocol["max_requests"] != 3
            or plan["models"] != [{"alias": "astra", "provider": "openai_codex",
                                    "model": "gpt-6-astra", "transport": "codex_cli"}]):
        raise ValueError("Not an authorized single-seed, low/medium-effort, three-call Astra pilot")
    tasks = plan["tasks"]
    if sorted(t["task_id"] for t in tasks) != list(range(1, 101)):
        raise ValueError("Expected exactly tasks1..100")
    expected = {(t["task_id"], p) for t in tasks for p in t["personas"]}
    attempts = plan["attempts"]
    if len(expected) != 217 or len(attempts) != 217:
        raise ValueError("Expected217 task-local persona episodes")
    if len({a["attempt_id"] for a in attempts}) != 217:
        raise ValueError("Duplicate attempt IDs")
    if {(a["task_id"], a["persona"]) for a in attempts} != expected:
        raise ValueError("Persona denominator mismatch")
    by_task = {t["task_id"]: t for t in tasks}
    for attempt in attempts:
        task = by_task[attempt["task_id"]]
        if (attempt["seed"] != 100 or attempt["model"] != "gpt-6-astra"
                or attempt["model_alias"] != "astra"
                or attempt["attempt_id"] != f"astra_task{task['task_id']:03d}_{attempt['persona']}_s0100"
                or attempt["task_key"] != task["key"] or attempt["task_folder"] != task["folder"]):
            raise ValueError("Attempt identity mismatch")
        debit = attempt.get("prior_cli_invocations", 0)
        if type(debit) is not int or not 0 <= debit < 3:
            raise ValueError("Prior setup calls must leave at least one authorized invocation")
    return plan


def plan_pilot(out, prior_paths=(), effort="medium"):
    if effort not in ("low", "medium"):
        raise ValueError("Authorized reasoning efforts are low and medium")
    if os.environ.get("PRB_TRIAL_TASKS") or os.environ.get("PRB_SPEC_DIR"):
        raise ValueError("Unset screening task/spec overrides")
    from persona_robot_bench.registry import all_tasks
    from persona_robot_bench.model_evaluation import plan_fingerprint
    from scripts.task_registry import ALL_TASKS
    catalog = {n: folder for n, _, folder in ALL_TASKS}
    tasks = []
    for entry in sorted(all_tasks(), key=lambda e: e.number):
        if catalog.get(entry.number) != entry.folder:
            raise ValueError("Release catalog/runtime mismatch")
        personas = sorted(json.loads((entry.root / "config/personas.json").read_text()))
        if not personas or any(not p.isalnum() for p in personas):
            raise ValueError("Invalid persona IDs")
        tasks.append({"task_id": entry.number, "key": entry.key, "folder": entry.folder,
                      "layout_id": entry.layout_seed, "personas": personas})
    attempts = [{"attempt_id": f"astra_task{t['task_id']:03d}_{p}_s0100", "model_alias": "astra",
                 "model": "gpt-6-astra", "task_id": t["task_id"], "task_key": t["key"],
                 "task_folder": t["folder"], "persona": p, "seed": 100}
                for t in tasks for p in t["personas"]]
    debits, prior_records = Counter(), []
    for prior_path in prior_paths:
        prior_path = prior_path.resolve()
        prior = validate_plan(read_plan(prior_path))
        if prior["protocol"]["effort"] != effort:
            raise ValueError("Setup budget carryover must use the same reasoning effort")
        for old in prior["attempts"]:
            status_path = prior_path.parent / old["attempt_id"] / "status.json"
            if not status_path.exists():
                continue
            status = json.loads(status_path.read_text())
            if status.get("status") != "infra_error" or status.get("plan_id") != prior["plan_id"]:
                raise ValueError("Budget carryover accepts only preserved unscored setup failures")
            for relative, expected in status["artifacts"].items():
                if digest(status_path.parent / relative) != expected:
                    raise ValueError("Prior setup evidence changed")
            consumed = status["evidence"]["invocations"]
            debits[old["attempt_id"]] += consumed
            prior_records.append({"plan_id": prior["plan_id"], "attempt_id": old["attempt_id"],
                                  "status_file": str(status_path), "status_sha256": digest(status_path),
                                  "cli_invocations": consumed, "scores_imported": False})
    for attempt in attempts:
        if debits[attempt["attempt_id"]]:
            attempt["prior_cli_invocations"] = debits[attempt["attempt_id"]]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    plan = {"schema_version": 1, "created_at": now(),
            "source": {"git_commit": commit, "files": source_files()},
            "protocol": {"name": "astra_single_seed_coverage_pilot", "privileged": True,
                         "conditioning": "structured", "split": "train", "seeds": [100],
                         "trials_per_persona": 1, "effort": effort, "max_requests": 3,
                         "max_actions": 64, "controller_timeout_s": 360,
                         "inference_timeout_s": 240, "wall_seconds": 1800,
                         "gpu": 0, "cpu_threads": 2,
                         "experience": "scripts/model_physics_minimal.kit",
                         "observation": "structured state and privileged goals; no RGB",
                         "retry_policy": "No broker or episode retries; built-in CLI transport retry behavior is not independently controlled or attested",
                         "budget": "At most651 Codex CLI invocations; <=3 per episode, stop early when done",
                         "output_token_cap": None,
                         "token_economy": f"{effort} reasoning, compact complete request, short controller instructions, concise rationale",
                         "model_identity": "CLI configuration; not provider-attested response model",
                         "visual_review": "not performed; native automatic metrics only",
                         "aggregation": "mean_task(mean_persona(single_seed_success)); null until all217 scored"},
            "prior_setup_budget_debits": prior_records,
            "models": [{"alias": "astra", "provider": "openai_codex", "model": "gpt-6-astra",
                        "transport": "codex_cli"}], "tasks": tasks, "attempts": attempts}
    plan["plan_id"] = plan_fingerprint(plan)
    validate_plan(plan)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "plan.json").exists():
        raise FileExistsError("Plan already exists; choose a new directory or resume it")
    # Small authored source only. No asset/worktree copies or runtime output.
    with tarfile.open(out / "source_snapshot.tar.gz", "x:gz") as archive:
        for relative in plan["source"]["files"]:
            archive.add(ROOT / relative, arcname=relative, recursive=False)
    atomic_json(out / "plan.json", plan)
    print(json.dumps({"plan": str((out / "plan.json").resolve()), "tasks": 100,
                      "episodes": 217, "reasoning_effort": effort,
                      "maximum_cli_invocations": 651}), flush=True)
    return plan


def resources(gpu=0, directory=ROOT):
    available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    result = {"host_available_bytes": available, "disk_free_bytes": shutil.disk_usage(directory).free}
    probe = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=10)
    if probe.returncode:
        raise RuntimeError("Unable to inspect GPU resources")
    memory, utilization = [int(v.strip()) for v in probe.stdout.strip().split(",")]
    result.update(gpu_free_bytes=memory * 1024 ** 2, gpu_utilization_percent=utilization)
    return result


def queue_note(plan, directory, state, **details):
    """Operational state is separate from immutable per-episode evidence."""
    record = {"schema": "persona_robot_bench.astra_queue_activity/1", "plan_id": plan["plan_id"],
              "state": state, "updated_at": now(), **details}
    atomic_json(directory / "queue_status.json", record)
    return record


def wait_for_startup_resources(plan, directory, attempt, poll_seconds=30):
    """Wait without reserving a CLI call or creating an episode directory.

    Heartbeats preserve the first wait time, including a supervisor restart.
    This is an observed resource wait, never evidence of a simulator deadlock.
    """
    if not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise ValueError("Resource polling interval must be finite and positive")
    path = directory / "queue_status.json"
    prior = json.loads(path.read_text()) if path.exists() else {}
    started = time.time()
    if (prior.get("plan_id") == plan["plan_id"] and prior.get("state") == "waiting_resources"
            and prior.get("attempt_id") == attempt["attempt_id"]
            and type(prior.get("wait_started_unix")) in (int, float)
            and math.isfinite(prior["wait_started_unix"]) and prior["wait_started_unix"] <= started):
        started = prior["wait_started_unix"]
    while True:
        initial = resources(plan["protocol"]["gpu"], directory)
        if (initial["host_available_bytes"] >= 6 * GIB and initial["disk_free_bytes"] >= 10 * GIB
                and initial["gpu_free_bytes"] >= 3 * GIB):
            return initial
        queue_note(plan, directory, "waiting_resources", attempt_id=attempt["attempt_id"], resources=initial,
                   wait_started_unix=started, waiting_seconds=max(0, time.time() - started),
                   required_bytes={"host_available_bytes": 6 * GIB, "gpu_free_bytes": 3 * GIB,
                                   "disk_free_bytes": 10 * GIB},
                   cli_invocations_started_by_wait=0, reason="startup_resource_guard")
        try:
            time.sleep(poll_seconds)
        except BaseException:
            queue_note(plan, directory, "resource_wait_interrupted", attempt_id=attempt["attempt_id"],
                       wait_started_unix=started, cli_invocations_started_by_wait=0)
            raise


def check_inference_stop(plan, directory, attempt, stored):
    """Unknown/provider failures stop all new model spend, including resume."""
    try:
        evidence = receipt_summary(directory / attempt["attempt_id"],
                                   max_calls=3 - attempt.get("prior_cli_invocations", 0),
                                   expected_effort=plan["protocol"]["effort"])
        if evidence != stored.get("evidence"):
            raise ValueError("Inference evidence changed since finalization; no new model call")
    except Exception as exc:
        queue_note(plan, directory, "inference_attention", attempt_id=attempt["attempt_id"],
                   reason=f"Unverifiable inference evidence ({type(exc).__name__}); new model calls stopped")
        raise
    if evidence["infrastructure_error"]:
        queue_note(plan, directory, "inference_attention", attempt_id=attempt["attempt_id"],
                   inference_failures=evidence.get("infrastructure_failures", []),
                   reason="Unresolved inference infrastructure error requires explicit recovery; no automatic retry")
        raise RuntimeError("Unresolved inference infrastructure error; all new model calls stopped, no automatic retry")
    return evidence


def preflight(plan):
    validate_plan(plan)
    verify_source(plan)
    if os.environ.get("PRB_TRIAL_TASKS") or os.environ.get("PRB_SPEC_DIR"):
        raise ValueError("Unset screening task/spec overrides")
    from persona_robot_bench import load_task
    from persona_robot_bench.task_api import scene_path
    from persona_robot_bench.external_controller import FileSkillController
    for row in plan["tasks"]:
        task = load_task(row["key"])
        if task.entry.folder != row["folder"] or task.persona_ids() != row["personas"]:
            raise ValueError("Task/persona binding changed")
        if not scene_path(task.entry, task.config).is_file():
            raise ValueError(f"Task{row['task_id']} lacks its scene")
        for persona in row["personas"]:
            task.reference_state(persona)
        with tempfile.TemporaryDirectory() as tmp:
            FileSkillController(task, row["personas"][0], tmp, "offline_preflight",
                                reasoning_effort=plan["protocol"]["effort"], max_requests=3, privileged=True)
    return {"source_verified": True, "tasks_loaded": 100, "personas": 217,
            "model_called": False, "physics_started": False}


def receipt_summary(target, max_calls=3, expected_effort="low"):
    """A separate transport verifier validates actual CLI output, not HTTPS fiction."""
    from scripts.astra_pilot_broker import verify_receipts
    return verify_receipts(target / "controller", max_calls=max_calls, expected_effort=expected_effort)


def native_scores(plan, attempt, target):
    from persona_robot_bench.model_evaluation import _native_scores
    files = {(target / name).resolve() for name in ("result.json", "episode.npz")}
    scores = _native_scores(plan, attempt, target, files, {})
    scores["strict_success"] = bool(scores["strict_success"]
                                    and scores["process_preference_success"] is not False)
    return scores


def finalize(plan, attempt, target, returncode, supervisor_error=None):
    scores, reason = None, supervisor_error
    status = "infra_error"
    worker_path = target / "worker.json"
    worker = json.loads(worker_path.read_text()) if worker_path.exists() else {}
    evidence = receipt_summary(target, max_calls=3 - attempt.get("prior_cli_invocations", 0),
                               expected_effort=plan["protocol"]["effort"])
    if not reason:
        if evidence["infrastructure_error"]:
            reason = "Astra broker transport/auth/quota/inference infrastructure failure"
        elif returncode or worker.get("status") != "completed":
            reason = "Simulator or resource guard did not complete"
        elif worker.get("termination") == "execution_error":
            reason = "Unexpected skill execution exception"
        elif "response timeout" in (worker.get("controller_error") or ""):
            reason = "Model controller response timed out without a complete decision"
        elif not evidence["completed_calls"]:
            reason = "Missing genuine completed CLI inference evidence"
        else:
            try:
                scores = native_scores(plan, attempt, target)
            except Exception as exc:
                reason = f"Native result validation failed ({type(exc).__name__}): {str(exc)[:1000]}"
            else:
                if evidence["policy_error"]:
                    status, reason = "policy_error", "Invalid/refused model policy; no resampling"
                else:
                    status = "completed"
    artifacts = {p.relative_to(target).as_posix(): digest(p) for p in sorted(target.rglob("*"))
                 if p.is_file() and p != target / "status.json"}
    record = {**binding(plan, attempt), "status": status, "reason": reason, "native_scores": scores,
              "evidence": evidence, "returncode": returncode, "artifacts": artifacts, "finished_at": now()}
    atomic_json(target / "status.json", record)
    return record


def report(plan, directory, verify=True):
    validate_plan(plan)
    planned_ids = {a["attempt_id"] for a in plan["attempts"]}
    if any(p.parent.name not in planned_ids for p in directory.glob("*/status.json")):
        raise ValueError("Unplanned attempt directory present")
    rows = []
    usage, statuses = Counter(), Counter()
    prior_calls = sum(a.get("prior_cli_invocations", 0) for a in plan["attempts"])
    calls = prior_calls
    for attempt in plan["attempts"]:
        target = directory / attempt["attempt_id"]
        status_path = target / "status.json"
        row = {**attempt, "status": "planned", "scored": False, "success": None}
        if status_path.exists():
            stored = json.loads(status_path.read_text())
            for key, value in binding(plan, attempt).items():
                if stored.get(key) != value:
                    raise ValueError(f"Status identity mismatch: {attempt['attempt_id']} {key}")
            row["status"] = stored["status"]
            if row["status"] not in ("running", "completed", "policy_error", "infra_error"):
                raise ValueError("Unknown attempt status")
            if row["status"] != "running":
                if verify:
                    for relative, expected in stored.get("artifacts", {}).items():
                        path = target / relative
                        if path.resolve().is_relative_to(target.resolve()) is False or digest(path) != expected:
                            raise ValueError(f"Artifact modified: {path}")
                evidence = receipt_summary(target, max_calls=3 - attempt.get("prior_cli_invocations", 0),
                                           expected_effort=plan["protocol"]["effort"])
                if evidence != stored["evidence"]:
                    raise ValueError("CLI evidence changed since finalization")
                calls += evidence["invocations"]
                usage.update(evidence["usage"])
                row["evidence"] = evidence
                if row["status"] in ("completed", "policy_error"):
                    scores = native_scores(plan, attempt, target)
                    if scores != stored["native_scores"]:
                        raise ValueError("Native scores changed")
                    if evidence["infrastructure_error"] or not evidence["completed_calls"]:
                        raise ValueError("Scored slot lacks genuine inference evidence")
                    if (row["status"] == "policy_error") != evidence["policy_error"]:
                        raise ValueError("Policy error status disagrees with preserved model output")
                    row.update(scored=True, success=row["status"] == "completed" and scores["strict_success"],
                               native_scores=scores)
            else:
                evidence = receipt_summary(target, max_calls=3 - attempt.get("prior_cli_invocations", 0),
                                           expected_effort=plan["protocol"]["effort"])
                calls += evidence["invocations"]
                usage.update(evidence["usage"])
                row["evidence"] = evidence
        statuses[row["status"]] += 1
        rows.append(row)
    scored = [r for r in rows if r["scored"]]
    complete = len(scored) == 217
    macro = None
    if complete:
        macro = sum(sum(r["success"] for r in rows if r["task_id"] == t["task_id"]) / len(t["personas"])
                    for t in plan["tasks"]) / 100
    result = {"plan_id": plan["plan_id"], "updated_at": now(), "protocol": plan["protocol"],
              "task_denominator": 100, "episode_denominator": 217,
              "reasoning_effort": plan["protocol"]["effort"], "statuses": dict(statuses),
              "scored_episodes": len(scored), "successful_episodes": sum(r["success"] for r in scored),
              "cli_invocations": calls, "maximum_cli_invocations": 651, "usage": dict(usage),
              "prior_setup_cli_invocations": prior_calls,
              "usage_scope": "Completed CLI turns only; interrupted setup usage may be unavailable",
              "all217_scored": complete, "full100_task_macro_success": macro,
              "single_seed_pilot_only": True, "rows": rows}
    activity = directory / "queue_status.json"
    if activity.exists():
        current = json.loads(activity.read_text())
        if current.get("plan_id") != plan["plan_id"]:
            raise ValueError("Queue activity belongs to another plan")
        result["queue_activity"] = current
    atomic_json(directory / "report.json", result)
    atomic_json(directory / "progress.json", {k: v for k, v in result.items() if k not in ("rows", "protocol")})
    return result


def run(args):
    args.plan = args.plan.resolve()
    plan = validate_plan(read_plan(args.plan))
    preflight(plan)
    if not args.isaac_python.is_file() or not os.access(args.isaac_python, os.X_OK):
        raise ValueError("Isaac launcher missing")
    codex = shutil.which("codex")
    if not codex:
        raise ValueError("Codex CLI missing")
    login = subprocess.run([codex, "login", "status"], capture_output=True, text=True, timeout=15)
    if login.returncode:
        raise ValueError("Codex is not authenticated; no model call made")
    directory = args.plan.parent
    with (directory / ".run.lock").open("a") as lock, (Path(tempfile.gettempdir()) /
            f"prb-model-gpu-{os.getuid()}-{plan['protocol']['gpu']}.lock").open("a") as gpu_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report(plan, directory)
        # A task selection cannot bypass unresolved inference infrastructure.
        # Native failures remain unscored and are skipped without retry.
        for old_attempt in plan["attempts"]:
            old_path = directory / old_attempt["attempt_id"] / "status.json"
            if old_path.exists():
                old = json.loads(old_path.read_text())
                if old.get("status") == "infra_error":
                    check_inference_stop(plan, directory, old_attempt, old)
        launched = 0
        for attempt in plan["attempts"]:
            if args.tasks and attempt["task_id"] not in args.tasks:
                continue
            target = directory / attempt["attempt_id"]
            previous = target / "status.json"
            if previous.exists():
                status = json.loads(previous.read_text())["status"]
                if status in ("completed", "policy_error"):
                    continue
                if status == "infra_error":
                    queue_note(plan, directory, "quarantined", attempt_id=attempt["attempt_id"],
                               reason="Existing native/infrastructure slot retained without retry")
                    continue
                raise RuntimeError(f"{attempt['attempt_id']} is {status}; no automatic retry")
            if args.max_episodes and launched >= args.max_episodes:
                break
            if target.exists() and any(target.iterdir()):
                raise RuntimeError("Interrupted slot artifacts exist; no automatic retry")
            verify_source(plan)
            initial = wait_for_startup_resources(plan, directory, attempt, getattr(args, "resource_poll_seconds", 30))
            verify_source(plan)
            queue_note(plan, directory, "starting", attempt_id=attempt["attempt_id"])
            target.mkdir(parents=True, exist_ok=True)
            atomic_json(target / "resources_before.json", initial)
            running = {**binding(plan, attempt), "status": "running", "started_at": now(),
                       "processes": [process_identity(os.getpid())]}
            atomic_json(previous, running)
            broker = guard = None
            error = None
            try:
                with (target / "broker.log").open("w") as blog, (target / "guard.log").open("w") as glog:
                    broker = subprocess.Popen([sys.executable, str(ROOT / "scripts/astra_pilot_broker.py"),
                        "--exchange", str(target / "controller"), "--model", "gpt-6-astra", "--effort", plan["protocol"]["effort"],
                        "--timeout-seconds", str(plan["protocol"]["inference_timeout_s"]),
                        "--max-calls", str(3 - attempt.get("prior_cli_invocations", 0))],
                        cwd=ROOT, stdout=blog, stderr=subprocess.STDOUT, start_new_session=True)
                    command = [sys.executable, str(ROOT / "validation/repository_triage_20261017/memory_guard.py"),
                               "--label", "physics", "--cwd", str(ROOT), "--out", str(target / "resources"),
                               "--wall-seconds", str(plan["protocol"]["wall_seconds"]), "--",
                               str(args.isaac_python.resolve()), str(ROOT / "scripts/model_rollouts.py"), "_worker",
                               "--plan", str(args.plan), "--attempt", attempt["attempt_id"]]
                    guard = subprocess.Popen(command, cwd=ROOT, env=simulator_environment(),
                                             stdout=glog, stderr=subprocess.STDOUT)
                    running["processes"] += [process_identity(broker.pid), process_identity(guard.pid)]
                    atomic_json(previous, running)
                    queue_note(plan, directory, "executing", attempt_id=attempt["attempt_id"])
                    next_resource = 0
                    while guard.poll() is None:
                        if broker.poll() not in (None, 0) or (target / "controller/fatal.json").exists():
                            try:
                                guard.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                stop_process(guard)
                            break
                        if time.monotonic() >= next_resource:
                            snapshot = resources(plan["protocol"]["gpu"], directory)
                            atomic_json(target / "resources_live.json", snapshot)
                            if (snapshot["host_available_bytes"] < 3 * GIB or snapshot["disk_free_bytes"] < 5 * GIB
                                    or snapshot["gpu_free_bytes"] < 512 * 1024 ** 2):
                                error = "Host memory, GPU memory or disk reserve reached"
                                stop_process(guard)
                                break
                            next_resource = time.monotonic() + 5
                        time.sleep(.25)
                    stop_process(guard)
                    stop_process(broker)
                result = finalize(plan, attempt, target, guard.returncode, error)
                launched += 1
                summary = report(plan, directory, verify=False)
                print(json.dumps({"attempt": attempt["attempt_id"], "status": result["status"],
                                  "native_scores": result["native_scores"], "scored": summary["scored_episodes"],
                                  "cli_invocations": summary["cli_invocations"], "usage": summary["usage"]}), flush=True)
                if result["status"] == "infra_error":
                    check_inference_stop(plan, directory, attempt, result)
                    queue_note(plan, directory, "quarantined", attempt_id=attempt["attempt_id"], reason=result["reason"])
            except BaseException as exc:
                stop_process(guard)
                stop_process(broker)
                current = json.loads(previous.read_text())
                if current["status"] == "running":
                    finalize(plan, attempt, target, guard.returncode if guard else None,
                             f"Supervisor interrupted/failed: {type(exc).__name__}: {exc}")
                    report(plan, directory, verify=False)
                raise
            finally:
                stop_process(guard)
                stop_process(broker)
        result = report(plan, directory)
        queue_note(plan, directory, "completed" if result.get("all217_scored") else "selected_complete",
                   scored_episodes=result.get("scored_episodes"),
                   infrastructure_slots_retained=True)
        return report(plan, directory)


def main(argv=None):
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Signal{signum}; saving existing artifacts and cleaning owned children")

    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--effort", choices=("low", "medium"), default="medium")
    p.add_argument("--budget-debits-from", nargs="*", type=Path, default=[],
                   help="Retain consumed CLI budgets from unscored setup failures; never import their results")
    for name in ("doctor", "run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--plan", required=True, type=Path)
        if name == "run":
            p.add_argument("--isaac-python", type=Path, default=ROOT / ".runtime/isaacsim-python")
            p.add_argument("--tasks", nargs="*", type=int)
            p.add_argument("--max-episodes", type=int, default=0)
            p.add_argument("--resource-poll-seconds", type=float, default=30,
                           help="Wait for startup resources without a model call; interval must be positive")
    args = parser.parse_args(argv)
    if args.command == "plan":
        plan_pilot(args.out, args.budget_debits_from, effort=args.effort)
    elif args.command == "run":
        if args.max_episodes < 0:
            parser.error("max-episodes must be nonnegative")
        if not math.isfinite(args.resource_poll_seconds) or args.resource_poll_seconds <= 0:
            parser.error("resource-poll-seconds must be finite and positive")
        run(args)
    elif args.command == "doctor":
        print(json.dumps(preflight(validate_plan(read_plan(args.plan))), indent=2))
    else:
        result = report(validate_plan(read_plan(args.plan)), args.plan.parent)
        print(json.dumps({k: v for k, v in result.items() if k not in ("rows", "protocol")}, indent=2))


if __name__ == "__main__":
    main()
