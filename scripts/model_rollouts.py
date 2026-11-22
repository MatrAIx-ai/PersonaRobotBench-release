#!/usr/bin/env python3
"""Plan, resume and report fixed-denominator model skill-planning rollouts.

The supervisor and HTTP broker run in ordinary Python. Each episode gets a fresh
Isaac process with no model credentials, under an RSS/host-memory/wall-time guard.
Nothing calls a paid API until the explicit ``run`` command.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GIB = 1024 ** 3


class ResourceAdmissionError(RuntimeError):
    """A read-only preflight deferred an unclaimed trial; no broker was started."""

    def __init__(self, admission):
        self.admission = admission
        super().__init__(admission["reason"])


@contextmanager
def supervisor_signals():
    """Convert normal termination into unwinding of owned-process finally blocks."""
    stopping = False

    def interrupted(signum, _frame):
        nonlocal stopping
        if stopping:
            return  # A second signal must not interrupt owned-child cleanup.
        stopping = True
        raise KeyboardInterrupt(f"Supervisor received {signal.Signals(signum).name}")

    previous = {kind: signal.signal(kind, interrupted) for kind in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        for kind, handler in previous.items():
            signal.signal(kind, handler)


def resource_snapshot(gpu, directory):
    """Inspect local capacity without loading Isaac or contacting a model provider."""
    available = next(int(line.split()[1]) * 1024
                     for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    probe = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10, check=False)
    rows = probe.stdout.strip().splitlines()
    if probe.returncode or len(rows) != 1:
        raise RuntimeError("Unable to read free memory for the selected GPU")
    gpu_free = int(rows[0].strip()) * 1024 ** 2
    if min(available, gpu_free) < 0:
        raise ValueError("Invalid local memory reading")
    return {"host_available_bytes": available, "gpu_free_bytes": gpu_free,
            "disk_free_bytes": shutil.disk_usage(directory).free}


def resource_admission(args, gpu, directory):
    """Return capacity evidence or explicitly defer before claiming/spending a slot."""
    limits = {"host_available_bytes": getattr(args, "minimum_host_available_gib", 6) * GIB,
              "gpu_free_bytes": getattr(args, "minimum_gpu_free_gib", 3) * GIB,
              "disk_free_bytes": getattr(args, "minimum_disk_free_gib", 10) * GIB}
    if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
           for value in limits.values()):
        raise ValueError("Resource admission thresholds must be finite positive GiB values")
    record = {"limits_bytes": limits, "resources": None, "admitted": False,
              "checked_at": datetime.now(timezone.utc).isoformat(),
              "model_calls_started": 0}
    try:
        record["resources"] = resource_snapshot(gpu, directory)
    except (OSError, ValueError, RuntimeError, StopIteration, subprocess.SubprocessError) as exc:
        record["reason"] = f"Resource admission deferred: {type(exc).__name__}: {exc}"
        raise ResourceAdmissionError(record) from exc
    short = [name for name, limit in limits.items() if record["resources"][name] < limit]
    if short:
        record["reason"] = "Resource admission deferred: insufficient " + ", ".join(short)
        raise ResourceAdmissionError(record)
    record.update(admitted=True, reason="Resource admission passed")
    return record


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".publish-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False,
                      default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_files():
    """Bind code, specs, native criteria and authored scenes, including uncommitted edits."""
    paths = set()
    for folder in ("persona_robot_bench", "scripts", "tasks"):
        for path in (ROOT / folder).rglob("*"):
            if (path.is_file() and path.suffix in (".py", ".json", ".usda", ".kit", ".sh")
                    and not any(part in ("__pycache__", "records", "previews", "assets", "runs")
                                for part in path.relative_to(ROOT).parts)):
                paths.add(path)
    paths.add(ROOT / "validation/repository_triage_20261017/memory_guard.py")
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)}


def verify_source(plan):
    from persona_robot_bench.model_evaluation import plan_fingerprint
    if plan.get("plan_id") != plan_fingerprint(plan):
        raise ValueError("Plan fingerprint mismatch")
    current = source_files()
    if current != plan["source"]["files"]:
        changed = sorted(k for k in set(current) | set(plan["source"]["files"])
                         if current.get(k) != plan["source"]["files"].get(k))
        raise ValueError("Source changed after planning: " + ", ".join(changed[:8]))


def read_plan(path):
    plan = json.loads(Path(path).read_text())
    from persona_robot_bench.model_evaluation import plan_fingerprint
    if plan.get("plan_id") != plan_fingerprint(plan):
        raise ValueError("Plan fingerprint mismatch")
    return plan


def parse_seeds(text):
    values = []
    for part in text.split(","):
        first, separator, last = part.strip().partition("-")
        start, end = int(first), int(last) if separator else int(first)
        if start < 0 or end < start:
            raise ValueError("Seeds must be nonnegative, ascending ranges")
        values.extend(range(start, end + 1))
    if not values or len(values) != len(set(values)):
        raise ValueError("Seeds must be nonempty and unique")
    return values


def create_plan(args):
    if os.environ.get("PRB_TRIAL_TASKS") or os.environ.get("PRB_SPEC_DIR"):
        raise ValueError("Unset screening overrides before freezing release tasks")
    from persona_robot_bench.model_providers import PROFILES
    from persona_robot_bench.model_evaluation import plan_fingerprint
    from persona_robot_bench.registry import all_tasks
    from scripts.task_registry import ALL_TASKS
    seeds = parse_seeds(args.seeds)
    if len(seeds) != 10:
        raise ValueError("This comparison protocol requires exactly 10 seeds per persona")
    from persona_robot_bench.protocol import SPLITS
    if not all(seed in SPLITS["train"] for seed in seeds):
        raise ValueError("Use train/development seeds; this runner does not release held-out test rollouts")
    catalog = {n: folder for n, _, folder in ALL_TASKS}
    registered = {entry.number: entry for entry in all_tasks()}
    tasks = []
    if set(catalog) != set(range(1, 101)):
        raise ValueError("Release scene catalog must contain exactly tasks 1–100")
    for number, folder in sorted(catalog.items()):
        entry = registered.get(number)
        if entry is None or entry.folder != folder:
            raise ValueError(f"Task{number} runtime package does not match release catalog")
        personas = json.loads((entry.root / "config/personas.json").read_text())
        if not isinstance(personas, dict) or not personas:
            raise ValueError(f"Task{number} has no authored personas")
        tasks.append({"task_id": number, "key": entry.key, "folder": folder,
                      "layout_id": entry.layout_seed, "personas": sorted(personas)})
    models = [{"alias": alias, **PROFILES[alias]} for alias in args.models]
    if len(set(args.models)) != len(args.models):
        raise ValueError("Choose each model only once")
    attempts = []
    for model in models:
        for task in tasks:
            for persona in task["personas"]:
                if not persona.isalnum():
                    raise ValueError("Persona IDs must be alphanumeric")
                for seed in seeds:
                    attempts.append({"attempt_id": f"{model['alias']}_task{task['task_id']:03d}_{persona}_s{seed:04d}",
                                     "model_alias": model["alias"], "model": model["model"],
                                     "task_id": task["task_id"], "task_key": task["key"],
                                     "task_folder": task["folder"], "persona": persona, "seed": seed})
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                            capture_output=True, check=True).stdout.strip()
    plan = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
            "source": {"git_commit": commit, "files": source_files()},
            "protocol": {"name": "privileged_assisted_skill_planning", "privileged": True,
                         "conditioning": "structured", "split": "train", "seeds": seeds,
                         "trials_per_persona": 10, "effort": args.effort,
                         "max_requests": args.max_requests, "max_actions": args.max_actions,
                         "max_output_tokens": args.max_output_tokens,
                         "api_timeout_s": args.api_timeout_s, "api_max_attempts": args.api_max_attempts,
                         "controller_timeout_s": 900, "wall_seconds": args.wall_seconds,
                         "gpu": args.gpu, "cpu_threads": 4,
                         "experience": "scripts/model_physics_minimal.kit",
                         "aggregation": "mean_task(mean_persona(successes/10))",
                         "success": "physics && !evaluation_fixture && personalized_success && process_valid && process_preference_success!=false && faithful && !timeout && !controller_error",
                         "http_retries": "429/5xx transport retries only; never resample a completed episode",
                         "observation": "structured simulator state and explicit privileged reference goals; no RGB",
                         "visual_review": "not performed by this automated metric"},
            "models": models, "tasks": tasks, "attempts": attempts}
    plan["plan_id"] = plan_fingerprint(plan)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "plan.json"
    if path.exists():
        raise FileExistsError("Plan exists; use run/report with that plan, or choose a new output directory")
    atomic_json(path, plan)
    print(f"Plan: {path.resolve()} — {len(tasks)} tasks, "
          f"{sum(len(t['personas']) for t in tasks)} personas, {len(attempts)} episodes")
    return plan


def doctor(plan, *, require_credentials=False):
    verify_source(plan)
    # These are screening overrides and would silently change the frozen source.
    if os.environ.get("PRB_TRIAL_TASKS") or os.environ.get("PRB_SPEC_DIR"):
        raise ValueError("Unset PRB_TRIAL_TASKS and PRB_SPEC_DIR for a release comparison")
    from persona_robot_bench import load_task
    issues = []
    for task_row in plan["tasks"]:
        try:
            task = load_task(task_row["key"])
            if task.entry.folder != task_row["folder"] or task.persona_ids() != task_row["personas"]:
                raise ValueError("Task identity or persona set changed")
            from persona_robot_bench.task_api import scene_path
            if not scene_path(task.entry, task.config).is_file():
                raise ValueError("Authored robot scene is missing")
            for persona in task.persona_ids():
                task.reference_state(persona)
            from persona_robot_bench.external_controller import FileSkillController
            with tempfile.TemporaryDirectory() as temporary:
                controller = FileSkillController(task, task.persona_ids()[0], temporary, "preflight",
                                                 model=plan["models"][0]["model"],
                                                 reasoning_effort=plan["protocol"]["effort"], privileged=True)
                if not (set(controller.allowed_skills) - {"done", "finish_if_success"}):
                    raise ValueError("No executable model skills")
        except Exception as exc:
            issues.append({"task_id": task_row["task_id"], "error": f"{type(exc).__name__}: {exc}"})
    credentials = {m["alias"]: bool(os.environ.get(m["api_key_env"])) for m in plan["models"]}
    result = {"source_verified": True, "task_count": len(plan["tasks"]),
              "task_load_errors": issues, "credentials_present": credentials,
              "paid_api_called": False, "physics_started": False}
    print(json.dumps(result, indent=2))
    if issues or (require_credentials and not all(credentials.values())):
        raise ValueError("Preflight failed; fix task loading or configure the named API key environments")
    return result


def simulator_environment():
    """The API broker alone receives credentials; Isaac inherits only non-secret settings."""
    environment = {k: v for k, v in os.environ.items()
                   if not any(part in k.upper() for part in ("API_KEY", "TOKEN", "PASSWORD", "SECRET"))}
    environment.pop("PYTHONPATH", None)
    environment.pop("PYTHONHOME", None)
    environment.pop("PRB_TRIAL_TASKS", None)
    environment.pop("PRB_SPEC_DIR", None)
    environment.update(OMNI_KIT_ACCEPT_EULA="YES", PYTHONUNBUFFERED="1", MALLOC_ARENA_MAX="2",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return environment


def binding(plan, attempt):
    return {"plan_id": plan["plan_id"], **attempt}


def process_identity(pid):
    """Linux start ticks distinguish a recorded child from a recycled PID."""
    try:
        raw = (Path("/proc") / str(pid) / "stat").read_text()
        return {"pid": pid, "start_ticks": raw.rsplit(")", 1)[1].split()[19]}
    except (OSError, IndexError):
        return None


def recover(args):
    """Preserve an interrupted slot after confirming its process owners have exited."""
    import fcntl
    plan = read_plan(args.plan)
    attempt = next((a for a in plan["attempts"] if a["attempt_id"] == args.attempt), None)
    if attempt is None:
        raise ValueError("Unknown planned attempt")
    directory = args.plan.resolve().parent
    target = directory / args.attempt
    with (directory / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = json.loads((target / "status.json").read_text())
        if status.get("plan_id") != plan["plan_id"] or status.get("status") != "running":
            raise ValueError("Only this plan's interrupted running slot can be recovered")
        if time.time() - status.get("started_unix", time.time()) < 30:
            raise ValueError("Allow startup receipts to settle before recovery")
        for identity in status.get("processes", []):
            if identity and process_identity(identity["pid"]) == identity:
                raise ValueError(f"Recorded process {identity['pid']} is still alive; investigate before recovery")
        resource_path = target / "resources/physics.resources.json"
        resources = json.loads(resource_path.read_text()) if resource_path.exists() else {}
        # The guard's child may have been orphaned after its supervisor exited.
        if resources.get("pid") and process_identity(resources["pid"]):
            raise ValueError("A resource receipt's simulator PID is still alive; inspect it before recovery")
        exchange = target / "controller"
        exchange.mkdir(exist_ok=True)
        with (exchange / ".model-broker.lock").open("a") as broker_lock:
            fcntl.flock(broker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            atomic_json(target / "recovery.json", {"previous_status": status,
                        "recovered_at": datetime.now(timezone.utc).isoformat(),
                        "note": "Recorded owners exited and broker lock was released; original artifacts retained"})
            returncode = (resources.get("returncode", 75)
                          if resources.get("status") == "finished" and not resources.get("stop_reason") else 75)
            result = finalize_attempt(plan, attempt, target, returncode)
            print(json.dumps({"attempt_id": args.attempt, "status": result["status"]}))


def worker(args):
    """Write raw measured output; the credential-owning supervisor decides whether it is scored."""
    plan = read_plan(args.plan)
    verify_source(plan)
    attempt = next(a for a in plan["attempts"] if a["attempt_id"] == args.attempt)
    protocol = plan["protocol"]
    directory = args.plan.parent / attempt["attempt_id"]
    app = env = None
    try:
        sys.argv = sys.argv[:1]
        from isaacsim import SimulationApp
        from persona_robot_bench.sim.rollout import simulation_app_config, open_task
        from persona_robot_bench.sim.startup import preacquire_core_interfaces
        preacquire_core_interfaces()
        app = SimulationApp(simulation_app_config(True, "", protocol["gpu"], protocol["cpu_threads"]),
                            experience=str(ROOT / protocol["experience"]))
        import carb
        from persona_robot_bench import load_task
        from persona_robot_bench.env import PersonaEnv
        from persona_robot_bench.external_controller import FileSkillController, run_external_episode
        from isaacsim.core.version import get_version
        settings = carb.settings.get_settings()

        def render():
            previous = settings.get_as_bool("/app/player/playSimulations")
            try:
                settings.set_bool("/app/player/playSimulations", False)
                app.update()
            finally:
                settings.set_bool("/app/player/playSimulations", previous)

        task = load_task(attempt["task_key"])
        scene, backend, _ = open_task(app, task, render, cameras=None)
        env = PersonaEnv(task, backend, track="skill", cameras=None)
        backend.adapter.reset(attempt["persona"])
        controller = FileSkillController(task, attempt["persona"], directory / "controller", attempt["attempt_id"],
                                         model=attempt["model"], reasoning_effort=protocol["effort"],
                                         max_requests=protocol["max_requests"],
                                         timeout_s=protocol["controller_timeout_s"], privileged=protocol["privileged"])
        episode = run_external_episode(env, controller, attempt["persona"], attempt["seed"],
                                       protocol["conditioning"], protocol["split"], "external",
                                       max_actions=protocol["max_actions"])
        episode.meta.update(model_benchmark=binding(plan, attempt),
                            runtime_identity={"isaac_sim_version": str(get_version()), "python": sys.version,
                                              "physics_device": "cpu"},
                            scene=scene.relative_to(ROOT).as_posix())
        result = dict(episode.outcome, model_benchmark=binding(plan, attempt),
                      runtime_identity=episode.meta["runtime_identity"])
        episode.outcome = result
        episode.save(directory / "episode.npz")
        atomic_json(directory / "result.json", result)
        atomic_json(directory / "worker.json", {"status": "completed", "controller_error": controller.error,
                                                "termination": controller.termination})
        return 0
    except BaseException as exc:
        atomic_json(directory / "worker.json", {"status": "infra_error", "error_type": type(exc).__name__,
                                                "error": str(exc)[:1000]})
        if env is not None and hasattr(env, "recorder"):
            try:
                env.recorder.finish().save(directory / "partial_episode.npz")
            except BaseException:
                pass
        raise
    finally:
        if app is not None:
            app.close()


def stop_process(process):
    if process is not None and process.poll() is None:
        # The memory guard owns its worker group and cleans it when SIGINT arrives.
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def finalize_attempt(plan, attempt, directory, returncode, supervisor_error=None):
    """Transport failures remain unscored; real malformed/refused model policies fail their slot."""
    directory = Path(directory)
    evidence_errors = []

    def read_record(path):
        try:
            value = json.loads(path.read_text())
            if not isinstance(value, dict):
                raise ValueError("Expected a JSON object")
            return value
        except (OSError, ValueError) as exc:
            evidence_errors.append({"path": path.relative_to(directory).as_posix(),
                                    "error": f"{type(exc).__name__}: {exc}"[:1000]})
            return {}

    # A resource interruption is established independently of optional native
    # results. Preserve it even when the same trial also has a policy error.
    guard_path = directory / "resources/physics.resources.json"
    guard = read_record(guard_path) if guard_path.exists() else {}
    guard_record = {"receipt": "resources/physics.resources.json" if guard_path.exists() else None,
                    "guard_returncode": returncode, "native_returncode": guard.get("returncode"),
                    "stop_reason": guard.get("stop_reason"), "status": guard.get("status")}
    for key in ("max_rss_bytes", "min_host_available_bytes_limit", "wall_time_limit_s",
                "peak_rss_bytes", "min_host_available_bytes", "wall_time_s", "interrupted_signal"):
        if key in guard:
            guard_record[key] = guard[key]
    managed_run = (directory / "resources_before.json").exists()
    guard_incomplete = ((managed_run and not guard_path.exists())
                        or (guard_path.exists() and (guard.get("status") != "finished"
                            or type(guard.get("returncode")) is not int)))
    result_path, worker_path = directory / "result.json", directory / "worker.json"
    worker_record = read_record(worker_path) if worker_path.exists() else {}
    if worker_record.get("controller_error") is not None and not isinstance(worker_record["controller_error"], str):
        evidence_errors.append({"path": "worker.json", "error": "controller_error must be a string or null"})
    receipts = [read_record(p) for p in directory.rglob("*.receipt.json")]
    errors = [read_record(p) for p in directory.rglob("*.broker-error.json")]
    status = "completed"
    reason = None
    if guard_record["stop_reason"]:
        status, reason = "infra_error", "Resource guard stopped: " + str(guard_record["stop_reason"])
    elif returncode != 0 or (guard and guard.get("returncode") != 0):
        status, reason = "infra_error", "Simulator/guard did not complete"
    elif supervisor_error:
        status, reason = "infra_error", supervisor_error
    elif guard_incomplete or evidence_errors:
        status, reason = "infra_error", "Missing or malformed execution evidence"
    elif worker_record.get("status") != "completed":
        status, reason = "infra_error", "Simulator worker did not complete"
    elif not result_path.exists() or not (directory / "episode.npz").is_file() or not receipts:
        status, reason = "infra_error", "Missing native result, raw episode or model API receipts"
    elif worker_record.get("termination") == "execution_error":
        status, reason = "infra_error", "Unexpected skill execution exception"
    elif any(e.get("kind", "infrastructure") != "policy" for e in errors):
        status, reason = "infra_error", "API transport, credential, quota or broker failure"
    elif errors:
        status, reason = "policy_error", "Model returned an invalid or refused policy"
    elif worker_record.get("controller_error") and "request limit" not in worker_record["controller_error"]:
        status, reason = "policy_error", worker_record["controller_error"]
    scores = None
    if status in ("completed", "policy_error"):
        result = read_record(result_path)
        try:
            native_scores = {"physics": result.get("physics") is True,
                             "evaluation_fixture": result.get("evaluation_fixture", False),
                             "personalized_success": result["outcome"]["personalized_success"],
                             "process_valid": result["process"].get("validity", False),
                             "faithful": result["execution"]["faithful"], "timeout": result["timeout"]}
        except (KeyError, TypeError, AttributeError) as exc:
            evidence_errors.append({"path": "result.json", "error": f"Malformed native result: {exc}"[:1000]})
        if evidence_errors:
            status, reason = "infra_error", "Missing or malformed native result"
        elif status == "completed":
            scores = native_scores
    # A broker evidence receipt means an HTTP response, not the broker's claimed model label.
    api_calls = 0
    for receipt in receipts:
        attempts = receipt.get("attempts", [])
        if not isinstance(attempts, list) or any(not isinstance(row, dict) for row in attempts):
            evidence_errors.append({"path": "*.receipt.json", "error": "Malformed API attempt list"})
            continue
        api_calls += any(type(row.get("http_status")) is int and 200 <= row["http_status"] < 300
                         for row in attempts)
    if evidence_errors and status != "infra_error":
        status, reason, scores = "infra_error", "Missing or malformed execution evidence", None
    if status == "policy_error" and not api_calls:
        status, reason = "infra_error", "Policy error has no preserved API response evidence"
    artifacts = {p.relative_to(directory).as_posix(): digest(p) for p in sorted(directory.rglob("*"))
                 if p.is_file() and p != directory / "status.json"}
    record = {**binding(plan, attempt), "status": status, "reason": reason, "scores": scores,
              "model_api_calls": api_calls, "artifacts": artifacts, "returncode": returncode,
              "resource_guard": guard_record, "supervisor_error": supervisor_error,
              "evidence_errors": evidence_errors,
              "finished_at": datetime.now(timezone.utc).isoformat()}
    atomic_json(directory / "status.json", record)
    return record


def run(args):
    with supervisor_signals():
        return run_supervised(args)


def run_supervised(args):
    import fcntl
    plan = read_plan(args.plan)
    doctor(plan, require_credentials=False)
    from persona_robot_bench.model_evaluation import build_report, write_report
    selected = [a for a in plan["attempts"]
                if (not args.models or a["model_alias"] in args.models)
                and (not args.tasks or a["task_id"] in args.tasks)]
    if not selected:
        raise ValueError("No planned episodes match the selection")
    active_aliases = {a["model_alias"] for a in selected}
    missing = sorted({m["api_key_env"] for m in plan["models"]
                      if m["alias"] in active_aliases and not os.environ.get(m["api_key_env"], "").strip()})
    if missing:
        raise ValueError("Configure API credentials for selected models: " + ", ".join(missing))
    args.plan = args.plan.resolve()
    if not args.isaac_python.is_file() or not os.access(args.isaac_python, os.X_OK):
        raise ValueError("--isaac-python must be the executable Isaac Sim python.sh launcher")
    directory = args.plan.parent
    with (directory / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Verify a resumed cohort once, not quadratically after every episode.
        # `report` can independently recheck the full evidence at any time.
        build_report(plan, directory)
        gpu_lock_path = Path(tempfile.gettempdir()) / f"prb-model-gpu-{os.getuid()}-{plan['protocol']['gpu']}.lock"
        with gpu_lock_path.open("a") as gpu_lock:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            launched = 0
            for attempt in selected:
                target = directory / attempt["attempt_id"]
                previous = target / "status.json"
                archive = None
                if previous.exists():
                    row = json.loads(previous.read_text())
                    if row.get("status") in ("completed", "policy_error"):
                        continue
                    if row.get("status") == "infra_error" and args.retry_infra_errors:
                        if row.get("plan_id") != plan["plan_id"]:
                            raise ValueError("Cannot retry a slot from another frozen plan")
                        archive = directory / "infra_attempts" / attempt["attempt_id"] / uuid.uuid4().hex
                    else:
                        raise ValueError(f"{attempt['attempt_id']} is interrupted/unscored. Investigate before explicitly retrying an infra_error; running slots require orphan-process cleanup first.")
                if archive is None and target.exists() and any(target.iterdir()):
                    raise ValueError(f"Interrupted episode {target}; no automatic resampling")
                if args.max_episodes and launched >= args.max_episodes:
                    break
                verify_source(plan)
                try:
                    admission = resource_admission(args, plan["protocol"]["gpu"], directory)
                except ResourceAdmissionError as exc:
                    atomic_json(directory / "run_status.json", {
                        "plan_id": plan["plan_id"], "state": "waiting_resources",
                        "attempt_id": attempt["attempt_id"], "trial_claimed": False,
                        "admission": exc.admission,
                        "reason": "Admission deferred; no attempt created, archived, or model call started"})
                    raise
                if archive is not None:
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(target), str(archive))
                target.mkdir(parents=True, exist_ok=True)
                atomic_json(target / "resources_before.json", admission)
                running = {**binding(plan, attempt), "status": "running", "started_unix": time.time(),
                           "processes": [process_identity(os.getpid())]}
                atomic_json(previous, running)
                broker = guard = None
                record = None
                try:
                    with (target / "broker.log").open("w") as log:
                        broker = subprocess.Popen([sys.executable, str(ROOT / "scripts/model_broker.py"),
                            "--exchange", str(target / "controller"), "--profile", attempt["model_alias"],
                            "--timeout-s", str(plan["protocol"]["api_timeout_s"]),
                            "--max-attempts", str(plan["protocol"]["api_max_attempts"]),
                            "--max-output-tokens", str(plan["protocol"]["max_output_tokens"]),
                            "--idle-timeout-s", str(plan["protocol"]["wall_seconds"])],
                            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                        command = [sys.executable, str(ROOT / "validation/repository_triage_20261017/memory_guard.py"),
                                   "--label", "physics", "--cwd", str(ROOT), "--out", str(target / "resources"),
                                   "--wall-seconds", str(plan["protocol"]["wall_seconds"]), "--",
                                   str(args.isaac_python.resolve()), str(Path(__file__).resolve()), "_worker",
                                   "--plan", str(args.plan), "--attempt", attempt["attempt_id"]]
                        with (target / "guard.log").open("w") as guard_log:
                            guard = subprocess.Popen(command, cwd=ROOT, env=simulator_environment(),
                                                     stdout=guard_log, stderr=subprocess.STDOUT)
                            running["processes"] += [process_identity(broker.pid), process_identity(guard.pid)]
                            atomic_json(previous, running)
                            while guard.poll() is None:
                                if broker.poll() is not None:
                                    # Error RPCs let the simulator retain its actual
                                    # physical prefix and finish independent scoring.
                                    try:
                                        guard.wait(timeout=15)
                                    except subprocess.TimeoutExpired:
                                        stop_process(guard)
                                    break
                                time.sleep(.2)
                        stop_process(broker)
                    record = finalize_attempt(plan, attempt, target, guard.returncode)
                    launched += 1
                    atomic_json(directory / "progress.json", {
                        "plan_id": plan["plan_id"], "latest_attempt": attempt["attempt_id"],
                        "latest_status": record["status"], "launched_this_invocation": launched,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                        "note": "Progress only; use report to verify evidence and compute fixed-denominator rates"})
                    print(f"{attempt['attempt_id']}: {record['status']}", flush=True)
                    if record["status"] == "infra_error":
                        write_report(build_report(plan, directory), directory / "report")
                        raise RuntimeError(record["reason"])
                except BaseException as exc:
                    stop_process(guard)
                    stop_process(broker)
                    if record is None:
                        finalize_attempt(plan, attempt, target, guard.returncode if guard else None,
                                         f"Supervisor interrupted: {type(exc).__name__}: {exc}")
                    raise
                finally:
                    stop_process(guard)
                    stop_process(broker)
    write_report(build_report(plan, directory), directory / "report")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="Freeze all 100 tasks, personas, model configurations and source hashes; offline")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", nargs="+", choices=("gemini4", "opus5.5", "fable5.1"),
                   default=["gemini4", "opus5.5", "fable5.1"])
    p.add_argument("--seeds", default="100-109")
    p.add_argument("--effort", choices=("low", "medium", "high"), default="high")
    p.add_argument("--max-requests", type=int, default=10)
    p.add_argument("--max-actions", type=int, default=64)
    p.add_argument("--max-output-tokens", type=int, default=32768)
    p.add_argument("--api-timeout-s", type=float, default=180)
    p.add_argument("--api-max-attempts", type=int, default=3)
    p.add_argument("--wall-seconds", type=int, default=7200)
    p.add_argument("--gpu", type=int, default=0)
    p = sub.add_parser("doctor", help="Offline task/source checks; does not require keys")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--require-credentials", action="store_true")
    p = sub.add_parser("run", help="Make paid model calls and run serialized real Isaac episodes")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--isaac-python", type=Path, required=True)
    p.add_argument("--models", nargs="*", choices=("gemini4", "opus5.5", "fable5.1"))
    p.add_argument("--tasks", nargs="*", type=int)
    p.add_argument("--max-episodes", type=int, default=0, help="0=all pending selected slots; useful for a smoke cohort")
    p.add_argument("--retry-infra-errors", action="store_true",
                   help="Explicitly archive and retry unscored infrastructure failures; completed policy failures are never retried")
    p.add_argument("--minimum-host-available-gib", type=float, default=6,
                   help="Read-only prelaunch admission; default6GiB, native runtime reserve remains3GiB")
    p.add_argument("--minimum-gpu-free-gib", type=float, default=3)
    p.add_argument("--minimum-disk-free-gib", type=float, default=10)
    p = sub.add_parser("report", help="Rebuild JSON/CSV/Markdown from verified episode evidence")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p = sub.add_parser("recover", help="Retain and classify an interrupted slot after its owners have exited; no API calls")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--attempt", required=True)
    p = sub.add_parser("_worker", help=argparse.SUPPRESS)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--attempt", required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        if (min(args.max_requests, args.max_actions, args.api_max_attempts,
                args.wall_seconds) < 1 or args.api_max_attempts > 3 or args.gpu < 0
                or not 128 <= args.max_output_tokens <= 65536
                or not math.isfinite(args.api_timeout_s) or args.api_timeout_s <= 0
                or args.api_timeout_s + 90 >= 900):
            parser.error("Positive budgets required; tokens128..65536 and total API timeout must fit the 900s RPC deadline")
        create_plan(args)
    elif args.command == "doctor":
        doctor(read_plan(args.plan), require_credentials=args.require_credentials)
    elif args.command == "run":
        if args.max_episodes < 0 or any(not math.isfinite(value) or value <= 0 for value in
                (args.minimum_host_available_gib, args.minimum_gpu_free_gib, args.minimum_disk_free_gib)):
            parser.error("--max-episodes must be nonnegative; admission thresholds must be finite and positive")
        try:
            run(args)
        except ResourceAdmissionError as exc:
            print(json.dumps({"status": "deferred", "trial_claimed": False,
                              "model_calls_started": 0, "admission": exc.admission}), flush=True)
            return 75
    elif args.command == "report":
        from persona_robot_bench.model_evaluation import build_report, write_report
        plan = read_plan(args.plan)
        paths = write_report(build_report(plan, args.plan.parent), args.out or args.plan.parent / "report")
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
    elif args.command == "recover":
        recover(args)
    else:
        return worker(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
