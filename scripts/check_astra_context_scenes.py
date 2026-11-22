#!/usr/bin/env python3
"""One real Astra decision and at most one native skill per refreshed scene.

Run with ordinary Python; only ``_worker`` uses Isaac's Python. This diagnostic
never imports scores into a benchmark cohort and never retries a model call.
Fresh RGB previews are rendered separately. This worker uses a physics-only
experience and the existing Astra broker receives structured privileged state.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TASKS = (14, 25, 30, 33, 34, 51, 89)
GIB = 1024 ** 3
SCHEMA = "personarobotbench.astra_context_smoke/1"


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    def convert(item):
        if isinstance(item, Path):
            return str(item)
        if hasattr(item, "tolist"):
            return item.tolist()
        raise TypeError(type(item).__name__)
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=convert) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def phase(out, name, **details):
    write(Path(out) / "phase.json", {"phase": name, "at": now(), **details})


def resources(gpu, out):
    import shutil
    available = next(int(line.split()[1]) * 1024
                     for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    result = subprocess.run(["nvidia-smi", f"--id={gpu}",
        "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5, check=True)
    return {"host_available_bytes": available,
            "gpu_free_bytes": int(result.stdout.strip()) * 1024 ** 2,
            "disk_free_bytes": shutil.disk_usage(out).free}


def stop(process):
    if process is None or process.poll() is not None:
        return
    try:
        # The guard owns its SDK process group; interruption executes its cleanup.
        process.send_signal(signal.SIGINT)
        process.wait(timeout=8)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def source_manifest():
    from scripts.model_rollouts import source_files
    return {"git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "root": str(ROOT), "files": source_files()}


def verify_manifest(path):
    from scripts.model_rollouts import source_files
    manifest = read(path)
    if manifest["root"] != str(ROOT) or manifest["files"] != source_files():
        raise RuntimeError("Authored source/scenes changed after smoke manifest creation")
    return manifest


def worker(args):
    """Real PhysX worker, with ordinary task reset and the original evaluator."""
    out = args.out.resolve()
    manifest = verify_manifest(args.manifest)
    value = {"schema": SCHEMA, "task": args.task, "persona": args.persona,
             "source_manifest_sha256": sha(args.manifest), "source_root": str(ROOT),
             "status": "starting", "started_at": now(), "model_input": "structured_privileged_state",
             "rgb_supplied_to_model": False, "selected_action_physics_steps": 0,
             "native_step_completed": False, "task_success": None,
             "scope": "One-call one-skill runtime smoke; not a complete rollout or success rate"}
    app = env = controller = None
    exit_code = 1
    phase(out, "sdk_startup")
    try:
        sys.argv = sys.argv[:1]
        from isaacsim import SimulationApp
        from persona_robot_bench.sim.startup import preacquire_core_interfaces
        from persona_robot_bench.sim.rollout import simulation_app_config, open_task
        preacquire_core_interfaces()
        config = simulation_app_config(True, "", args.gpu, 2)
        app = SimulationApp(config, experience=str(ROOT / "scripts/model_physics_minimal.kit"))
        import carb
        import omni.usd
        from pxr import Usd, UsdPhysics
        from persona_robot_bench import load_task
        from persona_robot_bench.env import PersonaEnv
        from persona_robot_bench.external_controller import FileSkillController, measured_state, finish_if_success
        from isaacsim.core.version import get_version
        settings = carb.settings.get_settings()

        def render():
            previous = settings.get_as_bool("/app/player/playSimulations")
            try:
                settings.set_bool("/app/player/playSimulations", False)
                app.update()
            finally:
                settings.set_bool("/app/player/playSimulations", previous)

        task = load_task(args.task)
        scene, backend, _ = open_task(app, task, render, home=False, cameras=None)
        relative = scene.relative_to(ROOT).as_posix()
        if manifest["files"].get(relative) != sha(scene):
            raise RuntimeError("Actual native scene is not bound by the source manifest")
        stage = omni.usd.get_context().get_stage()
        context = stage.GetPrimAtPath("/World/TaskContext")
        if not context.IsValid() or not context.IsActive():
            raise RuntimeError("Refreshed /World/TaskContext is absent from the actual native scene")
        context_prims = list(Usd.PrimRange(context))
        if len(context_prims) < 2:
            raise RuntimeError("TaskContext has no authored background children")
        physical = [str(p.GetPath()) for p in context_prims if (
            p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI)
            or p.HasAPI(UsdPhysics.MassAPI) or p.HasAPI(UsdPhysics.ArticulationRootAPI)
            or p.IsA(UsdPhysics.Joint) or p.IsA(UsdPhysics.Scene))]
        if physical:
            raise RuntimeError("TaskContext must remain purely visual; physics schemas detected")
        used_layers = {str(Path(layer.realPath).resolve()): sha(layer.realPath)
                       for layer in stage.GetUsedLayers() if layer.realPath and Path(layer.realPath).is_file()}
        value.update(task_key=task.key, scene=relative, scene_sha256=sha(scene), used_layers=used_layers,
                     task_context_prims=len(context_prims), task_context_physics_prims=physical,
                     physics_device="cpu", isaac_sim_version=str(get_version()))
        env = PersonaEnv(task, backend, track="skill", cameras=None)
        backend.adapter.reset(args.persona)
        observation = env.reset(args.persona, seed=100, conditioning="structured", split="train", policy="external")
        controller = FileSkillController(task, args.persona, out / "controller", "smoke",
            model="gpt-6-astra", reasoning_effort="medium", timeout_s=args.inference_timeout + 20,
            privileged=True, max_requests=1)
        phase(out, "inference", physics_ready=True, scene=relative)
        action = controller.action(observation, measured_state(env), env=env)
        value["selected_action"] = action
        before = backend.steps
        phase(out, "native_action", physics_ready=True, selected_action=action)
        if action["skill"] == "finish_if_success":
            result = finish_if_success(env)
        else:
            _, _, result = env.step(action)
        value.update(selected_action_result=result, selected_action_physics_steps=backend.steps - before,
                     native_action_ok=result.get("status") == "ok" and not env.timeout,
                     native_step_completed=(backend.steps > before and action["skill"] not in ("done", "finish_if_success")))
        controller.observe_result(action, result, measured_state(env))
        controller.termination = "diagnostic_one_action_limit"
        phase(out, "scoring", physics_ready=True)
        # Save the observed prefix even if the unchanged evaluator rejects a partial episode.
        env.recorder.finish().save(out / "partial_episode.npz")
        episode = env.finish()
        controller.finish(episode)
        score = episode.outcome
        value.update(status="completed", physics_steps=backend.steps,
            episode_duration_seconds=episode.duration(), controller_error=controller.error,
            controller_termination=controller.termination, timeout=env.timeout,
            task_success=bool(score.get("outcome", {}).get("personalized_success", False)),
            native_result_scope="Partial one-skill native score; not full rollout completion")
        episode.meta.update(context_smoke=dict(value))
        episode.save(out / "episode.npz")
        write(out / "result.json", episode.outcome)
        exit_code = 0
    except BaseException as error:
        value.update(status="failed", error_type=type(error).__name__, error=str(error)[:3000])
        if env is not None and hasattr(env, "recorder"):
            try:
                env.recorder.finish().save(out / "partial_episode.npz")
            except BaseException as save_error:
                value["partial_save_error"] = f"{type(save_error).__name__}: {save_error}"
    finally:
        value["finished_at"] = now()
        # Kit fast shutdown may exit inside close(); publish actual observations first.
        write(out / "worker.json", value)
        phase(out, value["status"], physics_ready=env is not None)
        if app is not None:
            try:
                # Isaac's fast shutdown can bypass the Python return statement;
                # supply its real worker exit code instead of the SDK default 0.
                app.close(wait_for_replicator=False, skip_cleanup=False, exit_code=exit_code)
            except SystemExit as error:
                if error.code not in (None, 0):
                    value.update(status="failed", close_error=str(error))
                    write(out / "worker.json", value)
                    exit_code = 1
            except BaseException as error:
                value.update(status="failed", close_error=f"{type(error).__name__}: {error}")
                write(out / "worker.json", value)
                exit_code = 1
    return exit_code


def summarize(out, manifest, guard_returncode, stop_reason):
    from scripts.astra_pilot_broker import verify_receipts
    record = read(out / "worker.json") if (out / "worker.json").exists() else {}
    evidence_error = None
    try:
        evidence = verify_receipts(out / "controller", max_calls=1, expected_effort="medium")
    except Exception as error:
        evidence, evidence_error = {}, f"{type(error).__name__}: {error}"
    reply = bool(evidence.get("completed_calls") == 1 and evidence.get("invocations") == 1
                 and not evidence.get("infrastructure_error"))
    inference = reply and not evidence.get("policy_error")
    native = bool(record.get("native_step_completed") and record.get("selected_action_physics_steps", 0) > 0)
    bound = record.get("source_manifest_sha256") == sha(manifest) and record.get("source_root") == str(ROOT)
    artifact_error = None
    artifacts = {}
    try:
        from persona_robot_bench.episode import Episode
        import numpy as np
        for filename in ("episode.npz", "result.json"):
            artifacts[filename] = sha(out / filename)
        episode = Episode.load(out / "episode.npz")
        if episode.meta.get("task") != record.get("task_key") or episode.meta.get("persona") != record.get("persona"):
            raise ValueError("Runtime episode task/persona binding does not match the worker")
        request_files = list((out / "controller").glob("*/requests/*.json"))
        if len(request_files) != 1 or read(request_files[0])["task"]["key"] != record.get("task_key"):
            raise ValueError("Expected one Astra request for this actual task")
        times = np.asarray(episode.time, dtype=float)
        if (episode.meta.get("physics") is not True or episode.meta.get("scope") != "runtime"
                or len(times) < 2 or not np.isfinite(times).all() or times[-1] <= times[0]
                or record.get("physics_steps", 0) <= 0):
            raise ValueError("Episode lacks a genuine runtime physics prefix with measured time advance")
        frozen = read(manifest)["files"]
        scene = (ROOT / record["scene"]).resolve()
        if not scene.is_relative_to(ROOT):
            raise ValueError("Loaded scene is outside the frozen checkout")
        scene_hash = sha(scene)
        if (scene_hash != record.get("scene_sha256")
                or frozen.get(scene.relative_to(ROOT).as_posix()) != scene_hash):
            raise ValueError("Loaded native scene does not match the frozen source manifest")
        layers = record.get("used_layers", {})
        if not layers or layers.get(str(scene)) != scene_hash:
            raise ValueError("Worker did not retain its actual entry scene in the used-layer evidence")
        for filename, loaded_hash in layers.items():
            path = Path(filename).resolve()
            if sha(path) != loaded_hash:
                raise ValueError("A composed USD dependency changed after worker execution")
            if path.is_relative_to(ROOT):
                expected_hash = frozen.get(path.relative_to(ROOT).as_posix())
                # Authored USDs are frozen; downloaded vendor assets are outside
                # source_files() and retain their actual loaded/current hashes.
                if expected_hash is not None and expected_hash != loaded_hash:
                    raise ValueError("A composed USD dependency does not match the frozen source manifest")
        if read(out / "result.json").get("evaluation_fixture") is True:
            raise ValueError("A fixture result cannot establish this runtime smoke")
    except Exception as error:
        artifact_error = f"{type(error).__name__}: {error}"
    guard = read(out / "resources/physics.resources.json") if (out / "resources/physics.resources.json").exists() else {}
    return {"schema": SCHEMA, "genuine_model_reply_received": reply,
            "inference_working": bool(inference), "native_model_action_advanced_physics": native,
            "smoke_passed": bool(inference and native and bound and not artifact_error and record.get("status") == "completed"
                                 and record.get("native_action_ok") is True and not record.get("controller_error")
                                 and not record.get("timeout")
                                 and record.get("controller_termination") == "diagnostic_one_action_limit"
                                 and guard_returncode == 0 and guard.get("status") == "finished"
                                 and guard.get("returncode") == 0 and not stop_reason and not guard.get("stop_reason")),
            "partial_native_task_success": record.get("task_success"),
            "full_rollout_completed": False, "benchmark_success_rate": None,
            "guard_returncode": guard_returncode, "stop_reason": stop_reason,
            "worker": record, "inference_evidence": evidence, "evidence_error": evidence_error,
            "artifacts": artifacts, "artifact_error": artifact_error,
            "resource_receipt": guard, "finished_at": now()}


def run(args):
    # Import the actual broker dependencies in this interpreter before any GPU
    # process exists. The host's system Python may lack NumPy; use the benchmark
    # environment for both supervisor and broker.
    from scripts import astra_pilot_broker as broker
    from scripts.model_rollouts import simulator_environment
    import numpy  # noqa: F401 -- explicit launch dependency preflight
    codex = broker.resolve_codex(args.codex)
    isaac = args.isaac_python.expanduser().resolve()
    if not isaac.is_file() or not os.access(isaac, os.X_OK):
        raise ValueError("Executable Isaac Python launcher is required")
    login = subprocess.run([codex, "login", "status"], capture_output=True, timeout=15)
    if login.returncode:
        raise ValueError("Codex authentication preflight failed; no model call made")
    out = args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose a new output directory; diagnostic attempts are never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    with (Path(tempfile.gettempdir()) / f"prb-model-gpu-{os.getuid()}-{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out / "source_manifest.json"
        write(manifest, source_manifest())
        rows = []
        write(out / "progress.json", {"status": "starting", "tasks": args.tasks, "rows": rows})
        for number in args.tasks:
            verify_manifest(manifest)
            snapshot = resources(args.gpu, out)
            if any(snapshot[key] < limit for key, limit in (
                ("host_available_bytes", 6 * GIB), ("gpu_free_bytes", 3 * GIB), ("disk_free_bytes", 10 * GIB))):
                write(out / "progress.json", {"status": "admission_failed", "task": number,
                      "resources": snapshot, "rows": rows, "new_calls_for_wait": 0})
                return 2
            target = out / f"task{number:03d}_{args.persona}"
            target.mkdir()
            write(target / "resources_before.json", snapshot)
            broker_process = guard_process = None
            stop_reason = None
            with ExitStack() as stack:
                blog = stack.enter_context((target / "broker.log").open("w"))
                glog = stack.enter_context((target / "guard.log").open("w"))
                started = time.monotonic()
                try:
                    broker_process = subprocess.Popen([sys.executable, str(ROOT / "scripts/astra_pilot_broker.py"),
                        "--exchange", str(target / "controller"), "--model", "gpt-6-astra", "--effort", "medium",
                        "--timeout-seconds", str(args.inference_timeout), "--idle-timeout-seconds", str(args.wall_seconds + 30),
                        "--max-calls", "1", "--codex", codex], cwd=ROOT, stdout=blog, stderr=subprocess.STDOUT)
                    command = [sys.executable, str(ROOT / "validation/repository_triage_20261017/memory_guard.py"),
                        "--label", "physics", "--cwd", str(ROOT), "--out", str(target / "resources"),
                        "--wall-seconds", str(args.wall_seconds), "--", str(isaac), str(Path(__file__).resolve()),
                        "_worker", "--out", str(target), "--task", str(number), "--persona", args.persona,
                        "--manifest", str(manifest), "--gpu", str(args.gpu),
                        "--inference-timeout", str(args.inference_timeout)]
                    guard_process = subprocess.Popen(command, cwd=ROOT, env=simulator_environment(),
                        stdout=glog, stderr=subprocess.STDOUT)
                    next_sample = 0
                    while guard_process.poll() is None:
                        current_phase = read(target / "phase.json") if (target / "phase.json").exists() else {}
                        if broker_process.poll() is not None:
                            stop_reason = "broker_exited_before_worker"
                            break
                        elapsed = time.monotonic() - started
                        if not current_phase.get("physics_ready") and elapsed > args.startup_seconds:
                            stop_reason = "startup_deadline"
                            break
                        if elapsed > args.wall_seconds + 10:
                            stop_reason = "supervisor_wall_deadline"
                            break
                        if elapsed >= next_sample:
                            live = resources(args.gpu, out)
                            write(target / "resources_live.json", live)
                            write(out / "progress.json", {"status": "running", "task": number,
                                "phase": current_phase, "elapsed_seconds": elapsed, "rows": rows, "at": now()})
                            if (live["host_available_bytes"] < 3 * GIB or live["gpu_free_bytes"] < 512 * 1024 ** 2
                                    or live["disk_free_bytes"] < 5 * GIB):
                                stop_reason = "runtime_resource_reserve"
                                break
                            next_sample = elapsed + 5
                        time.sleep(.2)
                except BaseException as error:
                    stop_reason = f"supervisor_{type(error).__name__}"
                    write(target / "supervisor_error.json", {"error_type": type(error).__name__,
                        "error": str(error)[:3000], "at": now()})
                finally:
                    stop(guard_process)
                    stop(broker_process)
            result = summarize(target, manifest, guard_process.returncode if guard_process else None, stop_reason)
            result.update(task=number, persona=args.persona)
            write(target / "summary.json", result)
            rows.append({"task": number, "persona": args.persona,
                         **{k: result[k] for k in ("smoke_passed", "genuine_model_reply_received", "inference_working",
                           "native_model_action_advanced_physics", "partial_native_task_success", "stop_reason")}})
            write(out / "progress.json", {"status": "running", "rows": rows, "at": now()})
            if result.get("evidence_error") or result["inference_evidence"].get("infrastructure_error") or stop_reason:
                write(out / "progress.json", {"status": "stopped_infrastructure", "rows": rows, "at": now()})
                return 2
        verify_manifest(manifest)
        passed = all(row["smoke_passed"] for row in rows)
        write(out / "progress.json", {"status": "completed", "all_smoke_passed": passed,
            "scope": "One genuine decision and at most one skill per task; not a success rate",
            "rows": rows, "at": now()})
        return 0 if passed else 1


def main(argv=None):
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}; stopping only owned children")
    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    public = commands.add_parser("run")
    public.add_argument("--isaac-python", type=Path, required=True)
    public.add_argument("--out", type=Path, required=True)
    public.add_argument("--tasks", type=int, nargs="+", default=list(TASKS))
    public.add_argument("--persona", default="A")
    public.add_argument("--codex", default="codex")
    public.add_argument("--inference-timeout", type=float, default=180)
    public.add_argument("--wall-seconds", type=int, default=360)
    public.add_argument("--startup-seconds", type=float, default=90)
    public.add_argument("--gpu", type=int, default=0)
    internal = commands.add_parser("_worker")
    internal.add_argument("--out", type=Path, required=True)
    internal.add_argument("--task", type=int, choices=TASKS, required=True)
    internal.add_argument("--persona", required=True)
    internal.add_argument("--manifest", type=Path, required=True)
    internal.add_argument("--gpu", type=int, required=True)
    internal.add_argument("--inference-timeout", type=float, required=True)
    args = parser.parse_args(argv)
    if args.command == "_worker":
        return worker(args)
    if (not args.tasks or len(set(args.tasks)) != len(args.tasks) or any(n not in TASKS for n in args.tasks)
            or args.gpu < 0 or args.persona != "A" or args.wall_seconds <= 0
            or any(not math.isfinite(v) or v <= 0 for v in (args.inference_timeout, args.startup_seconds))
            or args.wall_seconds <= args.inference_timeout + 20):
        parser.error("Select unique refreshed tasks and persona A; require finite positive deadlines with wall > inference+20")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
