"""Capture native task contexts with bounded, serial Isaac RTX workers.

Ordinary Python supervises one fresh Isaac process per task (or per layout).
Existing viewport capture code keeps physics paused. Only context_*.png and
context_capture_manifest.json are published; historical previews stay intact.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from types import SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_TASKS = (14, 25, 30, 33, 34, 51, 89)
TEXTURE_PREFIX = "/rtx-transient/resourcemanager/texturestreaming/"
TEXTURES = ("kitchen_wood.jpg", "wood_floor.jpg", "marble_01.jpg")


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def make_jobs(values: list[str], layouts: list[str]) -> list[dict]:
    from scripts.task_registry import ALL_TASKS, resolve_task

    by_folder = {folder: (number, alias) for number, alias, folder in ALL_TASKS}
    folders = [resolve_task(value) for value in values]
    if len(set(folders)) != len(folders):
        raise ValueError("Duplicate tasks")
    if len(set(layouts)) != len(layouts) or ("all" in layouts and layouts != ["all"]):
        raise ValueError("Use unique layouts, or --layout all by itself")
    jobs = []
    for folder in folders:
        number, alias = by_folder[folder]
        task_root = ROOT / "tasks" / folder
        config = json.loads((task_root / "config/task.json").read_text())
        personas = json.loads((task_root / "config/personas.json").read_text())
        selected = ["initial", *personas] if layouts == ["all"] else layouts
        for layout in selected:
            if layout != "initial" and layout not in personas:
                raise ValueError(f"Task {number} has no persona {layout}")
            if not layout.isalnum():
                raise ValueError("Layouts must be plain alphanumeric IDs")
            name = config.get("scene_name", folder) + "_g1.usda" if layout == "initial" else f"goal_{layout}.usda"
            scene = task_root / "scenes" / name
            if not scene.is_file():
                raise ValueError(f"Missing scene: {scene}")
            filename = "context_initial.png" if layout == "initial" else f"context_goal_{layout}.png"
            jobs.append({"id": f"{folder}.{layout}.overview", "task_id": number, "alias": alias,
                         "folder": folder, "title": config.get("title", folder), "layout": layout,
                         "camera": "/World/Cameras/Overview", "camera_name": "overview",
                         "scene": str(scene.relative_to(ROOT)), "scene_sha256": digest(scene),
                         "image": "images/" + filename, "published_image": str((task_root / "previews" / filename).relative_to(ROOT)),
                         "status": "pending", "visual_review_status": "pending",
                         "source_texture_hashes": {"home_backgrounds/textures/" + name:
                                                   digest(ROOT / "home_backgrounds/textures" / name) for name in TEXTURES}})
    return jobs


def launch_config(settings: dict) -> dict:
    """Settings verified against the installed Isaac Sim 6 launcher/RTX UI."""
    return {"active_gpu": settings["gpu"], "physics_gpu": settings["gpu"], "multi_gpu": False,
            "max_gpu_count": 1, "limit_cpu_threads": 4, "sync_loads": True,
            "fast_shutdown": True, "disable_viewport_updates": False,
            "extra_args": ["--/rtx-transient/resourcemanager/enableTextureStreaming=true",
                           f"--{TEXTURE_PREFIX}memoryBudget={settings['texture_budget']}",
                           f"--{TEXTURE_PREFIX}streamingBudgetMB=64"]}


def worker(plan_path: Path) -> int:
    payload = json.loads(plan_path.read_text())
    output = plan_path.parent
    manifest = {"schema_version": 1, "status": "starting", "scope": "Paused native-context RGB; no execution or success claim",
                "visual_review_status": "pending", "jobs": payload["jobs"], "settings": payload["settings"],
                "task_count": 1, "expected_capture_count": len(payload["jobs"])}
    manifest["external_texture_hashes"] = payload["jobs"][0]["source_texture_hashes"]
    write_json(output / "manifest.json", manifest)
    settings = payload["settings"]
    faulthandler.dump_traceback_later(settings["watchdog_timeout"], exit=True)
    try:
        for job in manifest["jobs"]:
            if digest(ROOT / job["scene"]) != job["scene_sha256"]:
                raise ValueError("Scene changed before worker startup: " + job["scene"])
        import isaacsim
        original_app = isaacsim.SimulationApp

        def bounded_app(config):
            config = {**config, **launch_config(settings)}
            manifest["launcher_config"] = config
            write_json(output / "manifest.json", manifest)
            app = original_app(config, experience=str(ROOT / "scripts/context_preview_minimal.kit"))
            import carb.settings
            runtime_settings = carb.settings.get_settings()
            manifest["texture_streaming_observed"] = {
                name: runtime_settings.get(name) for name in
                ("/rtx-transient/resourcemanager/enableTextureStreaming", TEXTURE_PREFIX + "memoryBudget", TEXTURE_PREFIX + "streamingBudgetMB")}
            manifest["denoiser_observed"] = runtime_settings.get("/rtx/newDenoiser/enabled")
            close = app.close

            def bounded_close(*args, **kwargs):
                # This worker never creates a Replicator graph.
                kwargs.setdefault("wait_for_replicator", False)
                return close(*args, **kwargs)

            app.close = bounded_close
            return app

        # Scoped to this disposable worker; the shared capture implementation
        # remains unchanged and still records actual renderer/camera settings.
        isaacsim.SimulationApp = bounded_app
        from home_backgrounds.capture_viewport import capture
        capture(manifest, output, SimpleNamespace(**settings))
        return 0 if manifest["status"] == "captured_pending_visual_review" else 1
    except BaseException as error:
        manifest.update(status="runtime_failed", error=f"{type(error).__name__}: {error}")
        write_json(output / "manifest.json", manifest)
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()


def validate_capture(planned: dict, record: dict, child_root: Path, settings: dict) -> Path:
    for field in ("id", "task_id", "folder", "layout", "scene", "scene_sha256", "image", "camera"):
        if record.get(field) != planned[field]:
            raise ValueError("Capture changed planned field: " + field)
    if record.get("status") != "captured" or record.get("automated_nonblank_check") != "passed":
        raise ValueError("Capture is incomplete or blank")
    if record.get("capture_backend") != "viewport_rgb_buffer" or record.get("physics_steps") != 0:
        raise ValueError("Wrong capture backend or physics advanced")
    if abs(record.get("timeline_after", -1) - record.get("timeline_before", -2)) > 1e-9:
        raise ValueError("Timeline advanced")
    if record.get("resolution") != [settings["width"], settings["height"]] or not record.get("camera_settings"):
        raise ValueError("Resolution or camera receipt missing")
    if record.get("renderer") != settings.get("renderer", "RealTimePathTracing"):
        raise ValueError("Unexpected renderer")
    source = (child_root / record["image"]).resolve()
    if not source.is_relative_to(child_root.resolve()) or not source.is_file() or digest(source) != record.get("image_sha256"):
        raise ValueError("Image missing, outside run directory, or hash differs")
    if digest(ROOT / planned["scene"]) != planned["scene_sha256"]:
        raise ValueError("Scene changed during capture")
    layers = record.get("source_layer_hashes", {})
    if not layers:
        raise ValueError("Source layer hashes missing")
    if record.get("source_texture_hashes") != planned.get("source_texture_hashes"):
        raise ValueError("Texture dependency receipt changed")
    for name, expected in {**layers, **record.get("source_texture_hashes", {})}.items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError("Used USD layer changed: " + name)
    return source


def stop_guard(process: subprocess.Popen, child_root: Path) -> None:
    """Interrupt the guard first so its finally block stops its owned GPU group."""
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=12)
    except subprocess.TimeoutExpired:
        receipt = child_root / "capture.resources.json"
        if receipt.is_file():
            pid = json.loads(receipt.read_text()).get("pid")
            if isinstance(pid, int):
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def run_group(jobs: list[dict], settings: dict, child_root: Path, isaac_python: Path) -> tuple[list[dict], dict]:
    child_root.mkdir(parents=True)
    plan = child_root / "worker-plan.json"
    write_json(plan, {"jobs": jobs, "settings": settings})
    guard = ROOT / "validation/repository_triage_20261017/memory_guard.py"
    command = [sys.executable, str(guard), "--label", "capture", "--cwd", str(ROOT), "--out", str(child_root),
               "--wall-seconds", str(settings["wall_seconds"]), "--", str(isaac_python), str(Path(__file__).resolve()),
               "--worker-plan", str(plan)]
    with (child_root / "supervisor.log").open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=settings["wall_seconds"] + 30)
        finally:
            stop_guard(process, child_root)
    resources_path = child_root / "capture.resources.json"
    resources = json.loads(resources_path.read_text()) if resources_path.is_file() else {}
    child_manifest_path = child_root / "manifest.json"
    child = json.loads(child_manifest_path.read_text()) if child_manifest_path.is_file() else {}
    receipt = {"directory": str(child_root.relative_to(ROOT)) if child_root.is_relative_to(ROOT) else str(child_root),
               "exit_code": code, "resources": resources, "capture_status": child.get("status"),
               "capture_manifest": str(child_manifest_path), "capture_manifest_sha256": digest(child_manifest_path) if child_manifest_path.is_file() else None,
               "runtime": child.get("runtime", {}), "launcher_config": child.get("launcher_config", {}),
               "texture_streaming_observed": child.get("texture_streaming_observed", {})}
    receipt["denoiser_observed"] = child.get("denoiser_observed")
    if code != 0 or resources.get("returncode") != 0 or resources.get("stop_reason") or child.get("status") != "captured_pending_visual_review":
        raise RuntimeError("Worker failed; partial captures remain unpromoted: " + json.dumps(receipt))
    records = child.get("jobs", [])
    if len(records) != len(jobs) or {r.get("id") for r in records} != {j["id"] for j in jobs}:
        raise ValueError("Worker capture cohort differs from plan")
    by_id = {r["id"]: r for r in records}
    for job in jobs:
        validate_capture(job, by_id[job["id"]], child_root, settings)
    return [by_id[job["id"]] for job in jobs], receipt


def publish_task(jobs: list[dict], results: list[tuple[list[dict], dict]], settings: dict, run_root: Path) -> dict:
    captures = {}
    receipts = []
    by_id = {job["id"]: job for job in jobs}
    staged = []
    for records, receipt in results:
        child_root = Path(receipt["capture_manifest"]).parent
        receipts.append(receipt)
        for record in records:
            planned = by_id[record["id"]]
            source = validate_capture(planned, record, child_root, settings)
            target = ROOT / planned["published_image"]
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".tmp")
            shutil.copyfile(source, temporary)
            staged.append((temporary, target))
            captures[record["layout"]] = {**record, "image": planned["published_image"], "runtime": receipt["runtime"],
                                          "source_capture_manifest": receipt["capture_manifest"],
                                          "source_capture_manifest_sha256": receipt["capture_manifest_sha256"],
                                          "visual_review_status": "pending"}
    if set(captures) != {job["layout"] for job in jobs}:
        raise ValueError("Refusing to publish an incomplete task")
    for temporary, target in staged:
        temporary.replace(target)
    manifest = {"schema_version": 1, "capture_source": "Isaac Sim viewport RGB; native task context; static paused physics",
                "status": "captured_pending_visual_review", "visual_review_status": "pending",
                "scope": "Static context reference captures; nonblank checks are not visual review or robot completion",
                "task_id": jobs[0]["task_id"], "folder": jobs[0]["folder"], "settings": settings,
                "run_manifest": str(run_root / "manifest.json"), "worker_receipts": receipts, "captures": captures}
    write_json(ROOT / "tasks" / jobs[0]["folder"] / "previews/context_capture_manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", nargs="+", default=[str(n) for n in DEFAULT_TASKS])
    parser.add_argument("--layout", nargs="+", default=["all"])
    parser.add_argument("--isaac-python", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/context_preview_refresh")
    parser.add_argument("--isolation", choices=("task", "layout"), default="task")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--renderer", choices=("PathTracing", "RealTimePathTracing"), default="RealTimePathTracing")
    parser.add_argument("--texture-budget", type=float, default=0.25)
    parser.add_argument("--load-timeout", type=float, default=90)
    parser.add_argument("--watchdog-timeout", type=float, default=240)
    parser.add_argument("--wall-seconds", type=int, default=600)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker-plan", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_plan:
        return worker(args.worker_plan.resolve())
    if not (0 < args.width <= 1280 and 0 < args.height <= 800 and args.gpu >= 0 and 0 < args.texture_budget <= 0.5):
        parser.error("Use at most 1280×800, a nonnegative GPU, and texture budget in (0,0.5]")
    if not (0 < args.load_timeout <= args.watchdog_timeout < args.wall_seconds):
        parser.error("Require 0 < load timeout <= native watchdog < outer wall limit")
    if not args.dry_run and (not args.isaac_python or not os.access(args.isaac_python, os.X_OK)):
        parser.error("An executable --isaac-python launcher is required")
    try:
        jobs = make_jobs(args.task, args.layout)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    settings = {"width": args.width, "height": args.height, "viewport_width": args.width, "viewport_height": args.height,
                "renderer": args.renderer, "anti_aliasing": 3, "dlss_mode": 2, "samples": 16,
                "native_resolution": False, "warmup_frames": 60, "subframes": 1, "gpu": args.gpu,
                "texture_budget": args.texture_budget, "load_timeout": args.load_timeout,
                "watchdog_timeout": args.watchdog_timeout, "wall_seconds": args.wall_seconds}
    run_root = args.output.resolve() / ("run-" + uuid.uuid4().hex[:12])
    run_root.mkdir(parents=True)
    manifest = {"schema_version": 1, "status": "planned" if args.dry_run else "running", "jobs": jobs,
                "task_count": len({j["task_id"] for j in jobs}), "expected_capture_count": len(jobs), "settings": settings,
                "isolation": args.isolation, "maximum_concurrent_gpu_processes": 1,
                "memory_limits": {"process_tree_rss_bytes": int(6.5 * 1024**3), "host_available_reserve_bytes": 3 * 1024**3},
                "source_hashes": {name: digest(ROOT / name) for name in
                                  ("scripts/render_context_previews.py", "scripts/context_preview_minimal.kit", "home_backgrounds/capture_viewport.py", "validation/repository_triage_20261017/memory_guard.py")},
                "tasks": [], "visual_review_status": "pending"}
    write_json(run_root / "manifest.json", manifest)
    if args.dry_run:
        print(json.dumps({"status": "planned", "tasks": manifest["task_count"], "captures": len(jobs), "manifest": str(run_root / "manifest.json")}))
        return 0
    grouped = defaultdict(list)
    for job in jobs:
        grouped[job["task_id"]].append(job)
    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"Supervisor received signal {signum}")

    previous_termination_handler = signal.signal(signal.SIGTERM, interrupted)
    try:
        for number, task_jobs in grouped.items():
            task_record = {"task_id": number, "folder": task_jobs[0]["folder"], "status": "running", "workers": []}
            manifest["tasks"].append(task_record)
            write_json(run_root / "manifest.json", manifest)
            groups = [task_jobs] if args.isolation == "task" else [[j] for j in task_jobs]
            results = []
            for index, group in enumerate(groups):
                child_root = run_root / f"task-{number:03}" / f"worker-{index:02}"
                print(f"CAPTURE task {number}: {','.join(j['layout'] for j in group)}", flush=True)
                result = run_group(group, settings, child_root, args.isaac_python.resolve())
                results.append(result)
                task_record["workers"].append(result[1])
                write_json(run_root / "manifest.json", manifest)
            published = publish_task(task_jobs, results, settings, run_root)
            for job in task_jobs:
                job.update(published["captures"][job["layout"]])
            task_record.update(status=published["status"], published_capture_count=len(published["captures"]))
            write_json(run_root / "manifest.json", manifest)
        manifest["status"] = "captured_pending_visual_review"
        return 0
    except BaseException as error:
        manifest.update(status="capture_failures", error=f"{type(error).__name__}: {error}")
        if manifest["tasks"]:
            manifest["tasks"][-1]["status"] = "failed_unpromoted"
        print(manifest["error"], file=sys.stderr, flush=True)
        if isinstance(error, KeyboardInterrupt):
            raise
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous_termination_handler)
        write_json(run_root / "manifest.json", manifest)
        print(json.dumps({"status": manifest["status"], "manifest": str(run_root / "manifest.json")}), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
