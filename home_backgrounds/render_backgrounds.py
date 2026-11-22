"""Capture furnished task layouts at 3840×2160 for subsequent visual review."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.background_paths import scene_path
from scripts.inspect_document_tasks import capture, checkpoint, digest
from scripts.task_registry import ALL_TASKS, resolve_task
from home_backgrounds.task_scope import BACKGROUND_TASKS, BACKGROUND_EXCLUSIONS


def select_tasks(values=None):
    if not values:
        return BACKGROUND_TASKS
    folders = {folder for _, _, folder in ALL_TASKS}
    background_folders = {folder for _, _, folder in BACKGROUND_TASKS}
    selected = set()
    for value in values:
        try:
            folder = value if value in folders else resolve_task(value)
        except KeyError:
            raise ValueError("Unknown implemented task: " + str(value)) from None
        if folder in BACKGROUND_EXCLUSIONS:
            number = next(task[0] for task in ALL_TASKS if task[2] == folder)
            raise ValueError(BACKGROUND_EXCLUSIONS[folder] + f" Open it with bash open_task.sh --task {number}, without --home.")
        if folder not in background_folders:
            raise ValueError(f"Task {folder} is outside the published tasks 1–100 background batch.")
        if folder in selected:
            raise ValueError("Task selected more than once: " + folder)
        selected.add(folder)
    return [task for task in BACKGROUND_TASKS if task[2] in selected]


def make_plan(tasks, layouts):
    if not tasks:
        raise ValueError("No furnished-background tasks selected")
    jobs = []
    for number, alias, folder in tasks:
        if folder in BACKGROUND_EXCLUSIONS:
            raise ValueError(BACKGROUND_EXCLUSIONS[folder])
        if (number, alias, folder) not in BACKGROUND_TASKS:
            raise ValueError(f"Task {number} is outside the published tasks 1–100 background batch.")
        root = ROOT / "tasks" / folder
        config = json.loads((root / "config/task.json").read_text())
        personas = json.loads((root / "config/personas.json").read_text())
        selected = ["initial", *personas] if layouts == ["all"] else layouts
        for layout in selected:
            if layout != "initial" and layout not in personas:
                raise ValueError(f"Task {number} has no persona {layout}")
            scene = scene_path(root, layout, home=True)
            jobs.append({"id": f"{folder}.{layout}.overview", "task_id": number,
                         "alias": alias, "folder": folder, "title": config.get("title", folder.replace("_", " ").title()), "layout": layout,
                         "camera": "/World/Cameras/Overview", "camera_name": "overview",
                         "scene": str(scene.relative_to(ROOT)), "scene_sha256": digest(scene),
                         "image": f"images/{number:04d}_{folder}_{layout}_overview.png",
                         "status": "pending", "visual_review_status": "pending"})
    return jobs


def texture_provenance():
    home = ROOT / "home_backgrounds"
    path = home / "texture_sources.json"
    sources = json.loads(path.read_text())
    textures = []
    for asset in sorted((home / "textures").rglob("*")):
        if not asset.is_file() or asset.suffix.lower() not in (".jpg", ".jpeg", ".png", ".hdr", ".exr"):
            continue
        record = {"path": str(asset.relative_to(ROOT)), "sha256": digest(asset),
                  "bytes": asset.stat().st_size, "format": asset.suffix.lstrip(".").upper()}
        # A regular-Python --dry-run does not need Pillow. Source metadata is
        # always preserved; capture environments additionally record dimensions.
        try:
            from PIL import Image
            with Image.open(asset) as image:
                record["resolution"] = list(image.size)
        except (ImportError, OSError):
            if asset.suffix.lower() == ".hdr":
                import re
                with asset.open("rb") as stream:
                    match = re.search(rb"[-+]Y (\d+) [-+]X (\d+)", stream.read(2048))
                if match:
                    record["resolution"] = [int(match[2]), int(match[1])]
        textures.append(record)
    result = {"source_manifest": str(path.relative_to(ROOT)), "source_manifest_sha256": digest(path),
              "sources": sources, "files": textures,
              "scope": "All bundled background textures, including retained legacy assets; individual scene layers select the materials actually used."}
    hd = home / "hd_texture_sources.json"
    if hd.is_file():
        result["hd_source_manifest"] = str(hd.relative_to(ROOT))
        result["hd_source_manifest_sha256"] = digest(hd)
        result["hd_sources"] = json.loads(hd.read_text())
    return result


def child_command(args, number, output):
    """Use the same Isaac Python and environment, with only one selected task."""
    return [sys.executable, str(Path(__file__).resolve()), "--task", str(number),
            "--layout", *args.layout, "--output", str(output),
            "--renderer", args.renderer, "--antialiasing", args.antialiasing,
            "--capture-backend", getattr(args, "capture_backend", "viewport"),
            "--samples", str(args.samples), "--subframes", str(args.subframes),
            "--warmup-frames", str(args.warmup_frames),
            "--load-timeout", str(args.load_timeout), "--watchdog-timeout", str(args.watchdog_timeout)]


def run_child(command, log_path, timeout):
    """Run one owned process group; bound startup, native stalls and shutdown."""
    started = time.monotonic()
    timed_out = False
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=os.name == "posix")

        def stop():
            if process.poll() is None:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            process.wait()

        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            stop()
            code = process.returncode
        except BaseException:
            stop()
            raise
    return {"exit_code": code, "timed_out": timed_out, "timeout_seconds": timeout,
            "elapsed_seconds": round(time.monotonic() - started, 3)}


def merge_child(manifest, output, folder, child_root, process_record):
    """Salvage completed child captures without promoting review or exit status."""
    planned = {job["id"]: job for job in manifest["jobs"] if job["folder"] == folder}
    paths = sorted(child_root.glob("run-*/manifest.json"))
    failure = None
    child = None
    if len(paths) != 1:
        failure = f"Expected one child checkpoint; found {len(paths)}"
    else:
        path = paths[0]
        try:
            child = json.loads(path.read_text())
            jobs = child["jobs"]
            child_jobs = {job["id"]: job for job in jobs}
            if len(child_jobs) != len(jobs) or set(child_jobs) != set(planned):
                raise ValueError("Child jobs differ from the requested task layouts")
            process_record.update({"manifest": str(path.relative_to(output)), "manifest_sha256": digest(path),
                                   "capture_status": child["status"], "runtime": child.get("runtime", {}),
                                   "settings": child.get("settings", {})})
            for key, original in child_jobs.items():
                target = planned[key]
                if any(original.get(field) != target.get(field) for field in
                       ("task_id", "folder", "layout", "scene", "scene_sha256")):
                    raise ValueError("Child source differs from the aggregate plan: " + key)
                record = dict(original)
                for field in ("image", "debug_image"):
                    if record.get(field):
                        image_path = (path.parent / record[field]).resolve()
                        if not image_path.is_relative_to(path.parent.resolve()) or not image_path.is_relative_to(output):
                            raise ValueError("Child image leaves its run directory: " + str(record[field]))
                        record[field] = str(image_path.relative_to(output))
                if record["status"] == "captured":
                    image_path = output / record["image"]
                    if not image_path.is_file() or digest(image_path) != record.get("image_sha256"):
                        record.update({"status": "failed", "phase": "child_artifact_validation",
                                       "error": "Completed child image is missing or has a different hash"})
                elif record["status"] in ("pending", "running"):
                    record.update({"status": "failed", "phase": "child_process",
                                   "error": f"Child exited before capture completed (exit={process_record['exit_code']}, timed_out={process_record['timed_out']})"})
                # Capturing is never visual review, including recovered captures.
                record["visual_review_status"] = "pending"
                record["runtime"] = child.get("runtime", {})
                record["capture_settings"] = child.get("settings", {})
                record["external_texture_hashes"] = child.get("external_texture_hashes", {})
                record["texture_provenance"] = child.get("texture_provenance", {})
                record["native_resolution"] = child.get("native_resolution", {})
                record["source_capture_manifest"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
                record["source_capture_manifest_sha256"] = process_record["manifest_sha256"]
                target.clear()
                target.update(record)
            if not manifest.get("runtime") and child.get("runtime"):
                manifest["runtime"] = child["runtime"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            failure = f"Invalid child checkpoint: {error}"
    if failure:
        process_record["error"] = failure
        for job in planned.values():
            job.update({"status": "failed", "phase": "child_checkpoint", "error": failure,
                        "visual_review_status": "pending"})
    return sum(job["status"] == "captured" for job in planned.values())


def capture_isolated(manifest, output, args, tasks):
    """Dispatch tasks sequentially; each child opens at most its 3–4 layouts."""
    manifest["execution"] = {"mode": "sequential_task_subprocesses", "maximum_concurrent_gpu_processes": 1,
                             "reason": "Fresh renderer state per task avoids stalls after repeated stage/render-product replacement.",
                             "children": []}
    manifest["status"] = "capturing_isolated_tasks"
    checkpoint(manifest, output)
    try:
        for number, _, folder in tasks:
            child_root = output / "children" / f"{number:04d}_{folder}"
            child_root.mkdir(parents=True)
            log_path = child_root / "capture.log"
            layouts = sum(job["folder"] == folder for job in manifest["jobs"])
            # Per-scene native watchdogs run inside the child; this extra bound
            # also covers startup and extension teardown outside those guards.
            timeout = 180 + layouts * (args.watchdog_timeout + 30)
            record = {"task_id": number, "folder": folder, "log": str(log_path.relative_to(output)),
                      "status": "running"}
            manifest["execution"]["children"].append(record)
            checkpoint(manifest, output)
            print(f"START task {number} {folder}: {layouts} layouts in a fresh process", flush=True)
            try:
                record.update(run_child(child_command(args, number, child_root), log_path, timeout))
            except OSError as error:
                record.update({"exit_code": None, "timed_out": False, "error": str(error)})
            captured = merge_child(manifest, output, folder, child_root, record)
            record["status"] = "captured" if captured == layouts else "capture_failures"
            checkpoint(manifest, output)
            print(f"FINISH task {number}: {captured}/{layouts} captures; child exit {record['exit_code']}", flush=True)
        manifest["status"] = ("captured_pending_visual_review" if
                              all(job["status"] == "captured" for job in manifest["jobs"]) else "capture_failures")
    except (KeyboardInterrupt, SystemExit):
        manifest["status"] = "interrupted"
        for record in manifest["execution"]["children"]:
            if record["status"] == "running":
                record.update({"status": "interrupted", "exit_code": None, "timed_out": False})
                child_root = output / Path(record["log"]).parent
                merge_child(manifest, output, record["folder"], child_root, record)
        raise
    finally:
        try:
            from scripts.document_capture_gallery import build_gallery
            manifest["artifacts"] = build_gallery(manifest, output)
        except Exception as error:
            manifest["gallery_error"] = str(error)
        checkpoint(manifest, output)
        print("Capture status:", manifest["status"], "Visual review: pending.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", nargs="+", help=f"Task numbers, aliases or folders; default: {len(BACKGROUND_TASKS)} furnished tasks in separate processes; tasks 82–87 maintain their own worksites/previews")
    parser.add_argument("--layout", nargs="+", choices=("all", "initial", "A", "B", "C"), default=["all"])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/background_4k_review", help="Parent directory for a unique run folder")
    parser.add_argument("--subframes", type=int, default=2)
    parser.add_argument("--renderer", choices=("PathTracing", "RealTimePathTracing"), default="RealTimePathTracing")
    parser.add_argument("--capture-backend", choices=("viewport", "replicator"), default="viewport", help="RGB capture backend; viewport avoids Replicator graph initialization")
    parser.add_argument("--samples", type=int, default=64, help="Native path-tracing samples per pixel")
    parser.add_argument("--antialiasing", choices=("fxaa", "dlaa", "dlss_quality"), default="dlss_quality", help="Antialiasing for the real-time renderer; default: DLSS Quality")
    parser.add_argument("--warmup-frames", type=int, default=12)
    parser.add_argument("--load-timeout", type=float, default=180)
    parser.add_argument("--watchdog-timeout", type=float, default=300, help="Hard per-scene timeout in seconds")
    parser.add_argument("--dry-run", action="store_true", help="Write the plan without launching Isaac Sim")
    args = parser.parse_args()
    if min(args.subframes, args.samples, args.warmup_frames, args.load_timeout, args.watchdog_timeout) <= 0:
        parser.error("Frame counts and timeouts must be positive")
    if "all" in args.layout and args.layout != ["all"]:
        parser.error("Use --layout all by itself")
    if len(args.layout) != len(set(args.layout)):
        parser.error("Duplicate layouts are not supported")
    # Native PathTracing uses the per-pixel sampling count. Replicator labels
    # /rtx/post/aa/op as REALTIME_ANTIALIASING; it controls the optional RT mode.
    # Frame generation is disabled and actual render settings are recorded.
    args.width, args.height = 3840, 2160
    args.viewport_width, args.viewport_height = 1280, 720
    args.anti_aliasing = 0 if args.renderer == "PathTracing" else {"fxaa": 2, "dlaa": 4, "dlss_quality": 3}[args.antialiasing]
    args.dlss_mode = 2
    args.native_resolution = args.renderer == "PathTracing" or args.antialiasing != "dlss_quality"
    try:
        tasks = select_tasks(args.task)
        jobs = make_plan(tasks, args.layout)
        textures = texture_provenance()
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    output = args.output.resolve() / (("plan-" if args.dry_run else "run-") + uuid.uuid4().hex[:12])
    output.mkdir(parents=True)
    manifest = {"schema_version": 1, "status": "planned" if args.dry_run else "starting",
                "scope": "3840×2160 static Isaac Sim 6 furnished backgrounds; visual review pending; no robot execution claim",
                "visual_review_status": "pending", "task_count": len(tasks), "expected_capture_count": len(jobs),
                "background_exclusions": BACKGROUND_EXCLUSIONS,
                "settings": {key: value for key, value in vars(args).items() if key not in ("output", "task")},
                "texture_provenance": textures,
                "external_texture_hashes": {item["path"]: item["sha256"] for item in textures["files"]},
                "native_resolution": {"requested": args.native_resolution, "resolution": [3840, 2160],
                                      "anti_aliasing": "Path-tracing sample accumulation, no post-AA" if args.renderer == "PathTracing" else args.antialiasing,
                                      "requested_rtx_post_aa_op": args.anti_aliasing, "dlss_upscaling": not args.native_resolution, "dlss_frame_generation": False,
                                      "offline_upscaling": False,
                                      "setting_reference": "Replicator core scripts/settings.py: REALTIME_ANTIALIASING=/rtx/post/aa/op; set_render_pathtraced controls PathTracing and total samples independently. RTX UI rt_widgets.py: 3=DLSS, 4=DLAA."},
                "jobs": jobs}
    checkpoint(manifest, output)
    print(f"{len(tasks)} tasks, {len(jobs)} 4K views. Manifest: {output / 'manifest.json'}", flush=True)
    if args.dry_run:
        print("PLAN ONLY: Isaac Sim was not launched; images and visual review are pending.", flush=True)
        return 0
    if len(tasks) == 1:
        if args.capture_backend == "viewport":
            from home_backgrounds.capture_viewport import capture as capture_viewport
            capture_viewport(manifest, output, args)
        else:
            capture(manifest, output, args)
    else:
        capture_isolated(manifest, output, args, tasks)
    return 0 if manifest["status"] == "captured_pending_visual_review" else 1


if __name__ == "__main__":
    raise SystemExit(main())
