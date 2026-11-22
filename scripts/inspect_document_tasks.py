"""Capture every new task in Isaac Sim 6 for subsequent human/image review.

Uses authored cameras and real RTX RGB. Physics remains paused. A successful
capture or nonblank-image check does not mean the scene has been visually reviewed.
Run --dry-run with ordinary Python to inspect the complete capture plan.
"""
import argparse
import faulthandler
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.build_document_tasks import select_tasks as select_document_tasks
from scripts.build_expansion_tasks import select_tasks as select_expansion_tasks


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_plan(tasks, layouts, cameras):
    jobs = []
    for number, alias, folder in tasks:
        root = ROOT / "tasks" / folder
        config = json.loads((root / "config/task.json").read_text())
        personas = json.loads((root / "config/personas.json").read_text())
        selected = ["initial", *personas] if layouts == ["all"] else layouts
        for layout in selected:
            if layout != "initial" and layout not in personas:
                raise ValueError(f"Task {number} has no persona {layout}")
            scene = root / "scenes" / (config["scene_name"] + "_g1.usda" if layout == "initial" else f"goal_{layout}.usda")
            if not scene.is_file():
                raise ValueError(f"Build the missing scene first: {scene}")
            for camera in cameras:
                jobs.append({"id": f"{folder}.{layout}.{camera.lower()}", "task_id": number,
                             "alias": alias, "folder": folder, "title": config["title"], "layout": layout,
                             "camera": "/World/Cameras/" + camera, "camera_name": camera.lower(),
                             "scene": str(scene.relative_to(ROOT)), "scene_sha256": digest(scene),
                             "image": f"images/{number:04d}_{folder}_{layout}_{camera.lower()}.png",
                             "status": "pending", "visual_review_status": "pending"})
    return jobs


def checkpoint(manifest, output):
    target = output / "manifest.json"
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(target)


def capture(manifest, output, args):
    # Imported after plan/checkpoint creation: even startup failures leave evidence.
    app = None
    settings = timeline = context = None
    phase = "simulator_startup"
    watchdog = False
    try:
        from isaacsim import SimulationApp

        app_config = {"headless": True, "renderer": getattr(args, "renderer", "RealTimePathTracing"),
                      "width": getattr(args, "viewport_width", args.width),
                      "height": getattr(args, "viewport_height", args.height),
                      # Isaac's default avoids native extension teardown faults.
                      "fast_shutdown": True}
        # Optional callers can request native-resolution DLAA (4). Keep this
        # capture command's existing default when no override is supplied.
        if getattr(args, "anti_aliasing", None) is not None:
            app_config["anti_aliasing"] = args.anti_aliasing
        if getattr(args, "samples", None) is not None:
            app_config["samples_per_pixel_per_frame"] = args.samples
        if getattr(args, "gpu", None) is not None:
            app_config.update(active_gpu=args.gpu, physics_gpu=args.gpu,
                              multi_gpu=False, max_gpu_count=1)
        app = SimulationApp(app_config)
        import carb.settings
        import numpy as np
        from PIL import Image
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from pxr import Usd, UsdGeom, UsdPhysics
        from isaacsim.core.rendering_manager import RenderingManager
        from isaacsim.core.version import get_version

        version = get_version()
        if len(version) != 8 or str(version[2]) != "6":
            raise RuntimeError(f"Isaac Sim 6 is required; runtime returned version {version!r}")
        manifest["runtime"] = {
            "version": version[0] + ("-" + version[1] if version[1] else "") + ("+" + version[7] if version[7] else ""),
            "version_fields": dict(zip(("core", "prerelease", "major", "minor", "patch", "pretag", "prebuild", "buildtag"), version)),
            "physics_steps": 0,
        }
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10)
            manifest["runtime"]["gpu_query"] = {"exit_code": gpu.returncode, "stdout": gpu.stdout.strip(), "stderr": gpu.stderr.strip()}
        except (OSError, subprocess.TimeoutExpired) as exc:
            manifest["runtime"]["gpu_query"] = {"error": str(exc)}
        settings = carb.settings.get_settings()
        settings.set_bool("/app/player/playSimulations", False)
        settings.set_bool("/rtx/hydra/supportMultiTickRate", True)

        def apply_native_settings():
            if getattr(args, "anti_aliasing", None) is not None:
                app.reset_render_settings()
                settings.set("/rtx/rendermode", args.renderer)
                if args.anti_aliasing not in (3, 4):
                    # Replicator's documented non-DLSS setup disables this
                    # restriction before setting the realtime AA selector.
                    settings.set_bool("/rtx-transient/post/aa/limitedOps", False)
                settings.set_int("/rtx/post/aa/op", args.anti_aliasing)
                settings.set_bool("/rtx-transient/dlssg/enabled", False)
                if getattr(args, "dlss_mode", None) is not None:
                    settings.set_int("/rtx/post/dlss/execMode", args.dlss_mode)

        apply_native_settings()
        aa_keys = ("/rtx/post/aa/op", "/rtx/post/dlss/execMode", "/rtx-transient/dlssg/enabled",
                   "/rtx-transient/post/aa/limitedOps",
                   "/rtx/pathtracing/spp", "/rtx/pathtracing/totalSpp", "/rtx/pathtracing/optixDenoiser/enabled")
        manifest["runtime"]["anti_aliasing_settings"] = {key: settings.get(key) for key in aa_keys}
        context = omni.usd.get_context()
        timeline = omni.timeline.get_timeline_interface()
        rep.orchestrator.set_capture_on_play(False)

        def pause():
            timeline.pause()
            timeline.set_auto_update(False)
            timeline.commit_silently()

        def render_frame():
            RenderingManager.render()

        groups = {}
        for job in manifest["jobs"]:
            groups.setdefault(job["scene"], []).append(job)
        for scene_name, jobs in groups.items():
            phase = "stage_loading"
            try:
                for job in jobs:
                    job["status"] = "running"
                checkpoint(manifest, output)
                # A Kit/native render call can block without returning to the
                # Python asset-poll timeout. Preserve the checkpoint and bound
                # each scene with a native watchdog that also dumps its stack.
                faulthandler.dump_traceback_later(args.watchdog_timeout, exit=True)
                watchdog = True
                pause()
                print(f"OPEN task {jobs[0]['task_id']} {jobs[0]['folder']} / {jobs[0]['layout']}", flush=True)
                if not context.open_stage(str(ROOT / scene_name)):
                    raise RuntimeError("Unable to open " + scene_name)
                apply_native_settings()
                print("STAGE OPEN", scene_name, flush=True)
                deadline = time.monotonic() + args.load_timeout
                for _ in range(args.warmup_frames):
                    render_frame()
                while context.get_stage_loading_status()[2] > 0:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Scene assets did not finish loading")
                    render_frame()
                pause()
                print("ASSETS READY", scene_name, flush=True)
                stage = context.get_stage()
                if stage is None or stage.GetCompositionErrors():
                    raise RuntimeError("Invalid USD composition")
                stage.SetEditTarget(stage.GetSessionLayer())
                robot = stage.GetPrimAtPath("/World/Robot")
                if not robot or sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot)) != 43:
                    raise RuntimeError("Expected the G1 with 43 revolute joints")
                layers = {}
                for layer in stage.GetUsedLayers():
                    if layer.realPath:
                        path = Path(layer.realPath).resolve()
                        key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
                        layers[key] = digest(path)
                for job in jobs:
                    product = annotator = None
                    phase = "render_product"
                    try:
                        camera = UsdGeom.Camera(stage.GetPrimAtPath(job["camera"]))
                        if not camera:
                            raise RuntimeError("Missing authored camera " + job["camera"])
                        product = rep.create.render_product(job["camera"], (args.width, args.height))
                        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
                        annotator.attach(product)
                        # Follow Replicator's create -> attach -> step sequence.
                        # app.update before orchestrator initialization can stall
                        # Isaac 6's new render product in native sensor scheduling.
                        print("CAPTURING", job["id"], flush=True)
                        apply_native_settings()
                        pause()
                        before = timeline.get_current_time()
                        phase = "rgb_capture"
                        for _ in range(2):
                            rep.orchestrator.step(rt_subframes=args.subframes, delta_time=0.0,
                                                  pause_timeline=True, wait_for_render=True)
                        rep.orchestrator.wait_until_complete()
                        pixels = np.asarray(annotator.get_data())
                        after = timeline.get_current_time()
                        if pixels.ndim == 3 and pixels.shape[2] >= 3 and pixels.dtype == np.uint8:
                            debug = output / "debug" / Path(job["image"]).name
                            debug.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(pixels[:, :, :3]).save(debug)
                            job["debug_image"] = str(debug.relative_to(output))
                            job["debug_rgb"] = {"shape": list(pixels.shape), "min": int(pixels.min()),
                                                "max": int(pixels.max()), "std": pixels[:, :, :3].std(axis=(0, 1)).tolist()}
                        aa_settings = {key: settings.get(key) for key in aa_keys}
                        renderer = settings.get("/rtx/rendermode")
                        job["observed_render_settings"] = {"renderer": renderer, **aa_settings}
                        native_aa = ((renderer == "PathTracing" and
                                      aa_settings["/rtx/pathtracing/spp"] >= getattr(args, "samples", 1) and
                                      aa_settings["/rtx/pathtracing/totalSpp"] >= getattr(args, "samples", 1)) or
                                     (renderer == "RealTimePathTracing" and aa_settings["/rtx/post/aa/op"] in (0, 1, 2, 4)))
                        if getattr(args, "native_resolution", False) and (
                                not native_aa or aa_settings["/rtx-transient/dlssg/enabled"] is not False):
                            raise RuntimeError("Native-resolution capture settings changed: " + json.dumps(job["observed_render_settings"]))
                        if abs(after - before) > 1e-9 or timeline.is_playing():
                            raise RuntimeError("Physics/timeline advanced during the static capture")
                        if pixels.size == 0 or pixels.ndim != 3 or pixels.shape[:2] != (args.height, args.width) or pixels.shape[2] < 3:
                            raise RuntimeError(f"Invalid RGB shape: {pixels.shape}")
                        if pixels.dtype != np.uint8:
                            raise RuntimeError(f"Expected RGB uint8 pixels, received {pixels.dtype}")
                        pixels = pixels[:, :, :3].copy()
                        spatial_std = pixels.std(axis=(0, 1))
                        if float(spatial_std.max()) < 3:
                            raise RuntimeError("RGB is blank or nearly spatially constant; inspect renderer logs")
                        if digest(ROOT / scene_name) != job["scene_sha256"]:
                            raise RuntimeError("Source scene changed since planning")
                        for name, expected in layers.items():
                            path = Path(name) if Path(name).is_absolute() else ROOT / name
                            if digest(path) != expected:
                                raise RuntimeError("Composed source layer changed during capture: " + name)
                        destination = output / job["image"]
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(pixels).save(destination)
                        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(camera.GetPrim())
                        job.update({"status": "captured", "image_sha256": digest(destination),
                                    "source_layer_hashes": layers, "resolution": [args.width, args.height],
                                    "renderer": settings.get("/rtx/rendermode"), "rt_subframes": args.subframes,
                                    "anti_aliasing_settings": aa_settings,
                                    "native_resolution_requested": getattr(args, "native_resolution", False),
                                    "physics_steps": 0, "timeline_before": before, "timeline_after": after,
                                    "spatial_std_rgb": spatial_std.tolist(), "automated_nonblank_check": "passed",
                                    "camera_settings": {"focal_length_mm": camera.GetFocalLengthAttr().Get(),
                                                        "horizontal_aperture": camera.GetHorizontalApertureAttr().Get(),
                                                        "vertical_aperture": camera.GetVerticalApertureAttr().Get(),
                                                        "world_transform": [[float(matrix[i][j]) for j in range(4)] for i in range(4)],
                                                        "framing": "authored camera unchanged",
                                                        "authored_framing": camera.GetPrim().GetCustomDataByKey("framing"),
                                                        "framing_excluded_geometry": camera.GetPrim().GetCustomDataByKey("framingExcludedGeometry"),
                                                        "framing_roof_clearance_m": camera.GetPrim().GetCustomDataByKey("framingRoofClearanceM")}})
                        print("CAPTURED", job["id"], flush=True)
                    except Exception as exc:
                        job.update({"status": "failed", "phase": phase, "error": f"{type(exc).__name__}: {exc}"})
                        print("FAILED", job["id"], job["error"], flush=True)
                    finally:
                        for cleanup in (lambda: annotator.detach() if annotator is not None else None,
                                        lambda: product.destroy() if product is not None else None):
                            try:
                                cleanup()
                            except Exception as exc:
                                job.setdefault("cleanup_errors", []).append(str(exc))
                        pause()
                        checkpoint(manifest, output)
            except Exception as exc:
                for job in jobs:
                    if job["status"] != "captured":
                        job.update({"status": "failed", "phase": phase, "error": f"{type(exc).__name__}: {exc}"})
                print("SCENE FAILED", scene_name, str(exc), flush=True)
                checkpoint(manifest, output)
            finally:
                pause()
                rep.orchestrator.wait_until_complete()
                context.close_stage()
                faulthandler.cancel_dump_traceback_later()
                watchdog = False
        manifest["status"] = "captured_pending_visual_review" if all(j["status"] == "captured" for j in manifest["jobs"]) else "capture_failures"
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        manifest.update({"status": "runtime_failed", "failure_phase": phase,
                         "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        print(manifest["error"], file=sys.stderr, flush=True)
    finally:
        if watchdog:
            faulthandler.cancel_dump_traceback_later()
        for job in manifest["jobs"]:
            if job["status"] == "running":
                job.update({"status": "failed", "phase": phase,
                            "error": "Capture interrupted before this view completed"})
        # Persist artifacts before shutdown: Kit can terminate the process while
        # closing, and completed captures must retain their provenance either way.
        try:
            from scripts.document_capture_gallery import build_gallery
            manifest["artifacts"] = build_gallery(manifest, output)
        except Exception as exc:
            manifest["gallery_error"] = str(exc)
        checkpoint(manifest, output)
        print("Capture status:", manifest["status"], "Visual review: pending.", flush=True)
        if timeline is not None:
            timeline.pause()
        if app is not None:
            app.close(exit_code=0 if manifest["status"] == "captured_pending_visual_review" else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("document", "expansion"), default="document",
                        help="Retained document tasks, expansions 95–107, or separately contributed tasks")
    parser.add_argument("--task", nargs="+", help="Task numbers/aliases within the selected scope")
    parser.add_argument("--gpu", type=int, help="Use one physical GPU index for rendering and physics")
    parser.add_argument("--layout", nargs="+", choices=("all", "initial", "A", "B", "C"), default=["all"])
    parser.add_argument("--camera", nargs="+", choices=("Overview", "TopDown"), default=["Overview", "TopDown"])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/isaac6_visual_review")
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=1000)
    parser.add_argument("--subframes", type=int, default=8)
    parser.add_argument("--warmup-frames", type=int, default=20)
    parser.add_argument("--load-timeout", type=float, default=180)
    parser.add_argument("--watchdog-timeout", type=float, default=180,
                        help="Hard per-scene timeout, including blocking Kit calls; completed captures stay saved")
    parser.add_argument("--dry-run", action="store_true", help="Validate/write a capture plan without importing or launching Isaac Sim")
    args = parser.parse_args()
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    if min(args.width, args.height, args.subframes, args.warmup_frames, args.load_timeout, args.watchdog_timeout) <= 0:
        parser.error("Render dimensions, frame counts and timeout must be positive")
    if "all" in args.layout and args.layout != ["all"]:
        parser.error("Use --layout all by itself")
    if len(set(args.layout)) != len(args.layout) or len(set(args.camera)) != len(args.camera):
        parser.error("Duplicate layouts/cameras are not supported")
    try:
        selector = select_document_tasks if args.scope == "document" else select_expansion_tasks
        tasks = selector(args.task)
        jobs = make_plan(tasks, args.layout, args.camera)
    except ValueError as exc:
        parser.error(str(exc))
    output = args.output.resolve() / (("plan-" if args.dry_run else "run-") + uuid.uuid4().hex[:12])
    output.mkdir(parents=True)
    manifest = {"schema_version": 1, "status": "planned" if args.dry_run else "starting",
                "scope": "Actual static Isaac Sim 6 RGB capture; visual review and physical task execution are separate",
                "visual_review_status": "pending", "task_count": len(tasks), "expected_capture_count": len(jobs),
                "settings": {k: v for k, v in vars(args).items() if k not in ("output", "task")}, "jobs": jobs}
    checkpoint(manifest, output)
    print(f"{len(tasks)} tasks, {len({j['scene'] for j in jobs})} layouts, {len(jobs)} views. Manifest: {output / 'manifest.json'}", flush=True)
    if args.dry_run:
        print("PLAN ONLY: Isaac Sim was not launched and no images were captured.", flush=True)
        return 0
    capture(manifest, output, args)
    return 0 if manifest["status"] == "captured_pending_visual_review" else 1


if __name__ == "__main__":
    raise SystemExit(main())
