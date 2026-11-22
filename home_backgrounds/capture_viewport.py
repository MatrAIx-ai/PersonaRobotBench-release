"""Static RGB capture using the viewport buffer, without Replicator orchestration."""
import asyncio
import ctypes
import faulthandler
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.inspect_document_tasks import checkpoint, digest


def capture(manifest, output, args):
    app = timeline = context = None
    watchdog = False
    phase = "simulator_startup"
    try:
        # Cover native startup too: a Carbonite import can stall before any
        # scene opens, when the per-scene watchdog is not yet armed.
        faulthandler.dump_traceback_later(args.watchdog_timeout, exit=True)
        watchdog = True
        # Query before SDK startup: spawning a subprocess from a large Kit
        # process can temporarily duplicate its RSS and trip a memory guard.
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10)
            gpu_query = {"exit_code": gpu.returncode, "stdout": gpu.stdout.strip(), "stderr": gpu.stderr.strip()}
        except (OSError, subprocess.TimeoutExpired) as error:
            gpu_query = {"error": str(error)}
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True, "renderer": args.renderer,
                             "width": args.viewport_width, "height": args.viewport_height,
                             "anti_aliasing": args.anti_aliasing, "samples_per_pixel_per_frame": args.samples,
                             "display_options": 1024,
                             "disable_viewport_updates": False, "fast_shutdown": True})
        import carb.settings
        import numpy as np
        from PIL import Image
        import omni.timeline
        import omni.usd
        from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_buffer
        from isaacsim.core.rendering_manager import RenderingManager
        from isaacsim.core.version import get_version
        from pxr import Usd, UsdGeom, UsdPhysics

        version = get_version()
        if len(version) != 8 or str(version[2]) != "6":
            raise RuntimeError(f"Isaac Sim 6 is required; runtime returned {version!r}")
        manifest["runtime"] = {
            "version": version[0] + ("-" + version[1] if version[1] else "") + ("+" + version[7] if version[7] else ""),
            "version_fields": dict(zip(("core", "prerelease", "major", "minor", "patch", "pretag", "prebuild", "buildtag"), version)),
            "physics_steps": 0, "capture_backend": "viewport_rgb_buffer",
        }
        manifest["runtime"]["gpu_query"] = gpu_query
        settings = carb.settings.get_settings()
        settings.set_bool("/app/player/playSimulations", False)
        settings.set_bool("/rtx/hydra/supportMultiTickRate", True)
        context = omni.usd.get_context()
        timeline = omni.timeline.get_timeline_interface()
        aa_keys = ("/rtx/post/aa/op", "/rtx/post/dlss/execMode", "/rtx-transient/dlssg/enabled",
                   "/rtx-transient/post/aa/limitedOps", "/rtx/pathtracing/spp",
                   "/rtx/pathtracing/totalSpp", "/rtx/pathtracing/optixDenoiser/enabled")

        def pause():
            timeline.pause()
            timeline.set_auto_update(False)
            timeline.commit_silently()

        def render_settings():
            settings.set("/rtx/rendermode", args.renderer)
            if args.anti_aliasing not in (3, 4):
                settings.set_bool("/rtx-transient/post/aa/limitedOps", False)
            settings.set_int("/rtx/post/aa/op", args.anti_aliasing)
            settings.set_int("/rtx/post/dlss/execMode", args.dlss_mode)
            settings.set_bool("/rtx-transient/dlssg/enabled", False)

        def clean_viewport(viewport):
            # Isaac Sim 6 viewport/window/legacy.py maps bit 10 to scene
            # meshes. A zero mask hides the scene as well as the overlays.
            settings.set_int("/persistent/app/viewport/displayOptions", 1024)
            prefix = f"/persistent/app/viewport/{viewport.id}/"
            options = {"guide/axis/visible": False, "guide/grid/visible": False,
                       "guide/selection/visible": False, "guide/boundingBox/visible": False,
                       "hud/visible": False, "scene/meshes/visible": True}
            for name, visible in options.items():
                settings.set_bool(prefix + name, visible)
            settings.set_bool("/app/viewport/grid/enabled", False)
            settings.set_bool("/app/viewport/outline/enabled", False)
            context.get_selection().clear_selected_prim_paths()
            return prefix, options

        def camera_values(stage, camera):
            matrix = UsdGeom.XformCache().GetLocalToWorldTransform(camera.GetPrim())
            return {"focal_length_mm": camera.GetFocalLengthAttr().Get(),
                    "horizontal_aperture": camera.GetHorizontalApertureAttr().Get(),
                    "vertical_aperture": camera.GetVerticalApertureAttr().Get(),
                    "world_transform": [[float(matrix[i][j]) for j in range(4)] for i in range(4)],
                    "framing": "authored camera unchanged",
                    "authored_framing": camera.GetPrim().GetCustomDataByKey("framing"),
                    "framing_excluded_geometry": camera.GetPrim().GetCustomDataByKey("framingExcludedGeometry"),
                    "framing_roof_clearance_m": camera.GetPrim().GetCustomDataByKey("framingRoofClearanceM")}

        pause()
        render_settings()
        manifest["runtime"]["anti_aliasing_settings"] = {key: settings.get(key) for key in aa_keys}
        for job in manifest["jobs"]:
            started = time.monotonic()
            job["status"] = "running"
            checkpoint(manifest, output)
            phase = "stage_loading"
            try:
                faulthandler.dump_traceback_later(args.watchdog_timeout, exit=True)
                watchdog = True
                pause()
                print(f"OPEN task {job['task_id']} {job['folder']} / {job['layout']}", flush=True)
                if not context.open_stage(str(ROOT / job["scene"])):
                    raise RuntimeError("Unable to open " + job["scene"])
                stage = context.get_stage()
                if stage is None or stage.GetCompositionErrors():
                    raise RuntimeError("Invalid USD composition")
                stage.SetEditTarget(stage.GetSessionLayer())
                camera = UsdGeom.Camera(stage.GetPrimAtPath(job["camera"]))
                if not camera:
                    raise RuntimeError("Missing authored camera " + job["camera"])
                camera_before = camera_values(stage, camera)
                viewport = get_active_viewport()
                if viewport is None:
                    raise RuntimeError("No active viewport is available for RGB capture")
                viewport.camera_path = job["camera"]
                viewport.resolution = (args.width, args.height)
                viewport.updates_enabled = True
                viewport_prefix, viewport_options = clean_viewport(viewport)
                render_settings()
                before = timeline.get_current_time()
                warmups = max(30, args.warmup_frames)
                for _ in range(warmups):
                    RenderingManager.render()
                deadline = time.monotonic() + args.load_timeout
                while context.get_stage_loading_status()[2] > 0:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Scene assets did not finish loading")
                    RenderingManager.render()
                robot = stage.GetPrimAtPath("/World/Robot")
                if not robot or sum(prim.IsA(UsdPhysics.RevoluteJoint) for prim in Usd.PrimRange(robot)) != 43:
                    raise RuntimeError("Expected the G1 with 43 revolute joints")
                layers = {}
                for layer in stage.GetUsedLayers():
                    if layer.realPath:
                        path = Path(layer.realPath).resolve()
                        key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
                        layers[key] = digest(path)
                print("ASSETS READY", job["scene"], flush=True)
                phase = "viewport_rgb_capture"
                received = {}

                def on_capture(buffer, size, width, height, pixel_format):
                    try:
                        if (width, height) != (args.width, args.height) or size != width * height * 4:
                            raise ValueError(f"Unexpected viewport buffer dimensions: {width}x{height}, {size} bytes")
                        if str(pixel_format) != "TextureFormat.RGBA8_UNORM":
                            raise ValueError("Unexpected viewport pixel format: " + str(pixel_format))
                        capsule_pointer = ctypes.pythonapi.PyCapsule_GetPointer
                        capsule_pointer.restype = ctypes.c_void_p
                        capsule_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
                        pointer = capsule_pointer(buffer, None)
                        if not pointer:
                            raise ValueError("Viewport returned an empty buffer pointer")
                        # Copy while the callback owns the capsule; never retain
                        # a view into renderer-owned memory after returning.
                        data = ctypes.string_at(pointer, size)
                        received["pixels"] = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)[:, :, :3].copy()
                        received["format"] = str(pixel_format)
                    except Exception as error:
                        received["error"] = error

                print("CAPTURING", job["id"], "via viewport buffer", flush=True)
                request = capture_viewport_to_buffer(viewport, on_capture)
                future = asyncio.ensure_future(request.wait_for_result())
                deadline = time.monotonic() + args.load_timeout
                capture_frames = 0
                while not future.done() or not received:
                    if future.done():
                        future.result()
                    if "error" in received:
                        raise received["error"]
                    if time.monotonic() > deadline:
                        future.cancel()
                        raise TimeoutError("Viewport RGB callback did not complete")
                    RenderingManager.render()
                    capture_frames += 1
                capture_result = future.result()
                if "error" in received:
                    raise received["error"]
                pixels = received["pixels"]
                after = timeline.get_current_time()
                aa = {key: settings.get(key) for key in aa_keys}
                observed = {"renderer": settings.get("/rtx/rendermode"), **aa}
                job["observed_render_settings"] = observed
                observed_viewport = {name: settings.get(viewport_prefix + name) for name in viewport_options}
                observed_viewport["display_options"] = settings.get("/persistent/app/viewport/displayOptions")
                if any(observed_viewport[name] != value for name, value in viewport_options.items()):
                    raise RuntimeError("Viewport overlay visibility changed during capture")
                if observed["renderer"] != args.renderer or aa["/rtx-transient/dlssg/enabled"] is not False:
                    raise RuntimeError("Viewport render settings changed")
                if args.renderer == "RealTimePathTracing" and (aa["/rtx/post/aa/op"] != args.anti_aliasing or
                        (args.anti_aliasing == 3 and aa["/rtx/post/dlss/execMode"] != args.dlss_mode)):
                    raise RuntimeError("Viewport antialiasing settings changed")
                if abs(after - before) > 1e-9 or timeline.is_playing() or settings.get_as_bool("/app/player/playSimulations"):
                    raise RuntimeError("Physics or timeline advanced during static viewport capture")
                if camera_values(stage, camera) != camera_before:
                    raise RuntimeError("Authored camera framing changed during viewport capture")
                spatial_std = pixels.std(axis=(0, 1))
                if float(spatial_std.max()) < 3:
                    debug = output / "debug" / Path(job["image"]).name
                    debug.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(pixels).save(debug)
                    job["debug_image"] = str(debug.relative_to(output))
                    raise RuntimeError("Viewport RGB is blank or nearly spatially constant")
                if digest(ROOT / job["scene"]) != job["scene_sha256"]:
                    raise RuntimeError("Source scene changed since planning")
                for name, expected in {**layers, **manifest.get("external_texture_hashes", {})}.items():
                    path = Path(name) if Path(name).is_absolute() else ROOT / name
                    if digest(path) != expected:
                        raise RuntimeError("Source layer or background texture changed during capture: " + name)
                destination = output / job["image"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pixels).save(destination)
                job.update({"status": "captured", "image_sha256": digest(destination),
                            "source_layer_hashes": layers, "resolution": [args.width, args.height],
                            "renderer": observed["renderer"], "anti_aliasing_settings": aa,
                            "native_resolution_requested": args.native_resolution,
                            "capture_backend": "viewport_rgb_buffer", "capture_buffer_format": received["format"],
                            "viewport_display_settings": observed_viewport,
                            "capture_result": capture_result, "viewport_warmup_frames": warmups,
                            "viewport_capture_frames": capture_frames, "viewport_resolution": list(viewport.resolution),
                            "physics_steps": 0, "physics_warmup_steps": 0, "timeline_before": before, "timeline_after": after,
                            "spatial_std_rgb": spatial_std.tolist(), "automated_nonblank_check": "passed",
                            "camera_settings": camera_before, "elapsed_seconds": round(time.monotonic() - started, 3)})
                print("CAPTURED", job["id"], flush=True)
            except Exception as error:
                job.update({"status": "failed", "phase": phase, "error": f"{type(error).__name__}: {error}"})
                print("FAILED", job["id"], job["error"], flush=True)
            finally:
                pause()
                checkpoint(manifest, output)
                context.close_stage()
                faulthandler.cancel_dump_traceback_later()
                watchdog = False
        manifest["status"] = "captured_pending_visual_review" if all(job["status"] == "captured" for job in manifest["jobs"]) else "capture_failures"
    except (Exception, KeyboardInterrupt, SystemExit) as error:
        manifest.update({"status": "runtime_failed", "failure_phase": phase,
                         "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
        print(manifest["error"], file=sys.stderr, flush=True)
    finally:
        if watchdog:
            faulthandler.cancel_dump_traceback_later()
        for job in manifest["jobs"]:
            if job["status"] == "running":
                job.update({"status": "failed", "phase": phase, "error": "Viewport capture interrupted"})
        try:
            from scripts.document_capture_gallery import build_gallery
            manifest["artifacts"] = build_gallery(manifest, output)
        except Exception as error:
            manifest["gallery_error"] = str(error)
        checkpoint(manifest, output)
        print("Capture status:", manifest["status"], "Visual review: pending.", flush=True)
        if timeline is not None:
            timeline.pause()
        if app is not None:
            app.close(exit_code=0 if manifest["status"] == "captured_pending_visual_review" else 1)
