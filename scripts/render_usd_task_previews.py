"""Render actual task USD with OpenUSD Storm and an offscreen EGL context.

This avoids Kit startup and physics. It uses the installed OpenUSD imaging
engine, authored scene geometry and overview camera. It is not an Isaac RTX
capture or a robot completion demonstration.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class EGLContext:
    """Small OpenGL 4.5 pbuffer; no Qt, Xvfb or PyOpenGL dependency."""

    def __init__(self):
        self.egl = ctypes.CDLL("libEGL.so.1")
        integer, pointer = ctypes.c_int, ctypes.c_void_p
        signatures = {
            "eglGetDisplay": ([pointer], pointer),
            "eglInitialize": ([pointer, ctypes.POINTER(integer), ctypes.POINTER(integer)], integer),
            "eglBindAPI": ([ctypes.c_uint], integer),
            "eglChooseConfig": ([pointer, ctypes.POINTER(integer), ctypes.POINTER(pointer), integer, ctypes.POINTER(integer)], integer),
            "eglCreatePbufferSurface": ([pointer, pointer, ctypes.POINTER(integer)], pointer),
            "eglCreateContext": ([pointer, pointer, pointer, ctypes.POINTER(integer)], pointer),
            "eglMakeCurrent": ([pointer, pointer, pointer, pointer], integer),
            "eglDestroyContext": ([pointer, pointer], integer),
            "eglDestroySurface": ([pointer, pointer], integer),
            "eglTerminate": ([pointer], integer),
            "eglGetError": ([], ctypes.c_uint),
            "eglGetProcAddress": ([ctypes.c_char_p], pointer),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.egl, name)
            function.argtypes, function.restype = arguments, result
        major, minor = integer(), integer()
        display = self.egl.eglGetDisplay(None)
        if not display or not self.egl.eglInitialize(display, ctypes.byref(major), ctypes.byref(minor)):
            address = self.egl.eglGetProcAddress(b"eglGetPlatformDisplayEXT")
            if not address:
                raise RuntimeError("EGL has no default or surfaceless display")
            get_platform_display = ctypes.CFUNCTYPE(pointer, ctypes.c_uint, pointer, ctypes.POINTER(integer))(address)
            display = get_platform_display(0x31DD, None, None)
            if not display or not self.egl.eglInitialize(display, ctypes.byref(major), ctypes.byref(minor)):
                raise RuntimeError(f"EGL initialization failed: {self.egl.eglGetError():#x}")
        self.display = display
        if not self.egl.eglBindAPI(0x30A2):
            raise RuntimeError("EGL OpenGL API unavailable")
        attributes = (integer * 15)(0x3033, 1, 0x3040, 8, 0x3024, 8, 0x3023, 8, 0x3022, 8, 0x3021, 8, 0x3025, 24, 0x3038)
        config, count = pointer(), integer()
        if not self.egl.eglChooseConfig(display, attributes, ctypes.byref(config), 1, ctypes.byref(count)) or count.value < 1:
            raise RuntimeError("No EGL OpenGL pbuffer configuration")
        surface_attributes = (integer * 5)(0x3057, 64, 0x3056, 64, 0x3038)
        self.surface = self.egl.eglCreatePbufferSurface(display, config, surface_attributes)
        context_attributes = (integer * 7)(0x3098, 4, 0x30FB, 5, 0x30FD, 2, 0x3038)
        self.context = self.egl.eglCreateContext(display, config, None, context_attributes)
        if not self.surface or not self.context or not self.egl.eglMakeCurrent(display, self.surface, self.surface, self.context):
            raise RuntimeError(f"EGL OpenGL 4.5 context failed: {self.egl.eglGetError():#x}")
        gl = ctypes.CDLL("libGL.so.1")
        gl.glGetString.argtypes, gl.glGetString.restype = [ctypes.c_uint], ctypes.c_char_p
        self.version = gl.glGetString(0x1F02).decode()
        self.renderer = gl.glGetString(0x1F01).decode()

    def close(self):
        self.egl.eglMakeCurrent(self.display, None, None, None)
        self.egl.eglDestroyContext(self.display, self.context)
        self.egl.eglDestroySurface(self.display, self.surface)
        self.egl.eglTerminate(self.display)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--include-backup", action="store_true",
                        help="Explicitly allow a package outside the public benchmark")
    parser.add_argument("--layout", default="all")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--width", default=960, type=int)
    parser.add_argument("--height", default=640, type=int)
    args = parser.parse_args()
    if min(args.width, args.height) < 1:
        parser.error("Image dimensions must be positive")
    from scripts.task_registry import resolve_task
    from pxr import Usd, UsdAppUtils, UsdGeom, UsdLux, UsdPhysics

    try:
        folder = resolve_task(args.task)
    except KeyError:
        from scripts.task_registry import BACKUP_TASKS, STANDALONE_BACKUP_TASKS
        rows = BACKUP_TASKS + STANDALONE_BACKUP_TASKS if args.include_backup else []
        candidates = {str(number): folder for number, _, folder in rows}
        candidates.update({alias: folder for _, alias, folder in rows})
        candidates.update({folder: folder for _, _, folder in rows})
        if args.task not in candidates:
            parser.error("Unknown public task; backup packages require --include-backup")
        folder = candidates[args.task]
    from scripts.repository_paths import repository_path
    task_root = repository_path(Path("tasks") / folder, ROOT)
    config = json.loads((task_root / "config/task.json").read_text())
    personas = json.loads((task_root / "config/personas.json").read_text())
    layouts = ["initial", *personas] if args.layout == "all" else [args.layout]
    if any(layout != "initial" and layout not in personas for layout in layouts):
        parser.error("Unknown persona layout")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    gl = EGLContext()
    manifest = {"schema_version": 1, "scope": "Actual static task geometry rendered with OpenUSD Storm; no Isaac RTX or robot completion claim",
                "task_id": config["task_id"], "folder": folder, "renderer": "HdStormRendererPlugin",
                "capture_backend": "OpenUSD.FrameRecorder.EGL", "OpenGL_version": gl.version,
                "OpenGL_renderer": gl.renderer, "physics_steps": 0, "captures": {}}
    path = output / "usd_capture_manifest.json"
    recorder = None
    try:
        for layout in layouts:
            scene = task_root / "scenes" / (folder + "_g1.usda" if layout == "initial" else "goal_" + layout + ".usda")
            scene_hash = digest(scene)
            stage = Usd.Stage.Open(str(scene))
            if not stage or stage.GetCompositionErrors():
                raise RuntimeError("Invalid composed USD scene")
            robot = stage.GetPrimAtPath("/World/Robot")
            if not robot or sum(p.IsA(UsdPhysics.RevoluteJoint) for p in Usd.PrimRange(robot)) != 43:
                raise RuntimeError("The complete G1 did not load")
            camera_path = "/World/Cameras/Overview"
            camera = UsdGeom.Camera(stage.GetPrimAtPath(camera_path))
            if not camera:
                raise RuntimeError("No authored overview camera")
            matrix = UsdGeom.XformCache().GetLocalToWorldTransform(camera.GetPrim())
            stage.SetEditTarget(stage.GetSessionLayer())
            camera.CreateVerticalApertureAttr().Set(camera.GetHorizontalApertureAttr().Get() * args.height / args.width)
            # Isaac's authored light intensities target RTX exposure. Storm's
            # simple lighting uses a different scale. Only the session layer is
            # adjusted; geometry, task sources and authored files stay intact.
            lighting_overrides = []
            for prim in stage.Traverse():
                light = UsdLux.LightAPI(prim)
                if light and light.GetIntensityAttr():
                    authored = light.GetIntensityAttr().Get()
                    if authored is not None:
                        light.GetIntensityAttr().Set(float(authored) * 0.001)
                        lighting_overrides.append({"prim": str(prim.GetPath()), "authored_intensity": authored,
                                                   "render_intensity": float(authored) * 0.001})
            image = output / ("usd_initial.png" if layout == "initial" else f"usd_goal_{layout}.png")
            recorder = UsdAppUtils.FrameRecorder("HdStormRendererPlugin", True)
            recorder.SetImageWidth(args.width)
            recorder.SetCameraLightEnabled(True)
            recorder.SetColorCorrectionMode("sRGB")
            if not recorder.Record(stage, camera, Usd.TimeCode.Default(), str(image)):
                raise RuntimeError("OpenUSD frame recording failed")
            if digest(scene) != scene_hash:
                raise RuntimeError("Rendering changed the source scene")
            layers = {str(Path(layer.realPath).resolve().relative_to(ROOT)): digest(layer.realPath)
                      for layer in stage.GetUsedLayers() if layer.realPath and Path(layer.realPath).resolve().is_relative_to(ROOT)}
            manifest["captures"][layout] = {
                "task_id": config["task_id"], "folder": folder, "layout": layout,
                "scene": str(scene.relative_to(ROOT)), "scene_sha256": scene_hash,
                "source_layer_hashes": layers, "image": str(image.relative_to(ROOT)) if image.is_relative_to(ROOT) else str(image),
                "image_sha256": digest(image), "resolution": [args.width, args.height],
                "camera": camera_path, "camera_world_transform": [[float(matrix[i][j]) for j in range(4)] for i in range(4)],
                "camera_focal_length_mm": camera.GetFocalLengthAttr().Get(),
                "camera_framing": "Authored view transform and horizontal aperture; session-only vertical aperture adjusted to output aspect ratio",
                "lighting": "Session-only scene light intensity scale 0.001 for Storm plus OpenUSD FrameRecorder camera light",
                "lighting_overrides": lighting_overrides,
                "renderer": "HdStormRendererPlugin", "physics_steps": 0,
                "status": "captured", "visual_review_status": "pending",
            }
            path.write_text(json.dumps(manifest, indent=2) + "\n")
            print(json.dumps({"captured": folder, "layout": layout, "image": str(image), "manifest": str(path)}), flush=True)
            recorder = None
            del stage
        manifest["status"] = "captured"
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    finally:
        recorder = None
        import gc
        gc.collect()
        gl.close()


if __name__ == "__main__":
    main()
