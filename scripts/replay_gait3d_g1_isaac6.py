#!/usr/bin/env python3
"""Replay Gait3D-derived G1 kinematics with independent Isaac/MuJoCo FK checks.

The rendering loop follows the existing NTU G1 runner; NTU ingestion and metadata
are not invoked or relabeled. Released predictions, nominal display timing and
fixed-root placement remain explicit, with no physical walking-success claim.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import numpy as np

from gait3d_g1_retarget import sha256, sequence_identity, validate_source, verified_assets


def load_retarget(report_path, end_frame=None):
    report_path = Path(report_path).resolve()
    source = json.loads(report_path.read_text())
    if (report_path.parent / "superseded.json").exists():
        raise ValueError("Superseded retarget output cannot be replayed as accepted")
    if source.get("source_dataset") != "gait3d" or source.get("status") != "PASS_KINEMATIC_RETARGET":
        raise ValueError("Require a passing Gait3D kinematic retarget report")
    count = source.get("source_frames")
    if type(count) is not int or count < 2 or source.get("converged_frames") != count:
        raise ValueError("Every source frame must have converged IK")
    end = count if end_frame is None else end_frame
    if type(end) is not int or not 2 <= end <= count:
        raise ValueError("end-frame must be between 2 and the source frame count")
    fps = source.get("nominal_playback_fps")
    if type(fps) not in (float, int) or not np.isfinite(fps) or not 1 <= fps <= 120:
        raise ValueError("Require finite nominal display fps between 1 and 120")
    if source.get("timing_is_capture_timing") is not False or source.get("source_timestamps_available") is not False:
        raise ValueError("This route requires explicit nominal timing without capture timestamps")
    for path_key, hash_key in (("motion_file", "motion_sha256"), ("source_motion_file", "source_motion_sha256"),
                               ("source_sequence_index", "source_sequence_index_sha256")):
        if sha256(source[path_key]) != source[hash_key]:
            raise ValueError(f"Hash mismatch: {path_key}")
    descriptor = json.loads(Path(source["source_sequence_index"]).read_text())
    sample_id, user_id = sequence_identity(descriptor, count)
    if (sample_id, user_id) != (source["sample_id"], source["user_id"]):
        raise ValueError("Retarget identity does not match the original sequence index")
    mjcf, _ = verified_assets(report_path)
    with np.load(source["source_motion_file"], allow_pickle=False) as archive:
        released = validate_source(archive)
    with np.load(source["motion_file"], allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}
    for key, length in (("joint_names", 29), ("link_names", None)):
        names = data[key]
        if (names.ndim != 1 or names.dtype.kind not in "US" or not len(names)
                or any(not str(name) for name in names) or len(set(names.tolist())) != len(names)
                or (length is not None and len(names) != length)):
            raise ValueError(f"Invalid replay {key}")
    shapes = {"root_position_m": (count, 3), "root_quaternion_wxyz": (count, 4),
              "joint_positions_rad": (count, 29), "fk_link_positions_m": (count, len(data["link_names"]), 3),
              "fk_link_quaternions_wxyz": (count, len(data["link_names"]), 4)}
    for key, shape in shapes.items():
        value = data[key]
        if value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
            raise ValueError(f"Invalid replay shape/finite values: {key}")
        if "quaternion" in key and not np.allclose(np.linalg.norm(value, axis=-1), 1, rtol=0, atol=1e-5):
            raise ValueError(f"Replay quaternions must be normalized: {key}")
    if not np.array_equal(data["source_frame_indices"], released["frame_indices"]):
        raise ValueError("Original source frame identities must survive retargeting")
    if len(released["frame_indices"]) != count or not np.array_equal(data["source_frame_indices"], source["source_frame_indices"]):
        raise ValueError("Source frame count/index report mismatch")
    if not np.allclose(data["root_position_m"], data["root_position_m"][:1], atol=0, rtol=0):
        raise ValueError("This Gait3D route requires fixed display-root translation")
    report = {"status": "RUNNING", "engine": "Isaac Sim 6", "replay_kind": "kinematic_state_replay",
              "sample_id": source["sample_id"], "user_id": source["user_id"], "action": source["action"],
              "source_dataset": "gait3d", "source_kind": source["source_kind"],
              "source_frames": count, "requested_frames": end, "frames_written": 0,
              "robot_embodiment": source["robot"], "expected_actors": ["g1"],
              "source_timestamps_available": False, "nominal_playback_fps": float(fps),
              "timing_is_capture_timing": False, "source_frame_indices": source["source_frame_indices"],
              "source_frame_gaps": source["source_frame_gaps"],
              "source_sequence_index_sha256": source["source_sequence_index_sha256"],
              "source_motion_sha256": source["source_motion_sha256"],
              "retarget_result_sha256": sha256(report_path), "motion_sha256": source["motion_sha256"],
              "mjcf_sha256": source["assets"]["prepared_mjcf_sha256"],
              "physics_feasibility_evaluated": False, "task_success_evaluated": False,
              "primary_metric": {"status": "NOT_EVALUATED", "value": None},
              "root_position_rule": source["root_position_rule"], "display_alignment_rule": source["display_alignment_rule"],
              "limitations": source["limitations"]}
    return data, report, mjcf


def render(args, data, report, mjcf, ffmpeg):
    from scene_pilot_attach import load_verified_plan, attach_verified_plan
    scene_plan = load_verified_plan(getattr(args, "scene_environment", None), report)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fps, count, end = report["nominal_playback_fps"], report["source_frames"], report["requested_frames"]
    started = time.monotonic()
    app = encoder = None
    try:
        from isaacsim import SimulationApp
        app = SimulationApp({
            "headless": True, "width": 960, "height": 720,
            "renderer": "PathTracing", "samples_per_pixel_per_frame": 64,
            "anti_aliasing": 2, "denoiser": True, "active_gpu": args.gpu,
            "physics_gpu": args.gpu, "multi_gpu": False, "limit_cpu_threads": 4,
            "extra_args": ["--/app/vulkan=true", "--/renderer/multiGpu/enabled=false",
                           "--/renderer/asyncInit=false"],
        })
        import omni.kit.app
        manager = omni.kit.app.get_app().get_extension_manager()
        for extension in ("isaacsim.asset.importer.mjcf", "isaacsim.core.experimental.prims",
                          "isaacsim.core.rendering_manager", "omni.replicator.core"):
            manager.set_extension_enabled_immediate(extension, True)
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig
        from isaacsim.core.experimental.prims import Articulation
        from isaacsim.core.experimental.utils import stage as stage_utils
        from isaacsim.core.rendering_manager import RenderingManager, ViewportManager
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics
        asset_dir = output / "converted_assets"
        asset_dir.mkdir()
        cfg = MJCFImporterConfig(mjcf_path=str(mjcf), usd_path=str(asset_dir), import_scene=False,
                                 merge_mesh=False, fix_base=False, joint_target_type="none",
                                 collision_from_visuals=False, allow_self_collision=False)
        usd = str(MJCFImporter(cfg).import_mjcf())
        report["converted_usd"] = usd
        stage_utils.create_new_stage()
        app.reset_render_settings()
        import carb
        settings=carb.settings.get_settings()
        settings.set("/rtx-transient/post/aa/limitedOps",False)
        settings.set("/rtx/post/motionblur/enabled",False)
        settings.set("/omni/replicator/captureMotionBlur",False)
        report["render_settings"]={k:settings.get(k) for k in ["/rtx/rendermode","/rtx/post/aa/op","/rtx/pathtracing/spp","/rtx/pathtracing/optixDenoiser/enabled"]}
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        stage_utils.add_reference_to_stage(usd_path=usd, path="/World/G1")
        prim = stage.GetPrimAtPath("/World/G1")
        variants = prim.GetVariantSet("Physics")
        choices = variants.GetVariantNames()
        if choices:
            selection = "physx" if "physx" in choices else "physics"
            if selection not in choices:
                raise ValueError(f"No PhysX variant: {choices}")
            variants.SetVariantSelection(selection)
        for child in list(Usd.PrimRange(prim)):
            if child.IsInstance():
                child.SetInstanceable(False)
        subtree = list(Usd.PrimRange(prim))
        for child in subtree:
            if child.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False)
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(child).CreateDisableGravityAttr(True)
            if child.HasAPI(UsdPhysics.DriveAPI, "angular"):
                drive = UsdPhysics.DriveAPI(child, "angular")
                drive.CreateStiffnessAttr(0)
                drive.CreateDampingAttr(0)
        roots = [p for p in subtree if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        if len(roots) != 1:
            raise ValueError(f"Expected one G1 articulation; got {[str(p.GetPath()) for p in roots]}")
        robot = Articulation(str(roots[0].GetPath()), reset_xform_op_properties=True)
        robot.set_world_poses(data["root_position_m"][0], data["root_quaternion_wxyz"][0])
        attach_verified_plan(stage, scene_plan, report)
        light = UsdLux.DomeLight.Define(stage, "/World/Light")
        light.CreateIntensityAttr(1400)
        light.CreateColorAttr(Gf.Vec3f(.08, .10, .14))
        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(2200)
        camera = UsdGeom.Camera.Define(stage, "/World/Camera")
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100))
        camera.CreateFocalLengthAttr(28)
        cloud = data["fk_link_positions_m"]
        center = (cloud.min(axis=(0, 1)) + cloud.max(axis=(0, 1))) / 2
        center[2] += .12
        # Show the participant-facing front with a small side offset.
        from scipy.spatial.transform import Rotation
        forward = Rotation.from_quat(data["root_quaternion_wxyz"][0], scalar_first=True).as_matrix()[:, 0]
        sideways = Rotation.from_quat(data["root_quaternion_wxyz"][0], scalar_first=True).as_matrix()[:, 1]
        # G1 head/feet meshes extend beyond the link-origin cloud. Leave
        # generous full-body margins; visibility is checked on rendered RGB.
        eye = center + 3.2 * forward - .9 * sideways + [.0, .0, .35]
        ViewportManager.set_camera_view(camera, eye=eye, target=center)
        report.update(camera_eye=eye.tolist(), camera_target=center.tolist())
        product = rep.create.render_product(str(camera.GetPath()), (960, 720))
        rgb = rep.AnnotatorRegistry.get_annotator("LdrColor", device="cpu")
        rgb.attach([product])
        seg = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation_fast",
                                                init_params={"colorize": False}, device="cpu")
        seg.attach([product])
        SimulationManager.setup_simulation(dt=1 / fps, device="cpu")
        SimulationManager.enable_fabric(True)
        RenderingManager.set_dt(1 / fps)
        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        timeline.set_auto_update(False)
        app.update()
        for _ in range(5):
            RenderingManager.render()
        indices = robot.get_dof_indices(data["joint_names"].tolist())
        link_indices = [robot.link_names.index(name) for name in data["link_names"].tolist()]
        report.update(isaac_joint_names=list(robot.dof_names), isaac_link_names=list(robot.link_names))
        video = output / "replay.mp4"
        encoder = subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x720", "-r", str(fps), "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(video)], stdin=subprocess.PIPE)
        maximum = {"joint_rad": 0., "link_position_m": 0., "link_quaternion_component": 0.}
        visible = []
        centroids = []
        margins = []
        previous = None
        change = 0.
        with (output / "frame_evidence.jsonl").open("w") as evidence:
            for frame in range(end):
                robot.set_world_poses(data["root_position_m"][frame], data["root_quaternion_wxyz"][frame])
                robot.set_velocities([0., 0., 0.], [0., 0., 0.])
                robot.set_dof_positions(data["joint_positions_rad"][frame], dof_indices=indices)
                robot.set_dof_velocities([0.])
                SimulationManager.get_physics_simulation_view().update_articulations_kinematic()
                if SimulationManager.is_fabric_enabled():
                    import omni.physxfabric
                    omni.physxfabric.get_physx_fabric_interface().update(0., 0.)
                RenderingManager.render()
                if frame == 0:
                    for _ in range(5):
                        RenderingManager.render()
                joints = robot.get_dof_positions(dof_indices=indices).numpy()[0]
                links = robot._physics_articulation_view.get_link_transforms().numpy()[0][link_indices]
                q = links[:, [6, 3, 4, 5]]
                wanted = data["fk_link_quaternions_wxyz"][frame]
                errors = {"joint_rad": float(np.max(np.abs(joints - data["joint_positions_rad"][frame]))),
                          "link_position_m": float(np.max(np.abs(links[:, :3] - data["fk_link_positions_m"][frame]))),
                          "link_quaternion_component": float(np.minimum(np.max(np.abs(q - wanted), axis=-1),
                                                                         np.max(np.abs(q + wanted), axis=-1)).max())}
                if not np.isfinite(list(errors.values())).all() or max(errors.values()) > 1e-3:
                    raise ValueError(f"Independent link FK/readback mismatch at frame {frame}: {errors}")
                for key, value in errors.items():
                    maximum[key] = max(maximum[key], value)
                for _ in range(4):
                    RenderingManager.render()
                image = np.asarray(rgb.get_data())
                if image.shape[:2] != (720, 960) or image.dtype != np.uint8:
                    raise ValueError("Invalid rendered RGB")
                image = np.ascontiguousarray(image[:, :, :3], dtype=np.uint8)
                segmentation = seg.get_data()
                labelmap = segmentation["info"]["idToLabels"]
                labels = [int(k) for k, v in labelmap.items() if str(v).startswith("/World/G1/")]
                ys, xs = np.where(np.isin(segmentation["data"], labels))
                pixels = int(len(xs))
                visible.append(pixels)
                if pixels:
                    centroids.append([float(xs.mean()), float(ys.mean())])
                    margins.append(int(min(xs.min(), 959 - xs.max(), ys.min(), 719 - ys.max())))
                    if margins[-1] < 2:
                        raise ValueError(f"Robot touches image border at frame {frame}; widen camera")
                if pixels < 100:
                    raise ValueError(f"G1 not visible at frame {frame}: {pixels} pixels")
                if previous is not None:
                    change = max(change, float(np.abs(image.astype(float) - previous).mean()))
                previous = image.astype(float)
                if frame in {0, end // 2, end - 1}:
                    from PIL import Image
                    snapshot = output / f"frame_{frame:04d}.png"
                    Image.fromarray(image).save(snapshot)
                    report.setdefault("captures", []).append({
                        "frame": frame, "path": snapshot.name, "sha256": sha256(snapshot),
                        "source_frame": int(data["source_frame_indices"][frame]),
                    })
                encoder.stdin.write(image.tobytes())
                evidence.write(json.dumps({"source_frame": int(data["source_frame_indices"][frame]),
                                           "errors": errors, "rendered_actor_pixels": {"g1": pixels}}) + "\n")
                report["frames_written"] += 1
                if frame % 30 == 0:
                    print(f"Gait3D G1 rendered {frame + 1}/{end}", flush=True)
        encoder.stdin.close()
        if encoder.wait(timeout=60):
            raise RuntimeError("ffmpeg failed")
        encoder = None
        if change == 0:
            raise ValueError("Constant rendered sequence")
        report.update(status="PASS", maximum_state_errors=maximum, minimum_g1_visible_pixels=min(visible),
                      maximum_adjacent_frame_change=change, full_sequence_replayed=end == count,
                      maximum_rendered_actor_pixels={"g1": max(visible)},
                      minimum_robot_border_margin_pixels=min(margins),
                      rendered_actor_centroid_span_pixels={"g1": float(np.linalg.norm(np.ptp(centroids, axis=0)))},
                      video=str(video), video_sha256=sha256(video))
        stage.GetRootLayer().Export(str(output / "replay_scene.usda"))
        timeline.stop()
        (output / "replay.success").write_text("G1 kinematic state replay; no physical task success claim.\n")
    except BaseException as exc:
        report.update(status="FAIL", error_type=type(exc).__name__, error=str(exc))
        traceback.print_exc()
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        (output / "replay_evidence.json").write_text(json.dumps(report, indent=2) + "\n")
        if encoder is not None:
            if encoder.stdin and not encoder.stdin.closed:
                encoder.stdin.close()
            encoder.wait(timeout=60)
        if app is not None:
            app.close(exit_code=0 if report["status"] == "PASS" else 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retarget-result", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--scene-environment", type=Path,
                        help="Optional verified authored test environment; no physical walking success claim")
    args = parser.parse_args(argv)
    if args.gpu < 0:
        parser.error("gpu must be nonnegative")
    try:
        if args.output is not None and args.output.exists() and any(args.output.iterdir()):
            raise ValueError("Use an empty output directory; prior attempts are retained")
        if not args.validate_only and args.output is None:
            raise ValueError("Rendering requires --output")
        data, report, mjcf = load_retarget(args.retarget_result, args.end_frame)
        if args.validate_only:
            report["status"] = "VALIDATED_FOR_KINEMATIC_REPLAY"
            print(json.dumps(report, indent=2))
            return
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise ValueError("ffmpeg is required for rendering")
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    render(args, data, report, mjcf, ffmpeg)


if __name__ == "__main__":
    main()
