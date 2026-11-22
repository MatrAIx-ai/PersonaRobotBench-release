#!/usr/bin/env python3
"""Replay measured NTU-derived G1 kinematics and audit Isaac/MuJoCo link FK.

The actual source has no verified timestamps. Playback timing is explicitly
nominal. No contact, balance, object interaction or task-success claim is made.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time
import traceback

from ntu_first_retarget import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retarget-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--scene-environment", type=Path,
                        help="Optional verified authored test environment; no physical task success claim")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Use an empty output directory; prior attempts are retained")
    source = json.loads(args.retarget_result.read_text())
    if (args.retarget_result.parent / "superseded.json").exists():
        parser.error("Superseded retarget attempt cannot be replayed as accepted output")
    if source["status"] != "PASS_KINEMATIC_RETARGET":
        parser.error("Retarget did not pass")
    if source.get("converged_frames") != source.get("source_frames"):
        parser.error("Every source frame must have converged IK")
    motion = Path(source["motion_file"])
    mjcf = Path(source["assets"]["prepared_mjcf"])
    if sha256(motion) != source["motion_sha256"] or sha256(mjcf) != source["assets"]["prepared_mjcf_sha256"]:
        parser.error("Motion/model hash mismatch")
    for asset in source["assets"]["meshes"]:
        if sha256(asset["file"]) != asset["sha256"]:
            parser.error("Robot mesh hash mismatch")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("ffmpeg required")
    import numpy as np
    data = np.load(motion, allow_pickle=False)
    count = len(data["source_frame_indices"])
    end = min(args.end_frame or count, count)
    if end < 2:
        parser.error("At least two frames required")
    fps = float(source["nominal_playback_fps"])
    output.mkdir(parents=True, exist_ok=True)
    report = {"status": "RUNNING", "engine": "Isaac Sim 6", "replay_kind": "kinematic_state_replay",
              "sample_id": source["sample_id"], "user_id": source["user_id"], "action": source["action"],
              "source_dataset": "ntu120", "source_frames": count, "requested_frames": end,
              "frames_written": 0, "robot_embodiment": source["robot"],
              "expected_actors": ["g1"],
              "source_timestamps_available": False, "nominal_playback_fps": fps,
              "timing_is_capture_timing": False, "source_skeleton_sha256": source["source_skeleton_sha256"],
              "retarget_result_sha256": sha256(args.retarget_result), "motion_sha256": sha256(motion),
              "mjcf_sha256": sha256(mjcf), "physics_feasibility_evaluated": False,
              "task_success_evaluated": False, "missing_targets": ["articulated fingers", "task-specific object state when applicable", "physical ground contact"],
              "limitations": source["limitations"]}
    from scene_pilot_attach import load_verified_plan, attach_verified_plan
    scene_plan = load_verified_plan(args.scene_environment, report)
    started = time.monotonic()
    app = encoder = None
    try:
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": True, "width": 960, "height": 720})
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
        rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb.attach([product])
        seg = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation_fast",
                                                init_params={"colorize": False}, device="cpu")
        seg.attach([product])
        SimulationManager.setup_simulation(dt=1 / fps, device="cpu")
        SimulationManager.enable_fabric(True)
        RenderingManager.set_dt(1 / fps)
        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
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
                    for _ in range(20):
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
                image = np.asarray(rgb.get_data())
                if image.shape[:2] != (720, 960):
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
                encoder.stdin.write(image.tobytes())
                evidence.write(json.dumps({"source_frame": int(data["source_frame_indices"][frame]),
                                           "errors": errors, "rendered_actor_pixels": {"g1": pixels}}) + "\n")
                report["frames_written"] += 1
                if frame % 30 == 0:
                    print(f"NTU G1 rendered {frame + 1}/{end}", flush=True)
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


if __name__ == "__main__":
    main()
