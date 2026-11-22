#!/usr/bin/env python3
"""Replay V2D dual Sharpa motion in standalone Isaac Sim 6 (without Isaac Lab).

The input is a real V2D ManoSharpa Parquet partition and the original URDFs.
This performs kinematic state replay and records simulator readback; it is not
a physics-policy evaluation or a new reconstruction. A single-DOF articulated
object requires its original complete URDF; its moving links are checked too.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
import traceback
import xml.etree.ElementTree as ET

from replay_v2d_motion import sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2d", type=Path, required=True)
    parser.add_argument("--motion-file", type=Path, required=True)
    parser.add_argument("--object-urdf", type=Path,
                        help="Original complete object URDF; required for articulated objects")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--scene-environment", type=Path,
                        help="Optional verified authored floor/table plan; does not enable actor physics")
    args = parser.parse_args()
    if min(args.width, args.height) < 16 or args.width % 2 or args.height % 2:
        parser.error("Video dimensions must be even numbers >= 16")
    if args.end_frame is not None and args.end_frame < 2:
        parser.error("At least two frames are required")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Use an empty output directory to exclude stale success evidence")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("ffmpeg must be on PATH")
    assets = args.v2d.resolve() / "robotic_grounding/source/robotic_grounding/robotic_grounding/assets"
    motion = args.motion_file.resolve()
    files = sorted(motion.rglob("*.parquet")) if motion.is_dir() else [motion]
    if not files or any(not p.is_file() for p in files):
        parser.error("No Parquet input found")
    import numpy as np
    import pyarrow.parquet as pq
    from scipy.spatial.transform import Rotation

    rows = pq.read_table(motion).to_pylist()
    if len(rows) != 1:
        parser.error("Provide exactly one sequence/robot partition")
    data = rows[0]
    scene_identity = {}
    if args.scene_environment is not None:
        from scene_pilot_attach import v2d_source_identity
        try:
            scene_identity = v2d_source_identity(data, files)
        except ValueError as exc:
            parser.error(str(exc))
    fps = float(data["fps"])
    count = len(data["robot_right_wrist_position"])
    end = count if args.end_frame is None else min(args.end_frame, count)
    if not math.isfinite(fps) or fps <= 0 or end < 2:
        parser.error("Invalid source timing")
    object_name = data["object_name"]
    mesh_paths = data["object_mesh_paths"]
    if not mesh_paths:
        parser.error("No object mesh assets")
    articulated = len(mesh_paths) > 1 or np.any(np.asarray(data.get("object_articulation", [])) != 0)
    if articulated and args.object_urdf is None:
        parser.error("Articulated objects require --object-urdf; refusing root-only replay")
    object_mesh = Path(mesh_paths[0])
    explicit_meshes = []
    if args.object_urdf:
        # Dataset loaders can serialize paths relative to their dataset root.
        # The explicitly supplied original URDF owns its asset references.
        urdf_root = args.object_urdf.resolve()
        for node in ET.parse(urdf_root).getroot().findall(".//mesh"):
            path = Path(node.attrib["filename"])
            explicit_meshes.append(path if path.is_absolute() else (urdf_root.parent / path).resolve())
        if not explicit_meshes:
            parser.error("Provided object URDF has no mesh geometry")
        object_mesh = explicit_meshes[0]
    elif not object_mesh.exists():
        # V2D example Parquets retain Docker paths; relocate by their assets suffix.
        parts = str(object_mesh).split("/assets/", 1)
        if len(parts) != 2:
            parser.error("Cannot relocate source object path")
        object_mesh = assets / parts[1]
    object_urdf = (args.object_urdf.resolve() if args.object_urdf
                   else object_mesh.with_name(object_mesh.stem + "_rigid.urdf"))
    urdfs = {side: assets / f"urdfs/sharpawave/{side}_sharpa_wave.urdf"
             for side in ("left", "right")}
    urdfs["object"] = object_urdf
    for path in [object_mesh, *explicit_meshes, *urdfs.values()]:
        if not path.is_file() or path.read_bytes()[:40].startswith(b"version https://git-lfs"):
            parser.error(f"Missing/unhydrated asset: {path}")
    arrays = {}
    for side in ("left", "right"):
        arrays[side] = {
            "position": np.asarray(data[f"robot_{side}_wrist_position"], dtype=np.float32),
            "quaternion": np.asarray(data[f"robot_{side}_wrist_wxyz"], dtype=np.float32),
            "joints": np.asarray(data[f"robot_{side}_finger_joints"], dtype=np.float32),
            "joint_names": data[f"{side}_robot_finger_joint_names"],
        }
    arrays["object"] = {
        "position": np.asarray(data["object_root_position"], dtype=np.float32),
        "quaternion": Rotation.from_rotvec(data["object_root_axis_angle"]).as_quat(scalar_first=True).astype(np.float32),
    }
    if articulated:
        moving = [joint for joint in ET.parse(object_urdf).getroot().findall("joint")
                  if joint.get("type") != "fixed"]
        if len(moving) != 1 or moving[0].get("type") not in ("revolute", "continuous"):
            parser.error("The source format provides one rotation DOF; require a matching URDF")
        arrays["object"].update(
            joints=np.asarray(data["object_articulation"], dtype=np.float32).reshape(-1, 1),
            joint_names=[moving[0].get("name")])
        object_link_names = data["object_body_names"]
        object_link_positions = np.asarray(data["object_body_position"], dtype=np.float32)
        object_link_wxyz = np.asarray(data["object_body_wxyz"], dtype=np.float32)
        if (object_link_positions.shape != (count, len(object_link_names), 3)
                or object_link_wxyz.shape != (count, len(object_link_names), 4)
                or not np.isfinite(object_link_positions).all()
                or not np.isfinite(object_link_wxyz).all()):
            parser.error("Articulated object needs a finite pose for every original link/frame")
    for name, actor in arrays.items():
        for key, values in actor.items():
            if key != "joint_names" and (len(values) != count or not np.isfinite(values).all()):
                parser.error(f"Invalid/unaligned {name}.{key} trajectory")
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "RUNNING", "engine": "Isaac Sim 6", "replay_kind": "kinematic_state_replay",
        "robot_embodiment": "dual Sharpa Wave floating hands", "object_name": object_name,
        "physics_feasibility_evaluated": False, "reconstruction_evaluated": False,
        "source_files": [{"path": str(p), "sha256": sha256(p)} for p in files],
        "urdfs": {k: {"path": str(p), "sha256": sha256(p)} for k, p in urdfs.items()},
        "source_frames": count, "requested_frames": end, "source_fps": fps, "frames_written": 0,
        "articulated_object": bool(articulated),
    }
    report.update(scene_identity)

    replay_prepared(args, arrays, urdfs, report, assets,
                    object_link_names=object_link_names if articulated else None,
                    object_link_positions=object_link_positions if articulated else None,
                    object_link_wxyz=object_link_wxyz if articulated else None)


def replay_prepared(args, arrays, urdfs, report, assets, *,
                    object_link_names=None, object_link_positions=None, object_link_wxyz=None):
    """Render validated original robot actors, including object-free gestures.

    Callers validate their own source representation; no missing actors or
    placeholder object geometry are introduced by this shared engine.
    """
    import numpy as np
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fps, count, end = report['source_fps'], report['source_frames'], report['requested_frames']
    articulated = report.get('articulated_object', False)
    object_name = report.get('object_name')
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg or set(arrays) != set(urdfs):
        raise ValueError('ffmpeg and matching actor/URDF names are required')
    report['expected_actors'] = sorted(arrays)
    from scene_pilot_attach import load_verified_plan, attach_verified_plan
    scene_plan = load_verified_plan(getattr(args, 'scene_environment', None), report)
    (output / 'replay_evidence.json').write_text(json.dumps(report, indent=2) + '\n')
    app = encoder = None
    started = time.monotonic()
    try:
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": True, "width": args.width, "height": args.height})
        import omni.kit.app
        manager = omni.kit.app.get_app().get_extension_manager()
        for extension in ("isaacsim.asset.importer.urdf", "isaacsim.core.experimental.prims",
                          "isaacsim.core.rendering_manager", "omni.replicator.core"):
            manager.set_extension_enabled_immediate(extension, True)
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.experimental.utils import stage as stage_utils
        from isaacsim.core.rendering_manager import RenderingManager, ViewportManager
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics

        converted = {}
        for name, urdf in urdfs.items():
            asset_dir = output / "converted_assets" / name
            asset_dir.mkdir(parents=True)
            cfg = URDFImporterConfig(urdf_path=str(urdf), usd_path=str(asset_dir),
                                     collision_from_visuals=False, merge_mesh=False,
                                     fix_base=False, joint_target_type="none",
                                     override_joint_stiffness=0.0, override_joint_damping=0.0)
            converted[name] = str(URDFImporter(cfg).import_urdf())
            print(f"[PersonaRobotBench] converted {name}: {converted[name]}", flush=True)
        stage_utils.create_new_stage()
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(root.GetPrim())
        actors = {}
        for name, usd in converted.items():
            path = f"/World/{name}"
            prim = stage_utils.add_reference_to_stage(usd_path=usd, path=path)
            # The 6.0 converter can select "physx" on a rigid-object asset
            # whose only authored physical variant is "physics". Select a
            # real variant explicitly before locating the rigid-body schema.
            physics_variants = stage.GetPrimAtPath(path).GetVariantSet("Physics")
            choices = physics_variants.GetVariantNames()
            if choices:
                selection = "physx" if "physx" in choices else "physics"
                if selection not in choices:
                    raise ValueError(f"No physical USD variant for {name}: {choices}")
                physics_variants.SetVariantSelection(selection)
            # Allow collision overrides below mesh instances in this replay
            # stage. Original USD/URDF assets remain untouched.
            for child in list(Usd.PrimRange(stage.GetPrimAtPath(path))):
                if child.IsInstance():
                    child.SetInstanceable(False)
            subtree = list(Usd.PrimRange(stage.GetPrimAtPath(path)))
            for child in subtree:
                if child.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False)
                if child.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxRigidBodyAPI.Apply(child).CreateDisableGravityAttr(True)
            if name == "object" and not articulated:
                rigid = [p for p in subtree if p.HasAPI(UsdPhysics.RigidBodyAPI)]
                if len(rigid) != 1:
                    raise ValueError(f"Expected one rigid object body, found {len(rigid)}")
                # A one-link URDF is a rigid object, not a robot articulation.
                rigid[0].RemoveAPI(UsdPhysics.ArticulationRootAPI)
                actors[name] = RigidPrim(str(rigid[0].GetPath()), reset_xform_op_properties=True)
            else:
                roots = [p for p in subtree if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
                if len(roots) != 1:
                    raise ValueError(f"Expected one {name} hand articulation, found {len(roots)}")
                actors[name] = Articulation(str(roots[0].GetPath()), reset_xform_op_properties=True)
            actors[name].set_world_poses(arrays[name]["position"][0], arrays[name]["quaternion"][0])
        attach_verified_plan(stage, scene_plan, report)
        support = assets / f"human_motion_data/ego_recon/reconstructed_stage/{object_name}_support.usda"
        if object_name is not None and support.is_file():
            stage_utils.add_reference_to_stage(usd_path=str(support), path="/World/Support")
        light = UsdLux.DomeLight.Define(stage, "/World/Light")
        light.CreateIntensityAttr(1400)
        # A dark studio background keeps the original white robot surfaces
        # readable even when no dataset support/table USD is available.
        light.CreateColorAttr(Gf.Vec3f(0.08, 0.10, 0.14))
        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(2200)
        camera = UsdGeom.Camera.Define(stage, "/World/Camera")
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))
        camera.CreateFocalLengthAttr(24.0)
        has_link_cloud = any("link_positions" in a for a in arrays.values())
        cloud = np.concatenate([a.get("link_positions", a["position"]).reshape(-1, 3)
                                for a in arrays.values()])
        center = (cloud.min(axis=0) + cloud.max(axis=0)) / 2
        # Gesture roots do not bound extended fingers. If an adapter supplies
        # original-URDF link FK, frame every link over the entire sequence and
        # include an explicit mesh margin beyond the link origins.
        extent = float(np.linalg.norm(cloud.max(axis=0) - cloud.min(axis=0)))
        distance = max((extent + 0.20) * 2.3, 0.95) if has_link_cloud else max(extent * 1.6, 0.85)
        eye = center + distance * np.array([-0.6, -0.8, 0.55])
        ViewportManager.set_camera_view(camera, eye=eye, target=center)
        report.update(camera_eye=eye.tolist(), camera_target=center.tolist(), camera_focal_length_mm=24.0)
        report["camera_framing"] = ("all original-URDF link origins, 0.20 m extent margin, conservative 2.3 multiplier"
                                    if has_link_cloud else "actor root trajectory bounds")
        product = rep.create.render_product(str(camera.GetPath()), (args.width, args.height))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb.attach([product])
        segmentation = rep.AnnotatorRegistry.get_annotator(
            "instance_id_segmentation_fast", init_params={"colorize": False}, device="cpu")
        segmentation.attach([product])
        SimulationManager.setup_simulation(dt=1 / fps, device="cpu")
        SimulationManager.enable_fabric(True)
        RenderingManager.set_dt(1 / fps)
        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        app.update()
        for _ in range(5):
            RenderingManager.render()
        indices = {name: actors[name].get_dof_indices(sample["joint_names"])
                   for name, sample in arrays.items() if "joints" in sample}
        if articulated:
            object_link_indices = [actors["object"].link_names.index(name) for name in object_link_names]
        video = output / "replay.mp4"
        encoder = subprocess.Popen([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{args.width}x{args.height}", "-r", str(fps), "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(video),
        ], stdin=subprocess.PIPE)
        maximum_errors = {"position_m": 0.0, "quaternion_component": 0.0, "joint_rad": 0.0}
        maximum_visible_pixels = {name: 0 for name in actors}
        visible_centroids = {name: [] for name in actors}
        previous = None
        maximum_frame_change = 0.0
        with (output / "frame_evidence.jsonl").open("w") as evidence:
            for frame in range(end):
                if not app.is_running():
                    raise RuntimeError("Isaac stopped before sequence completion")
                for name, actor in actors.items():
                    sample = arrays[name]
                    actor.set_world_poses(sample["position"][frame], sample["quaternion"][frame])
                    actor.set_velocities([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
                    if "joints" in sample:
                        actor.set_dof_positions(sample["joints"][frame], dof_indices=indices[name])
                        actor.set_dof_velocities([0.0])
                SimulationManager.get_physics_simulation_view().update_articulations_kinematic()
                if SimulationManager.is_fabric_enabled():
                    import omni.physxfabric
                    omni.physxfabric.get_physx_fabric_interface().update(0.0, 0.0)
                RenderingManager.render()
                if frame == 0:
                    for _ in range(20):
                        RenderingManager.render()
                state = {"source_frame": frame, "actors": {}}
                for name, actor in actors.items():
                    pos, quat = actor.get_world_poses()
                    pos, quat = pos.numpy()[0], quat.numpy()[0]
                    wanted = arrays[name]
                    pe = float(np.abs(pos - wanted["position"][frame]).max())
                    qe = float(min(np.abs(quat - wanted["quaternion"][frame]).max(),
                                   np.abs(quat + wanted["quaternion"][frame]).max()))
                    je = 0.0
                    if "joints" in wanted:
                        joints = actor.get_dof_positions(dof_indices=indices[name]).numpy()[0]
                        je = float(np.abs(joints - wanted["joints"][frame]).max())
                    if not np.isfinite([pe, qe, je]).all():
                        raise RuntimeError("Non-finite state readback")
                    for key, error in zip(maximum_errors, (pe, qe, je)):
                        maximum_errors[key] = max(maximum_errors[key], error)
                    state["actors"][name] = {"position": pos.tolist(), "orientation_wxyz": quat.tolist(),
                                             "position_error_m": pe, "quaternion_error": qe, "joint_error_rad": je}
                    if "link_names" in wanted:
                        # Optional independent original-URDF/MJCF FK evidence
                        # from hand-only adapters; verify physical links too.
                        link_indices = [actor.link_names.index(link) for link in wanted["link_names"]]
                        link_states = actor._physics_articulation_view.get_link_transforms().numpy()[0][link_indices]
                        positions, wxyz = link_states[:, :3], link_states[:, [6, 3, 4, 5]]
                        pe = float(np.abs(positions - wanted["link_positions"][frame]).max())
                        qe = float(np.minimum(np.abs(wxyz - wanted["link_wxyz"][frame]).max(axis=-1),
                                              np.abs(wxyz + wanted["link_wxyz"][frame]).max(axis=-1)).max())
                        if not np.isfinite([pe, qe]).all() or max(pe, qe) > 1e-3:
                            raise RuntimeError(f"Robot physical-link FK mismatch: {name}, {pe} m / {qe}")
                        maximum_errors["position_m"] = max(maximum_errors["position_m"], pe)
                        maximum_errors["quaternion_component"] = max(maximum_errors["quaternion_component"], qe)
                        state["actors"][name]["link_fk"] = {"link_count": len(link_indices),
                            "maximum_position_error_m": pe, "maximum_quaternion_error": qe}
                if articulated:
                    # PhysX link transforms use xyz + xyzw; compare every
                    # moving part against the loader's independent MuJoCo FK.
                    links = actors["object"]._physics_articulation_view.get_link_transforms().numpy()[0]
                    positions = links[object_link_indices, :3]
                    wxyz = links[object_link_indices][:, [6, 3, 4, 5]]
                    pe = float(np.abs(positions - object_link_positions[frame]).max())
                    qe = float(np.minimum(np.abs(wxyz - object_link_wxyz[frame]).max(axis=-1),
                                          np.abs(wxyz + object_link_wxyz[frame]).max(axis=-1)).max())
                    if not np.isfinite([pe, qe]).all() or max(pe, qe) > 1e-3:
                        raise RuntimeError(f"Articulated object link FK mismatch: {pe} m / {qe}")
                    maximum_errors["position_m"] = max(maximum_errors["position_m"], pe)
                    maximum_errors["quaternion_component"] = max(maximum_errors["quaternion_component"], qe)
                    state["object_link_fk"] = {"names": object_link_names,
                        "maximum_position_error_m": pe, "maximum_quaternion_error": qe}
                image = np.asarray(rgb.get_data())
                if image.size == 0 or image.shape[:2] != (args.height, args.width):
                    raise RuntimeError("Isaac renderer returned no valid RGB image")
                image = np.ascontiguousarray(image[:, :, :3], dtype=np.uint8)
                segmented = segmentation.get_data()
                label_map = segmented["info"]["idToLabels"]
                mask_ids = np.asarray(segmented["data"])
                visibility = {}
                for name in actors:
                    ids = [int(key) for key, label in label_map.items()
                           if str(label).startswith(f"/World/{name}/")]
                    ys, xs = np.where(np.isin(mask_ids, ids))
                    pixels = int(len(xs))
                    maximum_visible_pixels[name] = max(maximum_visible_pixels[name], pixels)
                    visibility[name] = pixels
                    if pixels:
                        visible_centroids[name].append([float(xs.mean()), float(ys.mean())])
                state["rendered_actor_pixels"] = visibility
                if frame == 0:
                    (output / "first_frame_instance_labels.json").write_text(json.dumps(label_map, indent=2) + "\n")
                if previous is not None:
                    maximum_frame_change = max(maximum_frame_change, float(np.abs(image.astype(float) - previous).mean()))
                previous = image.astype(float)
                encoder.stdin.write(image.tobytes())
                evidence.write(json.dumps(state) + "\n")
                report["frames_written"] += 1
                if (frame + 1) % 60 == 0:
                    print(f"[PersonaRobotBench] rendered {frame + 1}/{end} source frames", flush=True)
        encoder.stdin.close()
        if encoder.wait(timeout=60):
            raise RuntimeError("ffmpeg encoding failed")
        encoder = None
        report.update(maximum_state_errors=maximum_errors, maximum_adjacent_frame_change=maximum_frame_change,
                      video=str(video), video_sha256=sha256(video), converted_assets=converted,
                      maximum_rendered_actor_pixels=maximum_visible_pixels,
                      full_sequence_replayed=(end == count))
        centroid_spans = {name: float(np.linalg.norm(np.ptp(centroids, axis=0))) if centroids else 0.0
                          for name, centroids in visible_centroids.items()}
        report["rendered_actor_centroid_span_pixels"] = centroid_spans
        if max(maximum_errors.values()) > 1e-3 or maximum_frame_change == 0:
            raise RuntimeError("Replay state readback mismatch or constant video")
        if min(maximum_visible_pixels.values()) < 10 or max(centroid_spans.values()) < 0.5:
            raise RuntimeError("Rendered robot/object visibility or motion verification failed")
        stage.GetRootLayer().Export(str(output / "replay_scene.usda"))
        timeline.stop()
        report["status"] = "PASS"
        (output / "replay.success").write_text("Kinematic supplied-actor replay completed; see replay_evidence.json\n")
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
