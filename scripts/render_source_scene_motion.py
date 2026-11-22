#!/usr/bin/env python3
"""Replay existing robot tracks with geometry estimated from their exact source RGB.

The source surface is partial and has holes. No room completion, replacement
furniture, physical success or calibrated depth is implied by successful render.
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
from scipy.spatial.transform import Rotation

from scene_motion_tracks import load_motion_tracks, bind_tracks, sha256
from render_reference_motion import close_render_resources, persist_report_before_app_close, verify_exported_animation


def camera_pose(geometry):
    rotation = np.asarray(geometry['camera_to_replay_rotation'], float)
    translation = np.asarray(geometry['camera_to_replay_translation'], float)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError('Invalid source camera coordinate convention')
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8) or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError('Source camera convention must be a proper rotation')
    # OpenCV right/down/forward to USD camera right/up/backward.
    return np.r_[translation, Rotation.from_matrix(rotation @ np.diag([1., -1., -1.])).as_quat()]


def look_at(eye, target, up):
    backward = eye - target
    backward /= np.linalg.norm(backward)
    right = np.cross(up, backward)
    right /= np.linalg.norm(right)
    vertical = np.cross(backward, right)
    return np.r_[eye, Rotation.from_matrix(np.stack((right, vertical, backward), axis=1)).as_quat()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry-evidence', type=Path, required=True)
    parser.add_argument('--humanoid-evidence', type=Path,
                        help='Verified new humanoid retarget bound to the same source motion; diagnostic kinematics only')
    parser.add_argument('--scene-object-evidence', type=Path,
                        help='Optional explicit path to the static-object export already bound by geometry evidence')
    parser.add_argument('--inspect-scene-objects', action='store_true',
                        help='Also capture a labelled isolated-table inspection; requires bound scene objects')
    parser.add_argument('--completion-evidence', type=Path,
                        help='Separate explicitly inferred scene-completion layer; never source ground truth')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--orbit-frames', type=int, default=60)
    parser.add_argument('--actor-light-intensity', type=float, default=300.)
    args = parser.parse_args()
    if min(args.width, args.height) < 240 or args.width % 2 or args.height % 2:
        parser.error('Require even dimensions >=240')
    if not 0 <= args.orbit_frames <= 120 or not shutil.which('ffmpeg'):
        parser.error('Require ffmpeg and 0 to 120 view-inspection frames')
    if not np.isfinite(args.actor_light_intensity) or not 0 < args.actor_light_intensity <= 3000:
        parser.error('Actor display light intensity must be in (0, 3000]')
    geometry = json.loads(args.geometry_evidence.read_text())
    if geometry['status'] != 'PASS_SOURCE_VISIBLE_GEOMETRY_EXPORT':
        raise ValueError('Require a source-bound geometry export')
    for asset in geometry['source_artifacts'].values():
        if sha256(asset['path']) != asset['sha256']:
            raise ValueError('Source geometry input changed')
    if sha256(geometry['usd']) != geometry['usd_sha256']:
        raise ValueError('Source geometry USD changed')
    objects = object_ref = None
    bound_objects = geometry.get('scene_object_evidence')
    if args.scene_object_evidence and not bound_objects:
        raise ValueError('Scene objects must already be bound by the geometry export')
    if bound_objects:
        object_path = Path(bound_objects['path']).resolve()
        if (sha256(object_path) != bound_objects['sha256']
                or (args.scene_object_evidence and args.scene_object_evidence.resolve() != object_path)):
            raise ValueError('Scene-object evidence differs from the bound geometry export')
        # Read metadata here, but defer USD composition validation until Kit
        # starts: importing pip pxr first conflicts with Kit's bundled USD ABI.
        objects = json.loads(object_path.read_text())
        object_ref = {'path':str(object_path), 'sha256':sha256(object_path)}
    if args.inspect_scene_objects and objects is None:
        raise ValueError('Object inspection requires a verified source-scene object export')
    if args.inspect_scene_objects and args.completion_evidence:
        raise ValueError('Inspect source objects separately from the inferred completion layer')
    completion = completion_ref = None
    if args.completion_evidence:
        completion = json.loads(args.completion_evidence.read_text())
        completion_ref = {'path':str(args.completion_evidence.resolve()),
                          'sha256':sha256(args.completion_evidence)}
        expected = {'path':str(args.geometry_evidence.resolve()), 'sha256':sha256(args.geometry_evidence)}
        if (completion.get('status') != 'PASS_AUTHORED_SCENE_COMPLETION'
                or completion.get('source_geometry_evidence') != expected):
            raise ValueError('Completion must bind this exact unchanged observed geometry export')
    replay = geometry['source_artifacts']['accepted_replay']['path']
    tracks = load_motion_tracks(replay)
    humanoid = None
    if args.humanoid_evidence:
        from humanoid_source_retarget import load_humanoid_tracks
        original_tracks = tracks
        tracks = load_humanoid_tracks(args.humanoid_evidence)
        humanoid = {'path': str(args.humanoid_evidence.resolve()),
                    'sha256': sha256(args.humanoid_evidence)}
        if (tracks.frame_count != original_tracks.frame_count
                or not np.isclose(tracks.fps, original_tracks.fps, rtol=0, atol=1e-9)
                or not np.array_equal(tracks.source_frame_indices, original_tracks.source_frame_indices)):
            raise ValueError('Humanoid motion must retain accepted source rows and playback timing')
        if (tracks.source_timestamps_seconds is None) != (original_tracks.source_timestamps_seconds is None):
            raise ValueError('Humanoid source timestamps differ in availability')
        if (tracks.source_timestamps_seconds is not None
                and not np.array_equal(tracks.source_timestamps_seconds, original_tracks.source_timestamps_seconds)):
            raise ValueError('Humanoid source timestamps changed')
    for key in ('dataset', 'sample_id', 'user_id', 'semantic_action', 'source_motion_sha256'):
        if geometry[key] != tracks.metadata[key]:
            raise ValueError('Motion/geometry binding differs: ' + key)
    intrinsics = geometry['intrinsics']
    if args.width * intrinsics['height'] != args.height * intrinsics['width']:
        parser.error('Render aspect ratio must match original RGB and intrinsics')
    if not np.allclose([intrinsics['cx'], intrinsics['cy']],
                       [intrinsics['width']/2, intrinsics['height']/2], atol=1e-6):
        raise ValueError('Off-center cameras require an explicitly verified aperture-offset adapter')
    repaired_motion = bool(tracks.metadata.get('derived_motion_corrected', False))
    if repaired_motion and not tracks.metadata.get('hand_repair_evidence'):
        raise ValueError('Corrected motion must identify its bound repair evidence')
    pose = camera_pose(geometry)
    frames = sorted({0, tracks.frame_count//2, tracks.frame_count-1}) if args.preview else list(range(tracks.frame_count))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    path = output/'render_evidence.json'
    report = dict(status='RUNNING', dataset=geometry['dataset'], sample_id=geometry['sample_id'],
        user_id=geometry['user_id'], semantic_action=geometry['semantic_action'],
        geometry_evidence=str(args.geometry_evidence.resolve()), geometry_evidence_sha256=sha256(args.geometry_evidence),
        environment_kind=('source_visible_plus_authored_completion' if completion else 'source_visible_predicted_surface'),
        unrelated_reference_room_used=False,
        completion_evidence=completion_ref, authored_hidden_geometry_added=completion is not None,
        complete_room_reconstructed=False, source_motion_modified=False, motion_placement=np.eye(4).tolist(),
        humanoid_retarget_evidence=humanoid, rendered_motion_is_new_retarget=humanoid is not None,
        scene_object_evidence=object_ref,
        static_scene_object_status=objects['table']['proxy_status'] if objects else None,
        derived_motion_corrected=repaired_motion,
        derived_object_motion_corrected=bool(tracks.metadata.get('derived_object_motion_corrected', False)),
        hand_repair_evidence=tracks.metadata.get('hand_repair_evidence'),
        source_motion_modified_field_scope='Original source files; derived robot motion changes are reported separately.',
        original_source_files_modified=False,
        camera_pose_xyzw=pose.tolist(), camera_intrinsics=intrinsics,
        camera_calibration='MoGe estimate and accepted replay camera-axis convention, not measured calibration',
        source_frames=tracks.frame_count, source_fps=tracks.fps, frames_written=0,
        rendered_source_offsets=frames, source_frame_indices=tracks.source_frame_indices[frames].tolist(),
        source_frame_indices_kind='Accepted motion row indices; consult the bound motion provenance for original video timestamps',
        static_surface_source_frame=geometry['source_frame'],
        physics_evaluated=False, primary_metric=geometry['primary_metric'],
        authored_actor_light_intensity=args.actor_light_intensity,
        limitations=([('Observed source layer only: '+s) for s in geometry['limitations']]
                     +completion['limitations'] if completion else geometry['limitations'])+[
            ('Robot motion includes the separately documented repair; corrected robot targets are not new measured human ground truth.'
             if repaired_motion else 'Existing robot retargeting/alignment errors are preserved.'),
            'Source surfaces carry captured RGB appearance; authored illumination for robot actors is not estimated scene lighting.'])
    if completion:
        extended = [r for r in completion['regions']
                    if r['selection'].get('extended_hypothesis_authorized')]
        report['completion_extrapolation'] = [
            {'region':r['name'], 'maximum_distance_from_visible_support_m':
                r['selection']['maximum_selected_support_distance_m'],
             'uncertainty':'HIGH', 'hidden_surface_accuracy_verified':False}
            for r in extended]
        report['limitations'].append(
            'Any inherited "near visible plane support" wording does not apply to the extended floor hypothesis. '
            'Its actual maximum distance is recorded separately; near-support plane residuals do not validate hidden distant geometry. '
            'Continuous floor without hidden furniture is an authored assumption.')
    path.write_text(json.dumps(report, indent=2)+'\n')
    app = cap = encoder = None
    started = time.monotonic()
    try:
        from isaacsim import SimulationApp
        app = SimulationApp({'headless':True, 'width':args.width, 'height':args.height,
            'renderer':'RealTimePathTracing', 'multi_gpu':False,
            'extra_args':['--enable','isaacsim.replicator.nurec_utils','--/renderer/multiGpu/enabled=false']})
        import carb
        import omni.replicator.core as rep
        from pxr import Gf, Usd, UsdGeom, UsdLux
        if object_ref:
            from source_scene_objects import load_scene_object_evidence
            objects = load_scene_object_evidence(object_path, args.geometry_evidence)
        if completion_ref:
            from complete_source_scene import load_completion_evidence
            completion = load_completion_evidence(args.completion_evidence, args.geometry_evidence)
        from PIL import Image
        from isaacsim.replicator.nurec_utils.usd_utils import open_stage
        from isaacsim.replicator.nurec_utils.render import RenderTargetFactory, CameraRenderer
        scene_path = output/'source_motion_scene.usda'
        stage = Usd.Stage.CreateNew(str(scene_path))
        world = UsdGeom.Xform.Define(stage, '/World').GetPrim()
        stage.SetDefaultPrim(world)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        stage.SetTimeCodesPerSecond(tracks.fps)
        stage.SetFramesPerSecond(tracks.fps)
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(tracks.frame_count-1)
        source_root = UsdGeom.Xform.Define(stage, '/World/SourceScene').GetPrim()
        source_root.GetReferences().AddReference(geometry['usd'])
        if completion:
            completion_root = UsdGeom.Xform.Define(stage, '/World/SceneCompletion').GetPrim()
            completion_root.GetReferences().AddReference(completion['completion_usd']['path'])
        camera = UsdGeom.Camera.Define(stage, '/World/Camera')
        aperture = 20.955
        focal = aperture * intrinsics['fx'] / intrinsics['width']
        camera.CreateHorizontalApertureAttr(aperture)
        camera.CreateVerticalApertureAttr(focal*intrinsics['height']/intrinsics['fy'])
        camera.CreateFocalLengthAttr(focal)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100))
        camera.CreateShutterOpenAttr(0.)
        camera.CreateShutterCloseAttr(0.)
        light = UsdLux.DomeLight.Define(stage, '/World/ActorDisplayLight')
        light.CreateIntensityAttr(args.actor_light_intensity)
        light.CreateColorAttr(Gf.Vec3f(1., 1., 1.))
        actor_root = UsdGeom.Xform.Define(stage, '/World/Actors').GetPrim()
        roots = {}
        for name, actor in tracks.actors.items():
            prim_path = '/World/Actors/'+name
            prim = UsdGeom.Xform.Define(stage, prim_path).GetPrim()
            prim.GetReferences().AddReference(str(actor.converted_usd))
            variants = prim.GetVariantSet('Physics')
            if variants.GetVariantNames():
                choice = next((s for s in ('physx', 'physics') if s in variants.GetVariantNames()), None)
                if choice is None:
                    raise ValueError('Unsupported actor physics variant')
                variants.SetVariantSelection(choice)
            roots[name] = prim_path
        stage.GetRootLayer().Save()
        stage = open_stage(str(scene_path))
        stage.SetEditTarget(stage.GetRootLayer())
        animator = bind_tracks(stage, tracks, actor_roots=roots, scene_transform_4x4=np.eye(4))
        if humanoid:
            report['humanoid_metadata'] = tracks.metadata
            report['limitations'].append(
                'Full-body robot IK and wrist-mounted hands are a new custom embodiment retarget; rendering does not prove balance, grasp or physical contact.')
            for name, actor in tracks.actors.items():
                hidden = actor.provenance.get('hidden_visual_link_names', [])
                if not isinstance(hidden, list) or any(link not in actor.link_names for link in hidden):
                    raise ValueError('Invalid replaced stock-hand visual link list')
                for link in hidden:
                    UsdGeom.Imageable(stage.GetPrimAtPath(animator.prim_paths[name][link])).MakeInvisible()
                tokens = actor.provenance.get('hidden_visual_prim_name_tokens', [])
                if (not isinstance(tokens, list) or len(tokens) != len(set(tokens))
                        or any(token not in {'left_rubber_hand', 'right_rubber_hand'} for token in tokens)):
                    raise ValueError('Only explicitly replaced G1 stock palm visuals may be hidden')
                for token in tokens:
                    matches = [prim for prim in Usd.PrimRange(stage.GetPrimAtPath(roots[name]))
                               if prim.GetName() == token and UsdGeom.Imageable(prim)]
                    # Converted assets may repeat a visual name on its parent
                    # Xform and contained mesh. Hide their single outer subtree.
                    outer = [prim for prim in matches if not any(
                        prim != other and prim.GetPath().HasPrefix(other.GetPath()) for other in matches)]
                    if len(outer) != 1 or str(outer[0].GetPath()) in animator.prim_paths[name].values():
                        raise ValueError('Replacement stock palm must identify one non-body visual subtree: '
                                         + repr([str(p.GetPath()) for p in matches]))
                    UsdGeom.Imageable(outer[0]).MakeInvisible()
        settings = carb.settings.get_settings()
        settings.set('/rtx/post/dlss/execMode', 2)
        settings.set('/rtx/dlss/frameGeneration', False)
        target = RenderTargetFactory(False, resolution=(args.width, args.height)).create(
            stage, 'source_scene_motion', camera_path='/World/Camera')
        animator.apply_frame(0)
        cap = CameraRenderer.open(stage, 'source_scene_motion', app, target,
                                  warmup_steps=64, force_identity_exposure=False)
        def render(frame, view=pose):
            settings.set('/rtx-transient/post/dlss/forceParamReset', True)
            rep.orchestrator.set_next_rt_subframes(16)
            rgb = cap.render_at_pose(view.tolist(), time_code=float(frame))
            if rgb is None or rgb.shape != (args.height, args.width, 3):
                raise RuntimeError('Source-scene renderer produced invalid RGB')
            return np.ascontiguousarray(rgb, dtype=np.uint8)
        for _ in range(3):
            first = render(0)
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/Actors')).MakeInvisible()
        no_actors = render(0)
        Image.fromarray(no_actors).save(output/'source_view_without_actors.png')
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/Actors')).MakeVisible()
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/SourceScene')).MakeInvisible()
        no_source = render(0)
        Image.fromarray(no_source).save(output/'source_view_without_surface.png')
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/SourceScene')).MakeVisible()
        first = render(0)
        Image.fromarray(first).save(output/'source_view_with_actors.png')
        if completion:
            # Pixel contribution of the explicit hypothesis, without changing
            # the actor, observed layer or camera. This is not accuracy evidence.
            layer = UsdGeom.Imageable(stage.GetPrimAtPath('/World/SceneCompletion'))
            layer.MakeInvisible()
            without_completion = render(0)
            Image.fromarray(without_completion).save(output/'without_completion.png')
            layer.MakeVisible()
            first = render(0)
            delta = np.abs(first.astype(float)-without_completion).max(-1)
            report['completion_visibility_control'] = {
                'pixels_changed_gt20':int((delta>20).sum()),
                'scope':'Contribution of an inferred surface, not recovered hidden ground truth'}
            if (delta>20).sum() < 100:
                raise RuntimeError('Completion layer contributed too few visible pixels')
        actor_delta = np.abs(first.astype(float)-no_actors.astype(float)).max(-1)
        report['negative_controls'] = {'actor_pixels_changed_gt20':int((actor_delta>20).sum()),
            'source_surface_mean_abs_rgb_change':float(np.abs(first.astype(float)-no_source).mean()),
            'scope':'Visibility contributions, not geometry accuracy or task success'}
        if (actor_delta>20).sum() < 100 or report['negative_controls']['source_surface_mean_abs_rgb_change'] < 3:
            raise RuntimeError('Source surface or robot actors are not visible')
        def start_encoder(filename, fps):
            return subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n',
                '-f','rawvideo','-pix_fmt','rgb24','-s',f'{args.width}x{args.height}','-r',str(fps),'-i','pipe:0',
                '-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',
                str(output/filename)], stdin=subprocess.PIPE)
        encoder = start_encoder('source_view_replay.mp4', tracks.fps)
        with (output/'frame_evidence.jsonl').open('w') as stream:
            for frame in frames:
                errors = animator.apply_frame(frame, bake_time_sample=True)
                rgb = render(frame)
                encoder.stdin.write(rgb.tobytes())
                if frame in {0, tracks.frame_count//2, tracks.frame_count-1}:
                    Image.fromarray(rgb).save(output/f'frame_{frame:06d}.png')
                stream.write(json.dumps({'source_frame':frame,'usd_time_code':frame,'errors':errors})+'\n')
                report['frames_written'] += 1
                if report['frames_written']%60==0:
                    print(f"FRAME {report['frames_written']}/{len(frames)}", flush=True)
        encoder.stdin.close()
        if encoder.wait(timeout=45):
            raise RuntimeError('Source-view encoder failed')
        encoder = None
        if args.orbit_frames:
            # Small authored camera excursion shows real mesh parallax and holes.
            # It is a geometry inspection, not a recovered capture trajectory.
            animator.apply_frame(0)
            center = np.mean([a.positions[0].mean(0) for a in tracks.actors.values()], axis=0)
            basis = Rotation.from_quat(pose[3:]).as_matrix()
            up, right = basis[:,1], basis[:,0]
            encoder = start_encoder('surface_view_inspection.mp4', 30)
            views = []
            for i, phase in enumerate(np.linspace(0, 2*np.pi, args.orbit_frames)):
                eye = pose[:3] + .18*np.sin(phase)*right
                view = look_at(eye, center, up)
                rgb = render(0, view)
                encoder.stdin.write(rgb.tobytes())
                views.append(view.tolist())
                if i == args.orbit_frames//4:
                    Image.fromarray(rgb).save(output/'oblique_view.png')
            encoder.stdin.close()
            if encoder.wait(timeout=45):
                raise RuntimeError('View-inspection encoder failed')
            encoder = None
            report['view_inspection'] = {'frames':args.orbit_frames,'fps':30,'camera_poses_xyzw':views,
                'actor_frame_held':0,'authored_camera_path':True,'source_geometry_unchanged':True}
        if args.inspect_scene_objects:
            from inspect_source_scene_objects import inspect_table
            animator.apply_frame(0)
            inspection = inspect_table(stage, objects, render, pose, output, args.width, args.height)
            inspection['video_sha256'] = sha256(inspection['video'])
            report['scene_object_inspection'] = inspection
            # Temporary deactivation recomposes the actors and invalidates old
            # Usd prim handles. Rebind before final pose/export validation.
            animator = bind_tracks(stage, tracks, actor_roots=roots, scene_transform_4x4=np.eye(4))
        animator.apply_frame(frames[-1])
        render(frames[-1], pose)
        if not stage.GetRootLayer().Save():
            raise RuntimeError('Cannot save animated source scene')
        verification = verify_exported_animation(scene_path, tracks, animator.prim_paths, np.eye(4), frames)
        for asset in geometry['source_artifacts'].values():
            if sha256(asset['path']) != asset['sha256']:
                raise RuntimeError('Input changed while rendering')
        if humanoid and sha256(humanoid['path']) != humanoid['sha256']:
            raise RuntimeError('Humanoid retarget evidence changed while rendering')
        if object_ref:
            if sha256(object_ref['path']) != object_ref['sha256']:
                raise RuntimeError('Scene-object evidence changed while rendering')
            load_scene_object_evidence(object_ref['path'], args.geometry_evidence)
        if completion_ref:
            if sha256(completion_ref['path']) != completion_ref['sha256']:
                raise RuntimeError('Completion evidence changed during rendering')
            load_completion_evidence(completion_ref['path'], args.geometry_evidence)
        report.update(status='PREVIEW_RENDERED' if args.preview else 'PASS_PENDING_VISUAL_INSPECTION',
            full_source_sequence_rendered=not args.preview, animated_usd=str(scene_path), animated_usd_sha256=sha256(scene_path),
            video=str(output/'source_view_replay.mp4'), video_sha256=sha256(output/'source_view_replay.mp4'),
            usd_export_verification=verification, original_inputs_unchanged=True,
            render_frame_policy={'paused_subframes':16,'dlss_quality':True,'reset_history_per_capture':True,'source_poses_resampled':False})
    except Exception as exc:
        report.update(status='FAIL', error=str(exc), traceback=traceback.format_exc())
    finally:
        report['shutdown_errors'] = close_render_resources(encoder, cap, None)
        report['wall_seconds_before_app_shutdown'] = time.monotonic()-started
        if report['shutdown_errors']:
            report['status'] = 'FAIL'
        persist_report_before_app_close(report, path, app)
    return 1 if report['status']=='FAIL' else 0


if __name__ == '__main__':
    raise SystemExit(main())
