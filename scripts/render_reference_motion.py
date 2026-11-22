#!/usr/bin/env python3
"""Render source-bound action tracks inside an explicitly unrelated NuRec room.

This authors a constant rigid placement, not scene recovery, physical control,
or a new human motion. Original assets and accepted replay files stay unchanged.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify_exported_animation(path, tracks, prim_paths, transform, frames):
    """Read the saved stage independently; inspect samples and original FK."""
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError('Exported animation cannot be reopened')
    if (UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z
            or not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1., rtol=0, atol=1e-12)
            or not stage.GetDefaultPrim()):
        raise RuntimeError('Exported animation must retain Z-up, metre units and its default prim')
    if (not np.isclose(stage.GetTimeCodesPerSecond(), tracks.fps, rtol=0, atol=1e-8)
            or not np.isclose(stage.GetFramesPerSecond(), tracks.fps, rtol=0, atol=1e-8)
            or stage.GetStartTimeCode() != 0 or stage.GetEndTimeCode() != tracks.frame_count - 1):
        raise RuntimeError('Exported animation has incorrect playback timing')
    if set(prim_paths) != set(tracks.actors):
        raise RuntimeError('Exported actor mapping does not cover the source motion')
    expected_times = [float(frame) for frame in frames]
    counts = {}
    for name, actor in tracks.actors.items():
        if set(prim_paths[name]) != set(actor.link_names):
            raise RuntimeError('Exported link mapping does not cover the source motion')
        for link in actor.link_names:
            prim_path = prim_paths[name][link]
            prim = stage.GetPrimAtPath(prim_path)
            attr = prim.GetAttribute('xformOp:transform') if prim else None
            if not attr or attr.GetTimeSamples() != expected_times:
                raise RuntimeError(f'Exported link lacks the recorded animation samples: {prim_path}')
            counts[prim_path] = attr.GetNumTimeSamples()
    # Numeric readback is separate from the live default-pose check. It verifies
    # that the actual saved time samples compose with their referenced assets.
    checked = sorted({frames[0], frames[len(frames) // 2], frames[-1]})
    max_position = max_rotation = 0.0
    transform = np.asarray(transform, dtype=float)
    for frame in checked:
        cache = UsdGeom.XformCache(Usd.TimeCode(frame))
        for name, actor in tracks.actors.items():
            rotations = Rotation.from_quat(actor.quaternions_wxyz[frame], scalar_first=True).as_matrix()
            for index, link in enumerate(actor.link_names):
                wanted = np.eye(4)
                wanted[:3, :3] = rotations[index]
                wanted[:3, 3] = actor.positions[frame, index]
                wanted = transform @ wanted
                actual = np.asarray(cache.GetLocalToWorldTransform(
                    stage.GetPrimAtPath(prim_paths[name][link]))).T
                if not np.isfinite(actual).all():
                    raise RuntimeError('Exported animation has a nonfinite world transform')
                max_position = max(max_position, float(np.linalg.norm(actual[:3, 3] - wanted[:3, 3])))
                max_rotation = max(max_rotation, float(Rotation.from_matrix(
                    actual[:3, :3].T @ wanted[:3, :3]).magnitude()))
                if not np.allclose(actual, wanted, rtol=0, atol=1e-6):
                    raise RuntimeError('Reopened USD time sample differs from source FK and authored placement')
    if not counts:
        raise RuntimeError('Exported animation has no source links')
    return {'status': 'PASS_USD_TIME_SAMPLES_AND_FK', 'links_verified': len(counts),
            'stage_up_axis': str(UsdGeom.GetStageUpAxis(stage)),
            'meters_per_unit': UsdGeom.GetStageMetersPerUnit(stage),
            'default_prim': str(stage.GetDefaultPrim().GetPath()),
            'time_samples_per_link': min(counts.values()), 'sample_counts_by_prim': counts,
            'source_frames_checked': checked, 'maximum_position_error_m': max_position,
            'maximum_rotation_error_rad': max_rotation,
            'scope': 'Saved USD composition and sampled kinematics; not a second rendered replay or task success'}


def close_render_resources(encoder, cap, app):
    """Attempt every cleanup even after a broken encoder pipe or shutdown error."""
    errors = []
    if encoder is not None:
        try:
            if encoder.stdin and not encoder.stdin.closed:
                encoder.stdin.close()
        except Exception as exc:
            errors.append(f'encoder stdin close: {type(exc).__name__}: {exc}')
        try:
            if encoder.poll() is None:
                encoder.terminate()
            try:
                encoder.wait(timeout=10)
            except subprocess.TimeoutExpired:
                encoder.kill()
                encoder.wait(timeout=10)
        except Exception as exc:
            errors.append(f'encoder shutdown: {type(exc).__name__}: {exc}')
    for name, resource in (('capture', cap), ('SimulationApp', app)):
        if resource is not None:
            try:
                resource.close()
            except Exception as exc:
                errors.append(f'{name} shutdown: {type(exc).__name__}: {exc}')
    return errors


def persist_report_before_app_close(report, report_path, app):
    """Isaac may terminate Python in close(); save first, always attempt close."""
    try:
        try:
            report_path.write_text(json.dumps(report, indent=2) + '\n')
        except Exception as exc:
            report.update(status='FAIL', report_write_error=f'{type(exc).__name__}: {exc}')
        print(json.dumps({k: report.get(k) for k in ('status', 'source_dataset', 'sample_id', 'frames_written',
            'error', 'report_write_error', 'shutdown_errors', 'wall_seconds_before_app_shutdown')}), flush=True)
    finally:
        if app is not None:
            app.close(exit_code=1 if report.get('status') == 'FAIL' else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preview', action='store_true', help='Only first/middle/last source frames; not a complete replay')
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=540)
    parser.add_argument('--anchor-xy', type=float, nargs=2, default=(2.05, -4.54))
    parser.add_argument('--yaw', type=float, default=0)
    parser.add_argument('--camera-distance-scale', type=float, default=1.0)
    parser.add_argument('--rt-subframes', type=int, default=16,
                        help='Paused renderer subframes per source pose to settle temporal rendering')
    parser.add_argument('--reset-temporal-history', action='store_true',
                        help='Request NVIDIA DLSS/RR one-shot history reset before each capture')
    parser.add_argument('--dlss-quality', action='store_true',
                        help='Override reference render product DLSS performance with quality mode')
    parser.add_argument('--diagnose-frame', type=int,
                        help='Save repeated fixed-pose and room-hidden controls (preview only)')
    args = parser.parse_args()
    if min(args.width, args.height) < 240 or args.width % 2 or args.height % 2:
        parser.error('Require even render dimensions of at least 240 pixels')
    if args.width * 9 != args.height * 16:
        parser.error('Current reference-camera framing requires a 16:9 render')
    if not 0.5 <= args.camera_distance_scale <= 3:
        parser.error('Camera distance scale must be between 0.5 and 3')
    if not 1 <= args.rt_subframes <= 64:
        parser.error('Require 1 to 64 renderer subframes')
    if not shutil.which('ffmpeg'):
        raise RuntimeError('ffmpeg is required')
    from scene_motion_tracks import load_motion_tracks, bind_tracks
    from reference_scene_environment import plan_reference_placement, apply_authored_transform, SOURCE_RP_PATH, SOURCE_CAMERA_POSITION
    tracks = load_motion_tracks(args.replay_evidence)
    if args.diagnose_frame is not None and (not args.preview or not 0 <= args.diagnose_frame < tracks.frame_count):
        parser.error('Diagnostic frame must be in the source sequence and requires --preview')
    original = json.loads(args.replay_evidence.read_text())
    old_plan = original['scene_environment']['plan']
    kind = ('body' if original['source_dataset'] in {'ntu120', 'gait3d'} else
            'table' if 'object' in tracks.actors else 'signing')
    source_table = next((b['position_m'][2] + b['size_m'][2] / 2
                         for b in old_plan['boxes'] if b['name'] == 'TableTop'), None)
    framing_bounds = {'min':(np.asarray(tracks.bounds['min'])-.18).tolist(),
                      'max':(np.asarray(tracks.bounds['max'])+.18).tolist()}
    placement = plan_reference_placement(framing_bounds, kind, source_floor_z=old_plan['floor_z_m'],
        source_table_z=source_table, anchor_xy=args.anchor_xy, yaw_degrees=args.yaw)
    placement['bounds_basis'] = 'All tracked physical-link origins over time, expanded by 0.18 m on every side for visual geometry; not exact mesh bounds.'
    if kind == 'table':
        placement['limitations'] = [s.replace('Existing table legs may not meet the new ground.',
            'Decorative table legs are resized to meet the reference ground; the tabletop is unchanged.')
            for s in placement['limitations']]
    pose = np.asarray(placement['camera_pose_xyzw'], dtype=float)
    if args.camera_distance_scale != 1:
        center = np.asarray(placement['camera']['target'], dtype=float)
        pose[:3] = center + (pose[:3] - center) * args.camera_distance_scale
        placement['camera']['eye'] = pose[:3].tolist()
        placement['camera']['pose_xyzw'] = pose.tolist()
        placement['camera']['distance_from_official_camera_m'] = float(np.linalg.norm(pose[:3] - SOURCE_CAMERA_POSITION))
        placement['camera_pose_xyzw'] = pose.tolist()
        placement['camera']['distance_scale_override'] = args.camera_distance_scale
        placement['camera']['bounds_fit_guaranteed_after_override'] = args.camera_distance_scale >= 1
    asset_dir = (ROOT / 'data/raw/nurec_official_smoke/zh_fourth_floor_iphone/usd').resolve()
    reference_smoke = json.loads((ROOT / 'outputs/reviews/nurec_scene_20261004/official_smoke.json').read_text())
    from reference_scene_environment import SOURCE_DATASET, SOURCE_REVISION
    if (reference_smoke.get('status') != 'PASS' or reference_smoke.get('source_repo') != SOURCE_DATASET
            or reference_smoke.get('source_revision') != SOURCE_REVISION
            or {Path(e['path']).resolve() for e in reference_smoke['source_files']}
               != {asset_dir/name for name in ('export_last.nurec','gauss.usda','zh_4th.usda')}):
        raise ValueError('Require the independently verified official office source and revision')
    for entry in reference_smoke['source_files']:
        if sha(entry['path']) != entry['sha256']:
            raise ValueError('Official reference asset changed since verified smoke')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    frames = sorted({0, tracks.frame_count // 2, tracks.frame_count - 1}) if args.preview else list(range(tracks.frame_count))
    report = dict(status='RUNNING', source_dataset=original['source_dataset'], sample_id=original['sample_id'],
        user_id=original['user_id'], semantic_action=original['semantic_action'], source_replay=str(args.replay_evidence.resolve()),
        source_replay_sha256=sha(args.replay_evidence), tracks_provenance=tracks.metadata,
        environment_kind='reference_scene_composition', reference_source=reference_smoke['source_repo'],
        reference_revision=reference_smoke['source_revision'], reference_source_files=reference_smoke['source_files'],
        source_environment_reconstructed=False, placement_is_authored=True, placement=placement,
        source_motion_scale=1.0, source_frames=tracks.frame_count,
        rendered_track_frame_offsets=frames, source_frame_indices=tracks.source_frame_indices[frames].tolist(),
        source_fps=tracks.fps, frame_selection='preview_three_frames' if args.preview else 'all_source_frames',
        frames_written=0, physics_interaction_evaluated=False,
        primary_metric={'name':'personalized_goal_state_task_success','status':'NOT_EVALUATED','value':None},
        limitations=placement['limitations'] + original.get('limitations', []), robot_embodiment=original['robot_embodiment'])
    report['limitations'] += ['Official office is unrelated to the participant recording; placement is an authored rigid transform.',
        'Only USD kinematics are replayed; robot dynamics and actor collisions are disabled.',
        'Added table, if any, is authored geometry; neural furniture is not validated collision geometry.']
    report_path = output / 'render_evidence.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    app = cap = encoder = None
    started = time.monotonic()
    try:
        from isaacsim import SimulationApp
        app = SimulationApp({'headless':True, 'width':args.width, 'height':args.height,
            'renderer':'RealTimePathTracing', 'multi_gpu':False,
            'extra_args':['--enable','omni.rtx.spg','--enable','isaacsim.replicator.nurec_utils',
                          '--/renderer/multiGpu/enabled=false']})
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        from PIL import Image
        from isaacsim.replicator.nurec_utils.usd_utils import open_stage
        from isaacsim.replicator.nurec_utils.rendering_setup import setup_for_rendering, classify_stage
        from isaacsim.replicator.nurec_utils.render import RenderTargetFactory, CameraRenderer
        import omni.replicator.core as rep
        import carb
        stage = open_stage(str(asset_dir / 'zh_4th.usda'))
        ok, _, has_spg, problems = setup_for_rendering(stage)
        if not ok:
            raise RuntimeError(str(problems))
        report['reference_stage_kinds'] = classify_stage(stage)._asdict()
        stage.SetEditTarget(stage.GetSessionLayer())
        stage.SetTimeCodesPerSecond(tracks.fps)
        stage.SetFramesPerSecond(tracks.fps)
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(tracks.frame_count - 1)
        root = UsdGeom.Xform.Define(stage, '/World/PersonaActors').GetPrim()
        actor_roots = {}
        for name, actor in tracks.actors.items():
            path = '/World/PersonaActors/' + name
            prim = UsdGeom.Xform.Define(stage, path).GetPrim()
            prim.GetReferences().AddReference(str(actor.converted_usd))
            variants = prim.GetVariantSet('Physics')
            choices = variants.GetVariantNames()
            if choices:
                choice = next((s for s in ('physx', 'physics') if s in choices), None)
                if choice is None:
                    raise ValueError('Unknown converted actor physics variant')
                variants.SetVariantSelection(choice)
            actor_roots[name] = path
        animator = bind_tracks(stage, tracks, actor_roots=actor_roots,
                              scene_transform_4x4=placement['source_to_reference_4x4'])
        report['actor_prim_paths'] = animator.prim_paths
        if kind == 'table':
            from scene_pilot_environment import add_authored_environment
            table_plan = copy.deepcopy(old_plan)
            # The table is benchmark-authored geometry. Keep its top rigidly
            # aligned with the unchanged action; resize only decorative legs
            # to reach the reference ground after the authored placement.
            local_floor = placement['reference_anchor']['floor_z_m'] - placement['translation_m'][2]
            for box in table_plan['boxes']:
                if box['name'].startswith('TableLeg'):
                    leg_top = box['position_m'][2] + box['size_m'][2] / 2
                    if leg_top <= local_floor:
                        raise ValueError('Invalid reference table height')
                    box['position_m'][2] = (leg_top + local_floor) / 2
                    box['size_m'][2] = leg_top - local_floor
            table_plan['floor_z_m'] = local_floor
            table_plan['reference_composition_leg_adjustment'] = {'original_floor_z_m':old_plan['floor_z_m'],
                'authored_reference_local_floor_z_m':local_floor,'tabletop_and_motion_unchanged':True}
            add_authored_environment(stage, table_plan)
            # Original display floor is unnecessary inside the office. Keep the
            # exact source-relative table and move it with the action tracks.
            stage.GetPrimAtPath('/World/AuthoredEnvironment/Floor').SetActive(False)
            apply_authored_transform(stage, '/World/AuthoredEnvironment', placement)
            report['authored_support_table'] = True
            report['authored_table_plan'] = table_plan
        else:
            report['authored_support_table'] = False
        # No physics simulation should move the explicitly authored transforms.
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        camera = UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'))
        cam = placement['camera']
        camera.CreateClippingRangeAttr(Gf.Vec2f(*cam['clipping_range_m']))
        camera.CreateFocalLengthAttr(cam['focal_length_mm'])
        camera.CreateHorizontalApertureAttr(cam['horizontal_aperture_mm'])
        camera.CreateVerticalApertureAttr(cam['horizontal_aperture_mm'] * args.height / args.width)
        camera.CreateShutterOpenAttr(0.0)
        camera.CreateShutterCloseAttr(0.0)
        stage.GetPrimAtPath(SOURCE_RP_PATH).GetAttribute('resolution').Set(Gf.Vec2i(args.width,args.height))
        # Each output frame must correspond to an authored source pose, without
        # additional generated display frames or a temporal camera exposure.
        stage.GetPrimAtPath(SOURCE_RP_PATH).GetAttribute('omni:rtx:dlss:frameGeneration').Set(False)
        dlss_mode = stage.GetPrimAtPath(SOURCE_RP_PATH).GetAttribute('omni:rtx:post:dlss:execMode')
        if args.dlss_quality:
            dlss_mode.Set('quality')
        report['render_frame_policy'] = {'dlss_frame_generation':False,'camera_shutter':[0.0,0.0],
            'source_frames_resampled':False,'camera_static':True,
            'paused_renderer_subframes_per_source_pose':args.rt_subframes,
            'dlss_mode':dlss_mode.Get(), 'reset_dlss_history_per_capture':args.reset_temporal_history}
        target = RenderTargetFactory(True).create(stage, 'persona_motion', rp_path=SOURCE_RP_PATH)
        animator.apply_frame(frames[0])
        cap = CameraRenderer.open(stage, 'persona_motion', app, target, warmup_steps=40,
                                  force_identity_exposure=has_spg)
        def render(frame):
            if args.reset_temporal_history:
                # Documented one-shot DLSS/RR reset for teleported SDG poses;
                # does not change source motion, exposure, or scene geometry.
                carb.settings.get_settings().set('/rtx-transient/post/dlss/forceParamReset', True)
            rep.orchestrator.set_next_rt_subframes(args.rt_subframes)
            image = cap.render_at_pose(placement['camera_pose_xyzw'], time_code=float(frame))
            if image is None or image.shape != (args.height, args.width, 3) or not np.isfinite(image).all():
                raise RuntimeError('Invalid rendered RGB readback')
            return np.ascontiguousarray(image, dtype=np.uint8)
        for _ in range(3):
            first = render(frames[0])
        # Actual rendered negative controls, not synthetic image compositing.
        UsdGeom.Imageable(root).MakeInvisible()
        for _ in range(2):
            hidden_actors = render(frames[0])
        UsdGeom.Imageable(root).MakeVisible()
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/gauss')).MakeInvisible()
        for _ in range(2):
            hidden_room = render(frames[0])
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/gauss')).MakeVisible()
        for _ in range(2):
            first = render(frames[0])
        delta_actor = np.abs(first.astype(float)-hidden_actors.astype(float)).max(axis=-1)
        report['negative_controls'] = {'actor_changed_pixels_gt20':int((delta_actor>20).sum()),
            'actor_hidden_mean_abs_rgb':float(np.abs(first.astype(float)-hidden_actors).mean()),
            'room_hidden_mean_abs_rgb':float(np.abs(first.astype(float)-hidden_room).mean()),
            'meaning':'render contributions only, not accuracy or physical-contact scores'}
        Image.fromarray(first).save(output/'preview.png')
        Image.fromarray(hidden_actors).save(output/'control_without_actors.png')
        Image.fromarray(hidden_room).save(output/'control_without_room.png')
        if report['negative_controls']['actor_changed_pixels_gt20'] < 100 or report['negative_controls']['room_hidden_mean_abs_rgb'] < 3:
            raise RuntimeError('Room or action actors not visibly rendered')
        if args.diagnose_frame is not None:
            animator.apply_frame(args.diagnose_frame)
            diagnostics = []
            for repeat in range(1, 9):
                held = render(args.diagnose_frame)
                if repeat in {1, 2, 4, 8}:
                    path = output / f'diagnostic_hold_{repeat:02d}.png'
                    Image.fromarray(held).save(path)
                    diagnostics.append(str(path))
            UsdGeom.Imageable(stage.GetPrimAtPath('/World/gauss')).MakeInvisible()
            for _ in range(2):
                held = render(args.diagnose_frame)
            path = output / 'diagnostic_hold_without_room.png'
            Image.fromarray(held).save(path)
            diagnostics.append(str(path))
            UsdGeom.Imageable(stage.GetPrimAtPath('/World/gauss')).MakeVisible()
            report['fixed_pose_diagnostic'] = {'source_frame':args.diagnose_frame,
                'images':diagnostics,'motion_modified':False}
        encoder = subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n',
            '-f','rawvideo','-pix_fmt','rgb24','-s',f'{args.width}x{args.height}','-r',str(tracks.fps),'-i','pipe:0',
            '-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',
            str(output/'replay.mp4')], stdin=subprocess.PIPE)
        previous = None
        maximum_change = 0.0
        maximum_position = maximum_rotation = 0.0
        with (output/'frame_evidence.jsonl').open('w') as evidence:
            for frame in frames:
                errors = animator.apply_frame(frame, bake_time_sample=True)
                image = render(frame)
                if previous is not None:
                    maximum_change = max(maximum_change,float(np.abs(image.astype(float)-previous).mean()))
                previous = image.astype(float)
                if frame in {0, tracks.frame_count//2, tracks.frame_count-1}:
                    Image.fromarray(image).save(output/f'frame_{frame:06d}.png')
                encoder.stdin.write(image.tobytes())
                evidence.write(json.dumps({'source_frame':frame,'usd_time_code':frame,'errors':errors})+'\n')
                maximum_position=max(maximum_position,errors['max_position_error_m'])
                maximum_rotation=max(maximum_rotation,errors['max_rotation_error_rad'])
                report['frames_written']+=1
                if report['frames_written']%60==0:
                    print(f"FRAME {report['frames_written']}/{len(frames)}",flush=True)
                    report_path.write_text(json.dumps(report,indent=2)+'\n')
        encoder.stdin.close()
        if encoder.wait(timeout=45):
            raise RuntimeError('Video encoder failed')
        encoder=None
        if maximum_change < .005:
            raise RuntimeError('No visible motion between rendered source frames')
        # Preserve actual animation time samples as an override layer. All heavy
        # assets remain references to their existing original locations.
        override_path = output/'motion_overrides.usdc'
        wrapper_path = output/'motion_scene.usda'
        if not stage.GetSessionLayer().Export(str(override_path)):
            raise RuntimeError('Failed to export the animated override layer')
        wrapper=Usd.Stage.CreateNew(str(wrapper_path))
        if wrapper is None:
            raise RuntimeError('Failed to create the animation wrapper')
        wrapper.GetRootLayer().subLayerPaths=['motion_overrides.usdc',str(asset_dir/'zh_4th.usda')]
        # Stage timing is metadata on the saved wrapper itself, not an assumed
        # side effect of sublayer composition or the live renderer timeline.
        wrapper.SetTimeCodesPerSecond(tracks.fps)
        wrapper.SetFramesPerSecond(tracks.fps)
        wrapper.SetStartTimeCode(0)
        wrapper.SetEndTimeCode(tracks.frame_count - 1)
        UsdGeom.SetStageUpAxis(wrapper, UsdGeom.GetStageUpAxis(stage))
        UsdGeom.SetStageMetersPerUnit(wrapper, UsdGeom.GetStageMetersPerUnit(stage))
        default_prim = stage.GetDefaultPrim()
        if not default_prim:
            raise RuntimeError('Reference stage lacks its expected default prim')
        wrapper.SetDefaultPrim(wrapper.GetPrimAtPath(default_prim.GetPath()))
        if not wrapper.GetRootLayer().Save():
            raise RuntimeError('Failed to save the animation wrapper')
        verification = verify_exported_animation(wrapper_path, tracks, animator.prim_paths,
            placement['source_to_reference_4x4'], frames)
        report.update(status='PREVIEW_RENDERED' if args.preview else 'PASS_PENDING_VISUAL_INSPECTION',
            maximum_frame_change_mean_abs_rgb=maximum_change, maximum_position_error_m=maximum_position,
            maximum_rotation_error_rad=maximum_rotation, video=str(output/'replay.mp4'),video_sha256=sha(output/'replay.mp4'),
            full_source_sequence_rendered=not args.preview,animated_usd=str(wrapper_path),
            animated_usd_sha256=sha(wrapper_path), animated_override_sha256=sha(override_path),
            usd_time_samples_per_link=verification['time_samples_per_link'],
            usd_export_verification=verification)
        for entry in reference_smoke['source_files']:
            if sha(entry['path']) != entry['sha256']:
                raise RuntimeError('Reference input changed during rendering')
        report['source_asset_hashes_unchanged'] = True
    except Exception as exc:
        report.update(status='FAIL',error=str(exc),traceback=traceback.format_exc())
    finally:
        report['wall_seconds_before_shutdown']=time.monotonic()-started
        report['shutdown_errors'] = close_render_resources(encoder, cap, None)
        report['wall_seconds_before_app_shutdown'] = time.monotonic()-started
        report['app_shutdown'] = 'close_requested_after_report_write; verify process exit externally'
        if report['shutdown_errors']:
            report['status'] = 'FAIL'
            report.setdefault('error', 'Resource cleanup did not complete cleanly')
        # This Isaac build may exit the interpreter inside app.close(). Persist
        # final evidence after encoder/capture cleanup, then close the app in a
        # finally block so even a failed report write cannot strand GPU work.
        persist_report_before_app_close(report, report_path, app)
    return 1 if report['status']=='FAIL' else 0


if __name__ == '__main__':
    raise SystemExit(main())
