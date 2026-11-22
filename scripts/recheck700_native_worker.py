"""Finite CS01 native RTX recheck of intact numbered motion packages.

Uses all source timestamps, three pose readbacks and three RGB snapshots.
No physics/task-success claim. Source packages remain unchanged.
"""
import argparse
import hashlib
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

# Imported bundle readers belong to checksum-bound, immutable input packages.
sys.dont_write_bytecode = True
import traceback


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def composition_errors(stage):
    if hasattr(stage, 'GetCompositionErrors'):
        return [str(e) for e in stage.GetCompositionErrors()]
    return [str(e) for prim in stage.TraverseAll() for e in prim.GetPrimIndex().localErrors]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--numbers', type=int, nargs='*')
    p.add_argument('--all-frame-readback',action='store_true',help='Compare every native-frame actor transform, not only three snapshots')
    p.add_argument('--task-model-root',type=Path,help='Optional shared physical props for kinematic overlay review; not task execution')
    p.add_argument('--render-width',type=int,default=640)
    p.add_argument('--render-height',type=int,default=480)
    p.add_argument('--renderer',choices=['RaytracedLighting','RealTimePathTracing','PathTracing'],default='RaytracedLighting')
    p.add_argument('--anti-aliasing',type=int,choices=[0,1,2],default=2,help='0 disabled, 1 TAA, 2 FXAA; no DLSS dependency')
    p.add_argument('--capture-backend',choices=['replicator','native-camera'],default='replicator',help='native-camera uses the packaged loader CameraRenderer route')
    p.add_argument('--samples-per-pixel',type=int,default=64)
    p.add_argument('--rt-subframes',type=int,default=8)
    p.add_argument('--video-fps',type=float,default=0.,help='Optional source-pose video; zero keeps three PNG captures only')
    p.add_argument('--annotator',choices=['rgb','LdrColor'],default='rgb')
    p.add_argument('--capture-app-updates',type=int,default=0,help='Additional paused app ticks for legacy native render targets')
    p.add_argument('--stop-on-failure',action='store_true',help='Stop the selected sequence after the first failed native check')
    a = p.parse_args()
    if (a.render_width < 64 or a.render_height < 64 or a.render_width % 2 or a.render_height % 2
            or a.samples_per_pixel < 1 or a.rt_subframes < 1 or not 0 <= a.video_fps <= 60 or not 0 <= a.capture_app_updates <= 64):
        p.error('Require even render dimensions >=64, positive sampling and video-fps in [0,60]')
    a.input_root = a.input_root.resolve()
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read(a.input_root/'motion_player/index.json')['samples']
            if r.get('playback') and r['playback'].get('kind') != 'video']
    rows = [r for i, r in enumerate(rows) if i % a.shards == a.shard and
            (not a.numbers or r['number'] in a.numbers)]
    if a.numbers:
        order={number:i for i,number in enumerate(a.numbers)}
        rows.sort(key=lambda row:order[row['number']])
    # Import before Kit modifies library search paths.
    import osqp
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'width': a.render_width, 'height': a.render_height,
                         'renderer': a.renderer, 'samples_per_pixel_per_frame': a.samples_per_pixel, 'denoiser': True, 'multi_gpu': False,
                         'active_gpu': a.gpu, 'physics_gpu': a.gpu,
                         'anti_aliasing': a.anti_aliasing, 'limit_cpu_threads': 4,
                         'create_new_stage': False,
                         'extra_args': ['--/app/vulkan=true', '--/renderer/multiGpu/enabled=false',
                                        '--/renderer/asyncInit=false']})
    try:
        import numpy as np
        from PIL import Image
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdUtils
        import omni.usd
        import omni.timeline
        import omni.replicator.core as rep
        if a.capture_backend == 'native-camera':
            import omni.kit.app
            omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
                'isaacsim.replicator.nurec_utils', True)
            from isaacsim.replicator.nurec_utils.render import CameraRenderer, RenderTargetFactory
        context = omni.usd.get_context()
        timeline = omni.timeline.get_timeline_interface()
        cached = {}
        for row in rows:
            folder = a.output/f"{row['number']:03d}"
            folder.mkdir(exist_ok=True)
            report_path = folder/'verification.json'
            if report_path.exists() and read(report_path).get('status') == 'PASS_ISAAC_RENDER':
                previous=read(report_path)
                if not a.task_model_root:continue
                model=next(x for x in read(a.task_model_root/'index.json')['samples'] if x['number']==row['number'])
                model_folder=a.task_model_root/'groups'/model['task_group']
                if previous.get('task_model_sha256')==digest(model_folder/'initial.usda') and previous.get('task_environment_sha256')==digest(a.task_model_root/'shared/environment.usda'):continue
            began = time.monotonic()
            result = {'number': row['number'], 'key': row['key'], 'dataset': row['dataset'],
                      'gpu': a.gpu, 'host': os.uname().nodename,
                      'checked_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                      'physics_evaluated': False, 'task_success': 'NOT_EVALUATED',
                      'scope': 'Native Isaac kinematic robot-only replay; not object interaction validation'}
            product = annotator = native_camera = None
            print('START', row['number'], row['key'], flush=True)
            try:
                mapping = row['playback']
                candidates = [a.input_root/'motion_player/bundles'/mapping['bundle'],
                              a.input_root/'examples/real_human'/mapping['bundle'],
                              a.input_root/'work/persona-branch-review-20261005/examples/real_human'/mapping['bundle']]
                base = next((path for path in candidates if path.is_dir()), None)
                if base is None:
                    raise FileNotFoundError('Native bundle not found in supported locations: ' +
                                            ', '.join(str(path) for path in candidates))
                # Verify the complete immutable package once per worker.
                if base not in cached:
                    checks = read(base/'checksums.json')['files']
                    expected = set()
                    for item in checks:
                        name = item['path']
                        path = (base/name).resolve(strict=True)
                        assert path.is_relative_to(base.resolve()) and not path.is_symlink()
                        assert name not in expected and name != 'checksums.json'
                        expected.add(name)
                        assert path.stat().st_size == item['bytes'] and digest(path) == item['sha256'], name
                    actual = {f.relative_to(base).as_posix() for f in base.rglob('*')
                              if f.is_file() and f.name != 'checksums.json'}
                    assert expected == actual, 'Package inventory mismatch'
                    cached[base] = read(base/(mapping['metadata'] if mapping.get('kind') == 'standalone' else 'catalog.json'))
                standalone = mapping.get('kind') == 'standalone'
                reader_path = a.input_root/'scripts/standalone_motion_reader.py' if standalone else base/'load_sample.py'
                spec = importlib.util.spec_from_file_location('recheck_reader', reader_path)
                reader = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(reader)
                if standalone:
                    reader.META_NAME = mapping['metadata']
                    metadata = read(base/mapping['metadata'])
                else:
                    metadata = cached[base]
                reader.validate_inventory = lambda unused, metadata=metadata: metadata
                stage, sample, arrays = reader.compose_sample(base, row['key'])
                assert not composition_errors(stage), composition_errors(stage)
                times = np.asarray(arrays['target_times_seconds'])
                assert len(times) == sample['frames'] and np.isfinite(times).all() and np.all(np.diff(times) > 0)
                paths = metadata['actor_prim_paths']
                actors = reader.ACTORS
                if sample.get('scope')=='KINEMATIC_SOURCE_MORPHOLOGY_AND_OBJECT_REVIEW_ONLY':
                    result['scope']='Native Isaac kinematic source morphology and articulated-object replay; object poses commanded for review, not physical interaction success'
                    result['original_motion_replaced']=False
                    result['robot_mapping']='Explicit source MANO-to-Sharpa adapter; source preservation audited separately'
                # Match exact nonuniform timestamps, including older signing readers.
                if not standalone:
                    for actor in actors:
                        poses = reader.matrices(arrays[actor+'_positions_m'], arrays[actor+'_quaternions_wxyz'])
                        assert np.isfinite(poses).all()
                        for link, name in enumerate(arrays[actor+'_link_names'].tolist()):
                            xf = UsdGeom.Xformable(stage.GetPrimAtPath(paths[actor][name]))
                            op = xf.GetOrderedXformOps()[0]
                            op.GetAttr().Clear()
                            for frame, stamp in enumerate(times*sample['fps']):
                                op.Set(Gf.Matrix4d(poses[frame, link].T.tolist()), Usd.TimeCode(float(stamp)))
                    stage.SetEndTimeCode(float(times[-1]*sample['fps']))
                if a.task_model_root:
                    from task_model_overlay import add_task_model_overlay
                    model_index=read(a.task_model_root/'index.json')
                    model=next(x for x in model_index['samples'] if x['number']==row['number'])
                    task_folder=a.task_model_root/'groups'/model['task_group']
                    task_spec=add_task_model_overlay(stage,arrays,task_folder)
                    result.update(scope='Native Isaac kinematic body with authored static task props; not contact execution',
                                  task_success='NOT_EVALUABLE',task_group=model['task_group'],
                                  task_model_sha256=digest(task_folder/'initial.usda'),
                                  task_environment_sha256=digest(a.task_model_root/'shared/environment.usda'),
                                  task_object_count=len(task_spec['objects']),
                                  distribution='local_only' if row['number']>=600 else 'existing_source_terms')
                scene_path = folder/'replay.usdc'
                layer = Sdf.Layer.CreateAnonymous('recheck.usdc')
                layer.TransferContent(stage.GetRootLayer())
                UsdUtils.ModifyAssetPaths(layer, lambda ref: os.path.relpath(ref, folder) if ref else ref)
                assert layer.Export(str(scene_path))
                context.open_stage(str(scene_path))
                for _ in range(32):
                    app.update()
                # A loaded stage can override app rendering settings. Reapply the
                # explicit non-DLSS configuration before annotator capture.
                app.reset_render_settings()
                import carb
                settings = carb.settings.get_settings()
                settings.set('/rtx-transient/post/aa/limitedOps', False)
                settings.set('/rtx/post/motionblur/enabled', False)
                settings.set('/omni/replicator/captureMotionBlur', False)
                result['render_settings']={k:settings.get(k) for k in
                    ['/rtx/rendermode','/rtx/post/aa/op','/rtx/pathtracing/spp',
                     '/rtx/pathtracing/totalSpp','/rtx/pathtracing/optixDenoiser/enabled']}
                result['render_resolution']=[a.render_width,a.render_height]
                result['rt_subframes']=a.rt_subframes

                live = context.get_stage()
                assert live and not composition_errors(live)
                meshes = sum(prim.IsA(UsdGeom.Mesh) for prim in live.Traverse())
                assert meshes > 0 and live.GetPrimAtPath('/World/Camera')
                selected = sorted(set([0, sample['frames']//2, sample['frames']-1]))
                max_error = 0.0
                result['transform_readback_frames']=sample['frames'] if a.all_frame_readback else len(selected)
                result['transform_readback_scope']='ALL_NATIVE_FRAMES' if a.all_frame_readback else 'THREE_SNAPSHOT_FRAMES'
                for actor in actors:
                    poses = reader.matrices(arrays[actor+'_positions_m'], arrays[actor+'_quaternions_wxyz'])
                    for link, name in enumerate(arrays[actor+'_link_names'].tolist()):
                        xf = UsdGeom.Xformable(live.GetPrimAtPath(paths[actor][name]))
                        assert xf, name
                        for frame in (range(sample['frames']) if a.all_frame_readback else selected):
                            clock = Usd.TimeCode(float(frame) if standalone else float(times[frame]*sample['fps']))
                            observed = np.asarray(xf.ComputeLocalToWorldTransform(clock) if standalone
                                                  else xf.GetLocalTransformation(clock))
                            err = float(np.max(np.abs(observed-poses[frame, link].T)))
                            max_error = max(max_error, err)
                            assert np.allclose(observed, poses[frame, link].T, atol=1e-6), (actor, name, frame, err)
                result.update(stage_load='PASS',animation_readback='PASS',max_matrix_error=max_error,
                              mesh_count=meshes,frames=sample['frames'],physics_evaluated=False,
                              task_success='NOT_EVALUATED',persona_success='NOT_EVALUATED',astra_status='NOT_RUN_NO_ADAPTER')
                render_camera='/World/Camera'
                if a.capture_backend == 'native-camera':
                    # CameraRenderer authors its pose override only in the session
                    # layer; the verified source camera and motion remain intact.
                    live.SetEditTarget(live.GetSessionLayer())
                    camera_matrix = UsdGeom.Xformable(live.GetPrimAtPath(render_camera)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                    rotation = camera_matrix.ExtractRotationQuat()
                    camera_pose = list(camera_matrix.ExtractTranslation()) + list(rotation.GetImaginary()) + [rotation.GetReal()]
                    target = RenderTargetFactory(False, resolution=(a.render_width, a.render_height)).create(
                        live, 'native_recheck', camera_path=render_camera)
                    native_camera = CameraRenderer.open(live, 'native_recheck', app, target,
                        warmup_steps=max(a.capture_app_updates * 8, 64), force_identity_exposure=False)
                else:
                    product = rep.create.render_product(render_camera, (a.render_width, a.render_height))
                    annotator = rep.AnnotatorRegistry.get_annotator(a.annotator)
                    annotator.attach([product])
                    product.hydra_texture.set_updates_enabled(True)
                result['annotator']='LdrColor' if native_camera else a.annotator
                result['capture_backend']=a.capture_backend
                result['raw_capture_diagnostics']=[]
                def capture_rgb():
                    payload=annotator.get_data()
                    if payload is None or (isinstance(payload,dict) and payload.get('data') is None):
                        result['raw_capture_diagnostics'].append({'container_type':type(payload).__name__,'buffer_missing':True})
                        return np.empty((0,0,3),dtype=np.uint8)
                    raw=np.asarray(payload.get('data') if isinstance(payload,dict) and 'data' in payload else payload)
                    if len(result['raw_capture_diagnostics']) < 12:
                        result['raw_capture_diagnostics'].append({'container_type':type(payload).__name__,'dtype':str(raw.dtype),'shape':list(raw.shape),
                            'min':float(raw.min()) if raw.size else None,'max':float(raw.max()) if raw.size else None,
                            'std':float(raw.std()) if raw.size else None})
                    if raw.size and raw.dtype != np.uint8:
                        raise ValueError('Expected uint8 LDR pixels; raw diagnostic saved before conversion')
                    return raw[..., :3]

                captures = []
                encoder=encoder_log=None
                video_written=0
                video_indices=np.array([],dtype=int)
                if a.video_fps:
                    import subprocess
                    display_times=np.arange(float(times[0]),float(times[-1])+1e-9,1/a.video_fps)
                    video_indices=np.minimum(np.searchsorted(times,display_times),len(times)-1)
                    encoder_log=(folder/'encoder.log').open('w')
                    encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-f','rawvideo',
                        '-pix_fmt','rgb24','-s',f'{a.render_width}x{a.render_height}','-r',str(a.video_fps),
                        '-i','-','-an','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p',
                        '-movflags','+faststart',str(folder/'native_replay.mp4')],stdin=subprocess.PIPE,stderr=encoder_log)
                chosen_video={int(i) for i in video_indices}
                timeline.pause()
                timeline.set_auto_update(False)
                try:
                    for frame, stamp in enumerate(times):
                        timeline.set_current_time(float(stamp))
                        app.update()
                        if frame in selected or frame in chosen_video:
                            if native_camera is not None:
                                clock = float(frame) if standalone else float(stamp * sample['fps'])
                                for warmup in range(9):
                                    rep.orchestrator.set_next_rt_subframes(a.rt_subframes)
                                    rgb = native_camera.render_at_pose(camera_pose, time_code=clock)
                                    if len(result['raw_capture_diagnostics']) < 12:
                                        result['raw_capture_diagnostics'].append({
                                            'frame': frame, 'warmup_attempt': warmup,
                                            'dtype': str(rgb.dtype) if rgb is not None else None,
                                            'shape': list(rgb.shape) if rgb is not None else None,
                                            'min': int(rgb.min()) if rgb is not None and rgb.size else None,
                                            'max': int(rgb.max()) if rgb is not None and rgb.size else None,
                                            'std': float(rgb.std()) if rgb is not None and rgb.size else None})
                                    if (rgb is not None and rgb.dtype == np.uint8 and
                                            rgb.shape == (a.render_height, a.render_width, 3) and float(rgb.std()) > 1):
                                        break
                                else:
                                    raise ValueError('Native CameraRenderer failed to produce a nonblank uint8 LDR image after 9 bounded attempts')
                            else:
                                # Explicitly settle each changed pose without advancing simulation time.
                                for _ in range(3 if frame == 0 or not a.video_fps else 1):
                                    rep.orchestrator.step(rt_subframes=a.rt_subframes, delta_time=0.0, wait_for_render=True)
                                for _ in range(a.capture_app_updates):app.update()
                                rgb=capture_rgb()
                            # A newly attached annotator may initially yield an empty buffer.
                            for warmup in range(0 if native_camera else 8):
                                if rgb.shape == (a.render_height, a.render_width, 3) and float(rgb.std()) > 1:
                                    break
                                rep.orchestrator.step(rt_subframes=a.rt_subframes,delta_time=0.0,wait_for_render=True)
                                for _ in range(a.capture_app_updates):app.update()
                                rgb=capture_rgb()
                            assert rgb.shape == (a.render_height, a.render_width, 3) and float(rgb.std()) > 1, ('Blank render',rgb.shape,float(rgb.std()) if rgb.size else None)

                            if frame in selected:
                                name = f'frame_{frame:06d}.png'
                                Image.fromarray(rgb).save(folder/name)
                                captures.append({'frame': frame, 'path': name, 'sha256': digest(folder/name),
                                                 'image_std': float(rgb.std()), 'source_time_seconds': float(stamp)})
                            for _ in range(int(np.count_nonzero(video_indices==frame))):
                                encoder.stdin.write(np.ascontiguousarray(rgb).tobytes());video_written+=1
                finally:
                    if encoder is not None:
                        encoder.stdin.close();encoder_code=encoder.wait(timeout=45);encoder_log.close()
                        if encoder_code:raise RuntimeError('ffmpeg failed; see encoder.log')
                if encoder is not None:
                    result['video']={'path':'native_replay.mp4','sha256':digest(folder/'native_replay.mp4'),
                                     'frames':video_written,'fps':a.video_fps,
                                     'scope':'Native kinematic source-pose replay; no policy/physics/task execution',
                                     'source_indices':[int(i) for i in video_indices]}
                result.update(status='PASS_ISAAC_RENDER', isaac_replay='PASS',
                              source_timestamps_updated=len(times), frames=sample['frames'],
                              animation_readback='PASS', max_matrix_error=max_error,
                              render_verification='PASS', captures=captures, mesh_count=meshes,
                              motion_sha256=digest(base/sample['motion']),
                              bundle_checksums_sha256=digest(base/'checksums.json'),
                              reader_sha256=digest(reader_path), isaac_version=importlib.metadata.version('isaacsim'))
            except Exception as exc:
                result.update(status='FAIL', error=repr(exc), traceback=traceback.format_exc())
            finally:
                result['elapsed_s'] = time.monotonic()-began
                report_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
                print('END', row['number'], result['status'], result.get('error', ''), flush=True)
                if annotator is not None:
                    annotator.detach()
                if native_camera is not None:
                    native_camera.close()
                if product is not None:
                    product.destroy()
                if context.get_stage():
                    context.close_stage()
                    for _ in range(8):
                        app.update()
            if a.stop_on_failure and result['status'] != 'PASS_ISAAC_RENDER':
                break
    finally:
        app.close()


if __name__ == '__main__':
    main()
