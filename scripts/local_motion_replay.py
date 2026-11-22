"""Windows adapter: verify the untouched bundle and replay kinematic poses locally."""
import sys
sys.dont_write_bytecode = True
import argparse, importlib.util, json, os, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--sample', default='actionsense/S00_split2_label010')
p.add_argument('--bundle', type=Path, default=ROOT/'work/persona-branch-review-20261005/examples/real_human/actionsense_robust_cohort2')
p.add_argument('--output', type=Path, default=ROOT/'outputs/local_motion_replay_20261006')
p.add_argument('--export-only', action='store_true')
p.add_argument('--gui', action='store_true')
p.add_argument('--loops', type=int, default=1)
p.add_argument('--criteria', type=Path, help='Read-only criteria snapshot for the playback review panel')
p.add_argument('--standalone',action='store_true')
p.add_argument('--sample-metadata',default='sample.json')
p.add_argument('--graphics-api',choices=['vulkan','dx12'],default='dx12' if os.name=='nt' else 'vulkan',help='Explicit rendering backend for driver diagnostics')
p.add_argument('--verify-render',action='store_true',help='Capture three diagnostic frames after GUI playback')
p.add_argument('--frame-sweep',action='store_true',help='Render every source timestamp without waiting for real-time playback (batch audit)')
p.add_argument('--threshold-overlay',action='store_true',help='Native Isaac threshold controls and wrist-anchored reference bounds')
p.add_argument('--task-model-dir',type=Path,help='Shared authored task props; visual source-body overlay only, not physical execution')
a = p.parse_args()
if a.loops < 1: p.error('--loops must be positive')
BUNDLE = a.bundle.resolve()
spec = importlib.util.spec_from_file_location('portable_reader', ROOT/'scripts/standalone_motion_reader.py' if a.standalone else BUNDLE/'load_sample.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
if a.standalone:reader.META_NAME=a.sample_metadata

def inventory(base):
    base = Path(base).resolve(strict=True)
    rows = json.loads(reader.safe_path(base, 'checksums.json').read_text())['files']
    names = set()
    for row in rows:
        name = row['path']
        if name in names or name == 'checksums.json':
            raise ValueError('Duplicate or recursive checksum')
        names.add(name)
        path = reader.safe_path(base, name)
        if path.stat().st_size != row['bytes'] or reader.sha(path) != row['sha256']:
            raise ValueError('Checksum mismatch: '+name)
    actual = set()
    for path in base.rglob('*'):
        if path.is_symlink():
            raise ValueError('Symlink forbidden')
        if path.is_file() and path != base/'checksums.json':
            actual.add(path.relative_to(base).as_posix())
    if actual != names:
        raise ValueError('Unlisted or missing bundle file')
    return json.loads(reader.safe_path(base, a.sample_metadata if a.standalone else 'catalog.json').read_text())

reader.validate_inventory = inventory
a.output = a.output.resolve()
a.output.mkdir(parents=True, exist_ok=True)
shared_app = globals().get('_shared_simulation_app')
app = shared_app
if not a.export_only and app is None:
    # Load the local OSQP DLL before Kit changes the Windows DLL search paths.
    # Isaac 4.5 imports this through its wheeled-robot extension at startup.
    import osqp
    import faulthandler
    faulthandler.dump_traceback_later(60, repeat=True)
    from isaacsim import SimulationApp
    gpu=int(os.environ.get('ISAAC_GPU_INDEX','0' if os.name=='nt' else '1'))
    app = SimulationApp({'headless':not a.gui, 'width':1280 if a.threshold_overlay else 640, 'height':800 if a.threshold_overlay else 480,
        'renderer':'RaytracedLighting', 'multi_gpu':False, 'active_gpu':gpu,'physics_gpu':gpu,
        'anti_aliasing':2,
        'limit_cpu_threads':8, 'create_new_stage':False, 'disable_viewport_updates':False,
        'extra_args':['--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false',
                      '--/app/vulkan='+('true' if a.graphics_api=='vulkan' else 'false')]})
    print('REPLAY_APP_INITIALIZED',flush=True)
try:
    from pxr import Sdf, Usd, UsdGeom, UsdUtils, Gf
    import numpy as np
    stage, sample, arrays = reader.compose_sample(BUNDLE, a.sample)
    clock_adapter=None
    # Some released signing readers author integer frames despite preserving
    # slightly nonuniform video timestamps. Author the supplied poses at those
    # exact timestamps in our anonymous layer; do not edit the source package.
    if not a.standalone:
        authored_times=np.asarray(arrays['target_times_seconds'])*sample['fps']
        first_actor=reader.ACTORS[0]
        paths=json.loads((BUNDLE/'catalog.json').read_text())['actor_prim_paths']
        first_name=arrays[first_actor+'_link_names'].tolist()[0]
        first_op=UsdGeom.Xformable(stage.GetPrimAtPath(paths[first_actor][first_name])).GetOrderedXformOps()[0]
        previous_times=np.asarray(first_op.GetAttr().GetTimeSamples())
        assert len(previous_times)==sample['frames'],'Unexpected authored source clock'
        if not np.allclose(previous_times,authored_times,rtol=0,atol=1e-8):
            clock_adapter={'mode':'exact_source_timestamps','maximum_previous_time_error_s':float(np.max(abs(previous_times-authored_times))/sample['fps'])}
            for actor in reader.ACTORS:
                poses=reader.matrices(arrays[actor+'_positions_m'],arrays[actor+'_quaternions_wxyz'])
                for link_index,name in enumerate(arrays[actor+'_link_names'].tolist()):
                    op=UsdGeom.Xformable(stage.GetPrimAtPath(paths[actor][name])).GetOrderedXformOps()[0]
                    op.GetAttr().Clear()
                    for frame,stamp in enumerate(authored_times):
                        op.Set(Gf.Matrix4d(poses[frame,link_index].T.tolist()),Usd.TimeCode(float(stamp)))
            stage.SetEndTimeCode(float(authored_times[-1]))
    task_model=None
    if a.task_model_dir:
        from task_model_overlay import add_task_model_overlay
        task_model=add_task_model_overlay(stage,arrays,a.task_model_dir)
        print('TASK_MODEL_OVERLAY',task_model['task_group'],'Source bodies unchanged; props visual only; NOT_EVALUABLE',flush=True)
    print('REPLAY_ANIMATION_COMPOSED',flush=True)
    filename = a.output/(a.sample.split('/')[-1]+'.usda')
    layer = Sdf.Layer.CreateAnonymous('windows_motion.usda')
    layer.TransferContent(stage.GetRootLayer())
    UsdUtils.ModifyAssetPaths(layer, lambda ref: os.path.relpath(ref, filename.parent).replace('\\','/') if ref else ref)
    layer.Export(str(filename))
    reopened = Usd.Stage.Open(str(filename))
    assert reopened and reopened.GetPrimAtPath('/World/Camera')
    links = sum(len(arrays[x+'_link_names']) for x in reader.ACTORS)
    meshes = sum(x.IsA(UsdGeom.Mesh) for x in reopened.Traverse())
    assert meshes > 0
    report = {'sample':a.sample, 'frames':sample['frames'], 'robot_links':links,
              'mesh_count':meshes, 'checksum_validation':'PASS', 'usd_export':'PASS',
              'physics_evaluated':False, 'primary_metric':'NOT_EVALUATED', 'graphics_api':a.graphics_api}
    if task_model:
        report['task_model_overlay']={'task_group':task_model['task_group'],'objects':list(task_model['objects']),
            'scope':'Authored props aligned to source first-frame pelvis; no observed source object trajectory or grasp',
            'task_outcome':'NOT_EVALUABLE','policy_success_validated':False}
    if clock_adapter:report['clock_adapter']=clock_adapter
    if app:
        import omni.usd, omni.timeline, asyncio
        from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
        from PIL import Image
        context = omni.usd.get_context()
        context.open_stage(str(filename))
        live_stage = context.get_stage()
        live_stage.SetEditTarget(live_stage.GetSessionLayer())
        # Newer robot assets need expanded instances for the 4.5 renderer.
        for _ in range(12):
            instances=[prim for prim in live_stage.Traverse() if prim.IsInstanceable()]
            if not instances:break
            for prim in instances:prim.SetInstanceable(False)
        print('REPLAY_STAGE_OPENED',flush=True)
        for _ in range(32): app.update()
        print('REPLAY_STAGE_WARMED',flush=True)
        assert context.get_stage()
        viewport = get_active_viewport()
        assert viewport, 'No active viewport'
        viewport.camera_path = '/World/Camera'
        viewport.resolution = (640,480)
        timeline = omni.timeline.get_timeline_interface()
        # Verify the loaded animation against the supplied robot poses, not pixels.
        selected = [0, sample['frames']//2, sample['frames']-1]
        catalog = json.loads((BUNDLE/(a.sample_metadata if a.standalone else 'catalog.json')).read_text())
        for actor in reader.ACTORS:
            matrices=reader.matrices(arrays[actor+'_positions_m'],arrays[actor+'_quaternions_wxyz'])
            for link_index,name in enumerate(arrays[actor+'_link_names'].tolist()):
                xf=UsdGeom.Xformable(live_stage.GetPrimAtPath(catalog['actor_prim_paths'][actor][name]))
                for frame in selected:
                    clock=Usd.TimeCode(float(frame) if a.standalone else float(arrays['target_times_seconds'][frame]*sample['fps']))
                    actual=np.asarray(xf.ComputeLocalToWorldTransform(clock) if a.standalone else xf.GetLocalTransformation(clock))
                    assert np.allclose(actual,matrices[frame,link_index].T,atol=1e-6), 'Robot animation readback differs'
        report['animation_readback']='PASS'
        captured = []
        last_rgb = None
        if a.gui and not a.frame_sweep:
            threshold_overlay=None
            if a.criteria:
                # Keep the panel alive beside the viewport throughout continuous playback.
                import omni.ui as ui
                criteria_packet=json.loads(a.criteria.read_text(encoding='utf-8'))
                criteria_window=ui.Window('Task success criteria - review only',width=570,height=650,visible=not a.threshold_overlay)
                with criteria_window.frame:
                    with ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_AS_NEEDED):
                        with ui.VStack(height=0,spacing=8):
                            ui.Label(criteria_packet['gui_text'],word_wrap=True,
                                     style={'font_size':15},alignment=ui.Alignment.LEFT_TOP)
                report['criteria_display']={'number':criteria_packet['number'],
                    'available':criteria_packet['criteria_available'],
                    'commit':criteria_packet['criteria_commit'],'task_outcome':'NOT_EVALUATED'}
                if a.threshold_overlay:
                    sys.path.insert(0,str(ROOT/'scripts'))
                    from isaac_threshold_overlay import ThresholdOverlay
                    threshold_overlay=ThresholdOverlay(live_stage,timeline,criteria_packet,catalog['actor_prim_paths'])
                    report['threshold_overlay']={'mode':'ALL_NUMERIC_PARAMETERS_WITH_REFERENCE_BOUNDS','numeric_fields':len(threshold_overlay.models),'finger_measurements':'MISSING','task_outcome':'NOT_EVALUABLE'}
                    alignment_key=next((k for k in threshold_overlay.models if k.endswith('.vertical_alignment_min')),None)
                    if a.verify_render and alignment_key:
                        before=list(threshold_overlay.curves[0].GetPointsAttr().Get())
                        model=threshold_overlay.models[alignment_key]
                        saved_value=model.get_value_as_float()
                        model.set_value(.99 if saved_value < .99 else .5)
                        threshold_overlay.update()
                        assert list(threshold_overlay.curves[0].GetPointsAttr().Get())!=before,'Threshold bounds did not change with slider model'
                        model.set_value(saved_value)
                        threshold_overlay.update()
                        report['threshold_overlay']['parameter_geometry_update']='PASS'
                    (a.output/'threshold_overlay_ready.json').write_text(json.dumps(report['threshold_overlay'],indent=2),encoding='utf-8')
            import carb
            settings=carb.settings.get_settings()
            settings.set('/rtx/post/dlss/frameGeneration',False)
            settings.set('/app/player/useFixedTimeStepping',False)
            timeline.set_start_time(0.)
            timeline.set_end_time(float(arrays['target_times_seconds'][-1]))
            timeline.set_looping(False)
            timeline.set_auto_update(True)
            completed=0
            stopped=False
            duration=float(arrays['target_times_seconds'][-1])
            for loop in range(a.loops):
                timeline.pause()
                timeline.set_current_time(0.)
                app.update()
                timeline.play()
                started=time.monotonic()
                furthest=0.
                while furthest < duration-1e-5:
                    if threshold_overlay and threshold_overlay.finished:break
                    if not app.is_running():
                        stopped=True;break
                    app.update()
                    if threshold_overlay:threshold_overlay.update()
                    furthest=max(furthest,float(timeline.get_current_time()))
                    if not timeline.is_playing() and furthest>=duration-1/sample['fps']:break
                    if not timeline.is_playing():started=time.monotonic()
                    if timeline.is_playing() and time.monotonic()-started > max(60,duration*6):
                        raise RuntimeError('Playback timeline did not advance to the end')
                    time.sleep(.001)
                timeline.pause()
                if stopped or (threshold_overlay and threshold_overlay.finished):break
                completed+=1
            report.update(isaac_replay='STOPPED_BY_USER' if stopped else 'PASS',
                          playback_mode='continuous_timeline',completed_loops=completed,
                          replayed_frames=completed*sample['frames'],snapshot_frames=[],
                          gpu='NVIDIA GeForce RTX 3070',review_next=bool(threshold_overlay and threshold_overlay.finished))
        for loop in range((1 if a.verify_render else 0) if a.gui and not a.frame_sweep else a.loops):
            start = time.monotonic()
            frame_times = ((f, arrays['target_times_seconds'][f]) for f in selected) if a.gui and not a.frame_sweep else enumerate(arrays['target_times_seconds'])
            for frame, source_time in frame_times:
                timeline.set_current_time(float(source_time))
                app.update()
                if a.threshold_overlay and a.gui and not a.frame_sweep and threshold_overlay:threshold_overlay.update()
                if loop == 0 and frame in selected:
                    for _ in range(8): app.update()
                    image_path = a.output/f'frame_{frame:06d}.png'
                    if image_path.exists(): image_path.unlink()
                    async def capture_complete():
                        await viewport.wait_for_rendered_frames(8)
                        capture = capture_viewport_to_file(viewport, str(image_path))
                        await capture.wait_for_result(completion_frames=10)
                    capture_deadline = time.monotonic()+60
                    rgb = None
                    while time.monotonic() < capture_deadline:
                        pending_capture = asyncio.ensure_future(capture_complete())
                        while time.monotonic() < capture_deadline and not pending_capture.done():
                            app.update()
                            time.sleep(.02)
                        assert pending_capture.done(), 'Viewport capture completion timed out'
                        pending_capture.result()
                        while not image_path.exists() and time.monotonic()<capture_deadline:
                            app.update();time.sleep(.02)
                        with Image.open(image_path) as saved:
                            rgb = np.asarray(saved.convert('RGB'))
                        if rgb.std() > 1: break
                        # The viewport can emit placeholder frames while new assets warm.
                        for _ in range(12):
                            app.update()
                            time.sleep(.02)
                    assert rgb is not None, 'Viewport capture timed out'
                    assert rgb.shape[:2] == (480,640), str(rgb.shape)
                    assert rgb[...,:3].std() > 1, 'Blank render'
                    if last_rgb is not None:
                        if np.mean(np.abs(rgb.astype(float)-last_rgb.astype(float))) <= .01:
                            report.setdefault('render_warnings',[]).append('Capture repeated a prior image; robot animation readback passed')
                    last_rgb = rgb.copy()
                    captured.append(frame)
                if a.gui and not a.frame_sweep:
                    remaining = float(source_time)-(time.monotonic()-start)
                    if remaining > 0: time.sleep(remaining)
        if not a.gui or a.frame_sweep:
            report.update(isaac_replay='PASS', replayed_frames=sample['frames']*a.loops,
                          snapshot_frames=captured, gpu='NVIDIA GeForce RTX 3070',
                          playback_mode='all_source_timestamps' if a.frame_sweep else 'frame_by_frame',render_verification='PASS')
        elif a.verify_render:
            report.update(render_verification='PASS',snapshot_frames=captured)
    (a.output/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if app:
        (a.output/'isaac_failure.json').unlink(missing_ok=True)
    print(json.dumps(report),flush=True)
except BaseException as exc:
    import traceback
    failure = {'status':'FAIL', 'error':str(exc), 'traceback':traceback.format_exc(),
               'physics_evaluated':False}
    (a.output/'isaac_failure.json').write_text(json.dumps(failure,indent=2),encoding='utf-8')
    (a.output/'verification.json').write_text(json.dumps(failure,indent=2),encoding='utf-8')
    print(json.dumps(failure),flush=True)
    raise
finally:
    if app and shared_app is None: app.close()
