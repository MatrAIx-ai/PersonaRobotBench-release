#!/usr/bin/env python3
"""Standalone reader for checksum-bound, robot-only ActionSense cohorts with exact source epochs.

Copied verbatim to the bundle as load_sample.py. No repository, source video,
human model, API, or private path is needed. Dynamics are never stepped.
"""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import math
import os
import traceback

ACTORS = ('g1', 'left', 'right')
FIELDS = ('root_position_m', 'root_quaternion_wxyz', 'joint_positions_rad',
          'joint_names', 'source_frame_indices', 'target_times_seconds',
          'source_timestamps_seconds', 'source_timestamps_ns') + tuple(a + b for a in ACTORS for b in
          ('_link_names', '_positions_m', '_quaternions_wxyz'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_path(base, relative):
    if not isinstance(relative, str) or not relative or '\\' in relative or ':' in relative:
        raise ValueError('Invalid relative bundle path')
    rel = PurePosixPath(relative)
    if rel.is_absolute() or any(x in ('', '.', '..') for x in relative.split('/')):
        raise ValueError('Invalid relative bundle path')
    base = Path(base).resolve(strict=True)
    path = base
    for component in rel.parts:
        path = path / component
        if path.is_symlink():
            raise ValueError('Bundle symlink is forbidden')
    if not path.resolve(strict=True).is_relative_to(base) or not path.is_file():
        raise ValueError('Bundle path escapes root or is not a file')
    return path


def validate_inventory(base):
    base = Path(base).resolve(strict=True)
    checks = json.loads(safe_path(base, 'checksums.json').read_text())['files']
    names = set()
    for row in checks:
        name = row['path']
        if name in names or name == 'checksums.json':
            raise ValueError('Duplicate or recursive checksum')
        names.add(name)
        path = safe_path(base, name)
        if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('Checksum mismatch: ' + name)
    actual = set()
    for path in base.rglob('*'):
        if path.is_symlink():
            raise ValueError('Bundle symlink is forbidden')
        if path.is_file() and path != base/'checksums.json':
            actual.add(str(path.relative_to(base)))
    if actual != names:
        raise ValueError('Unlisted or missing bundle file')
    return json.loads(safe_path(base, 'catalog.json').read_text())


def read_sample(base, key):
    import numpy as np
    catalog = validate_inventory(base)
    rows = [x for x in catalog['samples'] if x['key'] == key]
    if len(rows) != 1:
        raise ValueError('Unknown or duplicate sample key')
    sample = json.loads(safe_path(base, rows[0]['metadata']).read_text())
    if sample['key'] != key or sample['environment_kind'] != 'neutral_robot_display':
        raise ValueError('Wrong sample or environment scope')
    if sample['source_environment_reconstructed'] or sample['primary_metric'] != 'NOT_EVALUATED':
        raise ValueError('Wrong reconstruction/success claim')
    if (sample['requires_model_inference_label'] and
            sample['overall_status'] != 'PARTIAL_MODEL_INFERRED_COMPLETION'):
        raise ValueError('Inferred targets must remain PARTIAL')
    with np.load(safe_path(base, sample['motion']), allow_pickle=False) as z:
        if set(z.files) != set(FIELDS):
            raise ValueError('Unexpected non-robot arrays')
        arrays = {k: z[k].copy() for k in FIELDS}
    if sample['dataset'] != 'actionsense' or sample['clock_kind'] != 'exact_capture_epochs_cfr_compatible':
        raise ValueError('Wrong dataset or clock contract')
    n = sample['frames']
    if not isinstance(n, int) or n < 2 or not math.isfinite(sample['fps']) or sample['fps'] <= 0:
        raise ValueError('Invalid clock')
    if (not np.array_equal(arrays['source_frame_indices'], sample['source_frame_indices'])
            or arrays['source_frame_indices'].shape != (n,)
            or np.any(np.diff(arrays['source_frame_indices']) <= 0)):
        raise ValueError('Source order changed')
    for field in ('target_times_seconds', 'source_timestamps_seconds'):
        if arrays[field].shape != (n,) or np.any(np.diff(arrays[field]) <= 0):
            raise ValueError('Invalid original source clock')
    epochs = arrays['source_timestamps_ns']
    if epochs.shape != (n,) or epochs.dtype != np.dtype('int64') or np.any(np.diff(epochs) <= 0):
        raise ValueError('Exact int64 capture epochs required')
    actual = (epochs - epochs[0]) / 1e9
    if (int(epochs[0]) != sample['source_epoch_origin_ns'] or
            not np.array_equal(actual, arrays['target_times_seconds']) or
            not np.array_equal(actual, arrays['source_timestamps_seconds'])):
        raise ValueError('Source epoch clock changed')
    cfr_error = float(np.max(np.abs(actual - np.arange(n)/sample['fps'])))
    if cfr_error > .001 or not math.isclose(cfr_error, sample['nominal_mp4_max_capture_time_error_s'], rel_tol=0, abs_tol=1e-15):
        raise ValueError('This bundle only supports explicitly CFR-compatible source clocks')
    for field, value in arrays.items():
        if value.dtype.kind in 'fci' and not np.isfinite(value).all():
            raise ValueError('Nonfinite robot state')
    for actor in ACTORS:
        names = arrays[actor + '_link_names'].tolist()
        if len(set(names)) != len(names) or names != catalog['actor_link_names'][actor]:
            raise ValueError('Robot link identity changed')
        if arrays[actor + '_positions_m'].shape != (n, len(names), 3):
            raise ValueError('Wrong position shape')
        q = arrays[actor + '_quaternions_wxyz']
        if q.shape != (n, len(names), 4) or not np.allclose(np.linalg.norm(q, axis=-1), 1, atol=1e-7):
            raise ValueError('Wrong quaternion data')
    return catalog, sample, arrays


def matrices(positions, quaternions):
    """Column-vector SE(3); conversion to USD row matrices happens at writing."""
    import numpy as np
    q = np.asarray(quaternions)
    w, x, y, z = np.moveaxis(q, -1, 0)
    result = np.zeros(q.shape[:-1] + (4, 4))
    result[..., 0, 0] = 1-2*(y*y+z*z)
    result[..., 0, 1] = 2*(x*y-z*w)
    result[..., 0, 2] = 2*(x*z+y*w)
    result[..., 1, 0] = 2*(x*y+z*w)
    result[..., 1, 1] = 1-2*(x*x+z*z)
    result[..., 1, 2] = 2*(y*z-x*w)
    result[..., 2, 0] = 2*(x*z-y*w)
    result[..., 2, 1] = 2*(y*z+x*w)
    result[..., 2, 2] = 1-2*(x*x+y*y)
    result[..., :3, 3] = positions
    result[..., 3, 3] = 1
    return result


def compose_sample(base, key):
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom
    catalog, sample, arrays = read_sample(base, key)
    layer = Sdf.Layer.CreateAnonymous('actionsense_motion.usda')
    layer.subLayerPaths = [str(safe_path(base, catalog['scene_template']))]
    stage = Usd.Stage.Open(layer)
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(float(arrays['target_times_seconds'][-1]*sample['fps']))
    stage.SetTimeCodesPerSecond(sample['fps'])
    stage.SetFramesPerSecond(sample['fps'])
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    for actor in ACTORS:
        values = matrices(arrays[actor+'_positions_m'], arrays[actor+'_quaternions_wxyz'])
        for i, name in enumerate(arrays[actor+'_link_names'].tolist()):
            path = catalog['actor_prim_paths'][actor][name]
            prim = stage.GetPrimAtPath(path)
            if not prim:
                raise ValueError('Missing robot physical link')
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            op = xf.AddTransformOp()
            xf.SetResetXformStack(True)
            for frame in range(sample['frames']):
                op.Set(Gf.Matrix4d(values[frame, i].T.tolist()), Usd.TimeCode(float(arrays['target_times_seconds'][frame]*sample['fps'])))
    pose = np.asarray(sample['camera']['pose_xyzw'])
    cm = matrices(pose[:3], pose[[6, 3, 4, 5]])
    camera = UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'))
    camera.GetPrim().GetAttribute('xformOp:transform').Set(Gf.Matrix4d(cm.T.tolist()))
    for key, attr in [('focal_length_mm', camera.GetFocalLengthAttr()),
                      ('horizontal_aperture_mm', camera.GetHorizontalApertureAttr()),
                      ('vertical_aperture_mm', camera.GetVerticalApertureAttr())]:
        attr.Set(sample['camera'][key])
    return stage, sample, arrays


def export_stage(stage, destination):
    """Export animation with relative references to this intact shared bundle."""
    from pxr import Sdf, UsdUtils
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('Fresh USD output required')
    layer = Sdf.Layer.CreateAnonymous('portable_motion.usda')
    layer.TransferContent(stage.GetRootLayer())
    UsdUtils.ModifyAssetPaths(layer, lambda ref: os.path.relpath(ref, destination.parent) if ref else ref)
    layer.Export(str(destination))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sample', help='Exact dataset/sample key in catalog.json')
    p.add_argument('--list', action='store_true')
    p.add_argument('--export-usd', type=Path, help='CPU export; retain this shared bundle at its relative path')
    p.add_argument('--headless', action='store_true')
    p.add_argument('--snapshots', type=Path, help='Fresh directory for first/middle/last frames')
    p.add_argument('--frames', type=int, default=100)
    a = p.parse_args()
    base = Path(__file__).resolve().parent
    if a.list:
        for row in validate_inventory(base)['samples']:
            print(row['key'], row['overall_status'])
        return
    if not a.sample:
        p.error('--sample is required')
    if a.export_usd:
        stage, sample, _ = compose_sample(base, a.sample)
        export_stage(stage, a.export_usd)
        print(json.dumps({'status': 'PASS_CPU_ANIMATION_EXPORT', 'sample': a.sample, 'frames': sample['frames']}))
        return
    if a.snapshots:
        a.snapshots = a.snapshots.resolve()
        a.snapshots.mkdir(parents=True, exist_ok=False)
        (a.snapshots/'load_evidence.json').write_text('{"status":"RUNNING_INITIALIZATION"}\n')
    app = cap = None
    try:
        from isaacsim import SimulationApp
        app = SimulationApp({'headless': a.headless, 'width': 960, 'height': 720,
            'renderer': 'RealTimePathTracing', 'multi_gpu': False,
            'extra_args': ['--enable', 'isaacsim.replicator.nurec_utils', '--/renderer/multiGpu/enabled=false']})
        import tempfile
        import omni.timeline
        from isaacsim.replicator.nurec_utils.usd_utils import open_stage
        composed, sample, arrays = compose_sample(base, a.sample)
        with tempfile.TemporaryDirectory(prefix='actionsense-playback-') as temporary:
            filename = Path(temporary)/'replay.usda'
            export_stage(composed, filename)
            stage = open_stage(str(filename))
            if stage is None:
                raise RuntimeError('Shared bundle stage failed to load')
            stage.SetEditTarget(stage.GetSessionLayer())
            rendered = []
            if a.snapshots:
                import carb
                import omni.replicator.core as rep
                import numpy as np
                from PIL import Image
                from isaacsim.replicator.nurec_utils.render import RenderTargetFactory, CameraRenderer
                settings = carb.settings.get_settings()
                settings.set('/rtx/post/dlss/execMode', 2)
                settings.set('/rtx/dlss/frameGeneration', False)
                target = RenderTargetFactory(False, resolution=(960,720)).create(stage, 'shared_signing', camera_path='/World/Camera')
                cap = CameraRenderer.open(stage, 'shared_signing', app, target, warmup_steps=64, force_identity_exposure=False)
                for frame in [0, sample['frames']//2, sample['frames']-1]:
                    settings.set('/rtx-transient/post/dlss/forceParamReset', True)
                    rep.orchestrator.set_next_rt_subframes(16)
                    rgb = cap.render_at_pose(sample['camera']['pose_xyzw'], time_code=float(arrays['target_times_seconds'][frame]*sample['fps']))
                    if rgb is None or rgb.shape != (720,960,3):
                        raise RuntimeError('Invalid portable render')
                    Image.fromarray(np.asarray(rgb,dtype=np.uint8)).save(a.snapshots/f'frame_{frame:06d}.png')
                    rendered.append(frame)
            else:
                for frame in range(min(a.frames, sample['frames'])):
                    omni.timeline.get_timeline_interface().set_current_time(float(arrays['target_times_seconds'][frame]))
                    app.update()
            result = {'status':'PASS_PORTABLE_ISAAC_STAGE_LOAD','sample':a.sample,'snapshot_frames':rendered,
                      'snapshot_source_times_seconds':[float(arrays['target_times_seconds'][i]) for i in rendered],
                      'source_clock':'exact capture epochs; reviewed MP4 separately retains its nominal CFR clock',
                      'overall_status':sample['overall_status'],'physics_evaluated':False,'primary_metric':'NOT_EVALUATED'}
            if a.snapshots:
                (a.snapshots/'load_evidence.json').write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps(result),flush=True)
    except BaseException as exc:
        result = {'status':'FAIL_PORTABLE_ISAAC_STAGE_LOAD','sample':a.sample,
                  'error':type(exc).__name__+': '+str(exc),'traceback':traceback.format_exc(),'physics_evaluated':False}
        if a.snapshots:
            (a.snapshots/'load_evidence.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
        traceback.print_exc()
        raise
    finally:
        try:
            if cap is not None:
                cap.close()
        finally:
            if app is not None:
                app.close()


if __name__ == '__main__':
    main()
