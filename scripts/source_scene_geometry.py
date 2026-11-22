#!/usr/bin/env python3
"""Export only source-camera-visible predicted geometry, with reviewed exclusions.

No room completion, hidden-surface filling, camera calibration, collision model,
or change to accepted motion is performed. Inputs must bind to an accepted
replay and its actual RGB reconstruction provenance. Run with USD-enabled Python;
all work here is CPU only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scene_motion_tracks import load_motion_tracks, sha256, _proper_transform
from scene_pilot_attach import canonical_dataset


def checked_artifact(entry):
    path = Path(entry['path']).resolve()
    if not path.is_file() or sha256(path) != entry['sha256']:
        raise ValueError(f'Source artifact hash mismatch: {path}')
    return path


def decode_v2d_depth(path):
    """V2D DepthImage uint16 inverse-depth PNG; zero means invalid infinity."""
    encoded = np.asarray(Image.open(path))
    if encoded.ndim != 2 or encoded.dtype != np.uint16:
        raise ValueError('Require V2D uint16 inverse-depth PNG, not millimetre depth')
    result = np.full(encoded.shape, np.nan, dtype=float)
    np.divide(65535., encoded, out=result, where=encoded > 0)
    return result - 1.


def validate_intrinsics(intrinsics, shape):
    height, width = shape
    if (type(intrinsics['width']) is not int or type(intrinsics['height']) is not int
            or (intrinsics['height'], intrinsics['width']) != (height, width)):
        raise ValueError('Intrinsics dimensions must match original source pixels')
    values = np.array([intrinsics[k] for k in ('fx', 'fy', 'cx', 'cy')], float)
    if not np.isfinite(values).all() or np.any(values[:2] <= 0):
        raise ValueError('Intrinsics need finite principal point and positive focal lengths')
    return values


def unproject_depth(depth, intrinsics):
    depth = np.asarray(depth, float)
    if depth.ndim != 2:
        raise ValueError('Depth must be a 2D source image')
    fx, fy, cx, cy = validate_intrinsics(intrinsics, depth.shape)
    y, x = np.indices(depth.shape, dtype=float)
    return np.stack(((x + .5 - cx) * depth / fx, (y + .5 - cy) * depth / fy, depth), axis=-1)


def _cell_sums(mask, ys, xs):
    prefix = np.pad(np.asarray(mask, np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    y0, x0 = np.meshgrid(ys[:-1], xs[:-1], indexing='ij')
    y1, x1 = np.meshgrid(ys[1:] + 1, xs[1:] + 1, indexing='ij')
    return prefix[y1, x1] - prefix[y0, x1] - prefix[y1, x0] + prefix[y0, x0]


def triangulate_visible_surface(points, valid_mask, foreground_mask, intrinsics,
                                camera_to_replay_rotation, *, step=4,
                                relative_depth_edge=.05, maximum_edge_length_m=.10,
                                projection_tolerance_px=.05):
    """Conservative organized-pointmap mesh; every skipped interior pixel counts.

    A sampled cell is rejected if ANY dense pixel is invalid/foreground or any
    adjacent dense-depth edge is discontinuous. Both triangles also obey a
    maximum 3D edge length. Thus sampling cannot bridge a thin excluded region.
    """
    points = np.asarray(points, float)
    if points.ndim != 3 or points.shape[2] != 3 or min(points.shape[:2]) < 2:
        raise ValueError('Require organized source-camera XYZ points with shape H,W,3')
    shape = points.shape[:2]
    valid_mask, foreground_mask = np.asarray(valid_mask), np.asarray(foreground_mask)
    if valid_mask.shape != shape or foreground_mask.shape != shape:
        raise ValueError('Validity and foreground masks must match the original source image')
    if type(step) is not int or not 1 <= step <= max(shape):
        raise ValueError('Sampling step must be a positive integer bounded by image size')
    limits = np.array([relative_depth_edge, maximum_edge_length_m, projection_tolerance_px], float)
    if not np.isfinite(limits).all() or np.any(limits <= 0):
        raise ValueError('Require explicit positive finite geometry thresholds')
    rotation = np.asarray(camera_to_replay_rotation, float)
    if rotation.shape != (3, 3):
        raise ValueError('Camera rotation must be 3x3')
    transform = np.eye(4)
    transform[:3, :3] = rotation
    _proper_transform(transform)
    fx, fy, cx, cy = validate_intrinsics(intrinsics, shape)
    numeric = np.isfinite(points).all(-1) & (points[..., 2] > 0)
    usable = (valid_mask != 0) & numeric
    if not usable.any():
        raise ValueError('No finite positive valid source points')
    y, x = np.indices(shape)
    u = points[..., 0][usable] / points[..., 2][usable] * fx + cx
    v = points[..., 1][usable] / points[..., 2][usable] * fy + cy
    projection_error = float(np.hypot(u - (x[usable] + .5), v - (y[usable] + .5)).max())
    if projection_error > projection_tolerance_px:
        raise ValueError('Pointmap does not project to original pixel centers with supplied intrinsics')
    retained = usable & (foreground_mask == 0)
    ys = np.unique(np.r_[np.arange(0, shape[0], step), shape[0] - 1])
    xs = np.unique(np.r_[np.arange(0, shape[1], step), shape[1] - 1])
    invalid_cells = _cell_sums(~retained, ys, xs) > 0
    depth = points[..., 2]
    # Unknown endpoints are separately rejected by the validity cell test.
    discontinuity = np.zeros(shape, bool)
    for axis in (0, 1):
        before = [slice(None), slice(None)]
        after = [slice(None), slice(None)]
        before[axis], after[axis] = slice(None, -1), slice(1, None)
        before, after = tuple(before), tuple(after)
        a, b = depth[before], depth[after]
        jump = np.isfinite(a) & np.isfinite(b) & (np.minimum(a, b) > 0)
        jump &= np.abs(a - b) > relative_depth_edge * np.minimum(a, b)
        discontinuity[before] |= jump
        discontinuity[after] |= jump
    edge_cells = _cell_sums(discontinuity, ys, xs) > 0
    yy, xx = np.meshgrid(ys, xs, indexing='ij')
    sampled = points[yy, xx].reshape(-1, 3)
    index = np.arange(len(sampled)).reshape(len(ys), len(xs))
    tl, tr, bl, br = index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]
    # Face toward the source camera in the OpenCV right/down/forward convention.
    candidates = np.stack((np.stack((tl, bl, tr), -1), np.stack((tr, bl, br), -1)), -2).reshape(-1, 3)
    cells_ok = np.repeat((~invalid_cells & ~edge_cells).reshape(-1), 2)
    faces = candidates[cells_ok]
    geometry = sampled[faces]
    lengths = np.stack([np.linalg.norm(geometry[:, a] - geometry[:, b], axis=-1)
                        for a, b in ((0, 1), (1, 2), (2, 0))], axis=-1)
    edge_ok = np.isfinite(lengths).all(-1) & (lengths.max(-1) <= maximum_edge_length_m)
    faces = faces[edge_ok]
    if not len(faces):
        raise ValueError('No visible triangles survive conservative mask/depth/edge rejection')
    used = np.unique(faces)
    remap = np.full(len(sampled), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    pixels = np.stack((xx, yy), -1).reshape(-1, 2)[used]
    uv = (pixels.astype(float) + .5) / [shape[1], shape[0]]
    uv[:, 1] = 1. - uv[:, 1]
    return {'vertices': sampled[used] @ rotation.T, 'faces': remap[faces], 'uv': uv,
            'source_pixels_xy': pixels, 'stats': {
                'source_shape_hw': list(shape), 'sampling_step': step,
                'valid_numeric_pixels': int(usable.sum()), 'invalid_numeric_pixels': int((~numeric).sum()),
                'foreground_pixels': int(np.count_nonzero(foreground_mask)),
                'cells_rejected_by_mask_or_invalid_points': int(invalid_cells.sum()),
                'cells_rejected_by_depth_edge': int(edge_cells.sum()),
                'triangles_rejected_by_3d_edge': int((~edge_ok).sum()),
                'vertices': len(used), 'triangles': len(faces),
                'maximum_projection_error_px': projection_error,
                'relative_depth_edge_threshold': relative_depth_edge,
                'maximum_edge_length_predicted_m': maximum_edge_length_m}}


def _identity(report, tracks, name):
    for key in ('sample_id', 'user_id'):
        if report.get(key) != tracks.metadata[key]:
            raise ValueError(f'{name} source identity mismatch: {key}')
    for key in ('source_dataset', 'dataset'):
        if key in report and canonical_dataset(report[key]) != tracks.metadata['dataset']:
            raise ValueError(f'{name} source dataset mismatch')
    for key in ('semantic_action', 'action'):
        if key in report and report[key] != tracks.metadata['semantic_action']:
            raise ValueError(f'{name} semantic action mismatch')


def build_source_scene(config_path, output_dir):
    """Validate source bindings, then write one new USD and a geometry report."""
    config_path, output_dir = Path(config_path).resolve(), Path(output_dir).resolve()
    config = json.loads(config_path.read_text())
    artifacts = {k: checked_artifact(config[k]) for k in
                 ('accepted_replay', 'source_geometry', 'camera_coordinates', 'rgb', 'intrinsics', 'foreground_mask')}
    if ('points' in config) == ('depth' in config):
        raise ValueError('Supply exactly one organized points NPY or V2D inverse-depth PNG')
    kind = 'points' if 'points' in config else 'depth'
    artifacts[kind] = checked_artifact(config[kind])
    if 'validity_mask' in config:
        artifacts['validity_mask'] = checked_artifact(config['validity_mask'])
    tracks = load_motion_tracks(artifacts['accepted_replay'])
    geometry = json.loads(artifacts['source_geometry'].read_text())
    coordinates = json.loads(artifacts['camera_coordinates'].read_text())
    _identity(geometry, tracks, 'Geometry')
    _identity(coordinates, tracks, 'Camera coordinates')
    if not geometry.get('status', '').startswith('PASS') or not coordinates.get('status', '').startswith('PASS'):
        raise ValueError('Geometry and coordinate source reports must have completed successfully')
    if not geometry.get('source_video_sha256') or geometry['source_video_sha256'] != coordinates.get('source_video_sha256'):
        raise ValueError('Geometry and accepted motion must derive from the same source video')
    motion_hashes = {coordinates.get('output_sha256')}
    motion_hashes.update(p['sha256'] for p in coordinates.get('parquet_files', []))
    if tracks.metadata['source_motion_sha256'] not in motion_hashes:
        raise ValueError('Camera-coordinate report is not bound to the accepted motion')
    frame = config['local_frame_zero_based']
    if type(frame) is not int or frame < 0:
        raise ValueError('Require an explicit nonnegative source-video local frame index')
    derived_validation = None
    if geometry.get('provenance_kind'):
        from bind_source_scene_frame import validate_derived_frame_evidence
        derived_validation = validate_derived_frame_evidence(geometry, tracks, frame)
        for role, record in (('accepted_replay', geometry['accepted_replay']),
                             ('camera_coordinates', geometry['camera_coordinates']),
                             ('rgb', geometry['decoded_rgb']),
                             ('depth', geometry['outputs']['depth.png']),
                             ('intrinsics', geometry['outputs']['intrinsics.json']),
                             ('validity_mask', geometry['outputs']['validity_mask.png'])):
            if (role not in artifacts or artifacts[role] != Path(record['path']).resolve()
                    or config[role]['sha256'] != record['sha256']):
                raise ValueError('Configuration differs from explicitly revalidated derived frame: ' + role)
    if 'frames' in geometry:
        entries = [f for f in geometry['frames'] if f['local_frame_zero_based'] == frame]
        if len(entries) != 1:
            raise ValueError('Requested frame is absent/ambiguous in source geometry report')
        frame_provenance = entries[0]
        predicted_intrinsics = frame_provenance['predicted_intrinsics']
        if frame_provenance.get(f'{kind}_sha256') != config[kind]['sha256']:
            raise ValueError('Clip frame needs its recorded depth/points SHA; unbound older clip outputs are unsupported')
    else:
        if geometry.get('local_frame_zero_based') != frame:
            raise ValueError('Single-frame geometry report belongs to another frame')
        frame_provenance = {k: geometry[k] for k in ('local_frame_zero_based', 'original_source_frame_zero_based',
            'source_epoch_s', 'source_timestamp_ns', 'source_pts', 'time_base_numerator', 'time_base_denominator') if k in geometry}
        predicted_intrinsics = geometry['validation']['predicted_intrinsics']
        if geometry.get('source_rgb_sha256') != config['rgb']['sha256']:
            raise ValueError('Source RGB differs from the image used for geometry prediction')
        for key, filename in ((kind, 'points.npy' if kind == 'points' else 'depth.png'), ('intrinsics', 'intrinsics.json')):
            expected = geometry.get('outputs', {}).get(filename, {}).get('sha256')
            if expected != config[key]['sha256']:
                raise ValueError('Source geometry artifact differs from its recorded prediction')
    source_video = geometry.get('source_video_file', geometry.get('source_video'))
    if not source_video or sha256(source_video) != geometry['source_video_sha256']:
        raise ValueError('Source video missing or changed')
    mask_info = config['foreground_mask']
    if (mask_info.get('reviewed') is not True or mask_info.get('white_is_foreground') is not True
            or not isinstance(mask_info.get('review_note'), str) or not mask_info['review_note'].strip()
            or mask_info.get('source_rgb_sha256') != config['rgb']['sha256']):
        raise ValueError('Require explicitly reviewed foreground-mask semantics bound to this RGB')
    intrinsics = json.loads(artifacts['intrinsics'].read_text())
    if intrinsics != predicted_intrinsics:
        raise ValueError('Intrinsics differ from source geometry prediction')
    image = np.asarray(Image.open(artifacts['rgb']))
    mask = np.asarray(Image.open(artifacts['foreground_mask']))
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError('Require source RGB/RGBA texture')
    if 'frames' in geometry:
        if frame_provenance.get('source_rgb_sha256'):
            if frame_provenance['source_rgb_sha256'] != config['rgb']['sha256']:
                raise ValueError('Clip RGB differs from the recorded source frame')
        else:
            import cv2
            capture = cv2.VideoCapture(str(source_video))
            try:
                decoded = None
                for _ in range(frame + 1):
                    ok, decoded = capture.read()
                    if not ok:
                        raise ValueError('Cannot decode the exact source video frame')
                decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            finally:
                capture.release()
            if not np.array_equal(decoded, image[..., :3]):
                raise ValueError('Clip RGB pixels differ from the exact source video frame')
    points = np.load(artifacts['points'], allow_pickle=False) if kind == 'points' else unproject_depth(decode_v2d_depth(artifacts['depth']), intrinsics)
    if points.shape[:2] != image.shape[:2]:
        raise ValueError('Source texture and pointmap dimensions differ')
    valid = np.asarray(Image.open(artifacts['validity_mask'])) if 'validity_mask' in artifacts else np.ones(image.shape[:2], bool)
    rotation = np.asarray(coordinates['camera_to_replay_rotation'], float)
    translation = coordinates.get('world_translation_m', coordinates.get('camera_to_replay_translation_m'))
    if translation is None or not np.array_equal(np.asarray(translation), [0., 0., 0.]):
        raise ValueError('This camera-visible exporter requires the documented zero-translation replay convention')
    mesh = triangulate_visible_surface(points, valid, mask, intrinsics, rotation,
        step=config.get('sampling_step', 4), relative_depth_edge=config.get('relative_depth_edge', .05),
        maximum_edge_length_m=config.get('maximum_edge_length_m', .10))
    report = {'status': 'PASS_SOURCE_VISIBLE_GEOMETRY_EXPORT',
        'dataset': tracks.metadata['dataset'], 'sample_id': tracks.metadata['sample_id'], 'user_id': tracks.metadata['user_id'],
        'semantic_action': tracks.metadata['semantic_action'], 'explicit_persona': tracks.metadata['explicit_persona'],
        'source_manifest': tracks.metadata['source_manifest'], 'source_manifest_sha256': tracks.metadata['source_manifest_sha256'],
        'config': str(config_path), 'config_sha256': sha256(config_path),
        'source_geometry_provenance_kind': geometry.get('provenance_kind', 'original_inference_report_with_recorded_output_hashes'),
        'source_geometry_hash_scope': geometry.get('hash_scope', 'recorded_output_hashes_in_original_inference_report'),
        'derived_frame_revalidation': derived_validation,
        'source_artifacts': {k: {'path': str(p), 'sha256': sha256(p)} for k, p in artifacts.items()},
        'source_motion_sha256': tracks.metadata['source_motion_sha256'],
        'source_video': source_video, 'source_video_sha256': geometry['source_video_sha256'],
        'source_frame': frame_provenance, 'foreground_review': mask_info,
        'intrinsics': intrinsics, 'intrinsics_kind': 'monocular_predicted_pinhole_not_calibrated',
        'camera_to_replay_rotation': rotation.tolist(), 'camera_to_replay_translation': [0., 0., 0.],
        'units': 'predicted_meters; no measured metric scale or gravity calibration',
        'texture_mode': 'emissive_captured_RGB; no inferred reflectance or invented scene lighting',
        'geometry': mesh['stats'], 'environment_kind': 'source_visible_predicted_surface',
        'hidden_geometry_filled': False, 'complete_room_reconstructed': False, 'colliders_authored': False,
        'source_motion_modified': False, 'physical_interaction_evaluated': False,
        'primary_metric': {'name': 'personalized_goal_state_task_success', 'status': 'NOT_EVALUATED', 'value': None},
        'limitations': list(dict.fromkeys(geometry.get('limitations', []) + [
            'Only surviving visible pixels of the stated original source frame form geometry.',
            'Occluded regions and excluded people/manipulated objects remain holes; no room completion or substitute furniture.',
            'MoGe depth and intrinsics are predictions, not sensor measurements or recovered calibration.',
            'Camera-axis rotation preserves the accepted replay convention, not measured gravity or source-world extrinsics.',
            'Existing body/object scale and alignment errors remain; shared coordinates do not certify contact.',
            'Texture is emissive captured appearance including original lighting, not a recovered physical material.']))}
    # Create output only after all source/geometry validation has passed.
    output_dir.mkdir(parents=True, exist_ok=False)
    from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt
    usd_path = output_dir / 'source_scene.usda'
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/SourceScene')
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey('environment_kind', report['environment_kind'])
    surface = UsdGeom.Mesh.Define(stage, '/SourceScene/VisibleSurface')
    surface.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(mesh['vertices'].astype(np.float32)))
    surface.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh['faces']), 3, np.int32)))
    surface.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(mesh['faces'].astype(np.int32).reshape(-1)))
    surface.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    surface.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(surface).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
        UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(mesh['uv'].astype(np.float32)))
    material = UsdShade.Material.Define(stage, '/SourceScene/Material')
    reader = UsdShade.Shader.Define(stage, '/SourceScene/Material/UV')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
    texture = UsdShade.Shader.Define(stage, '/SourceScene/Material/Texture')
    texture.CreateIdAttr('UsdUVTexture')
    texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(artifacts['rgb'])))
    texture.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    texture.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
    texture.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    shader = UsdShade.Shader.Define(stage, '/SourceScene/Material/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set((0., 0., 0.))
    shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), 'rgb')
    shader.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set((0., 0., 0.))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.)
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
    shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    # Source-pixel mapping makes visibility/topology independently auditable.
    np.savez_compressed(output_dir / 'source_pixel_mapping.npz', source_pixels_xy=mesh['source_pixels_xy'], faces=mesh['faces'])
    report.update(usd=str(usd_path), usd_sha256=sha256(usd_path), texture_copied=False,
        pixel_mapping_sha256=sha256(output_dir / 'source_pixel_mapping.npz'))
    (output_dir / 'geometry_evidence.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = build_source_scene(args.config, args.output)
    print(json.dumps({k: result[k] for k in ('status', 'dataset', 'sample_id', 'usd', 'geometry')}, indent=2))


if __name__ == '__main__':
    main()
