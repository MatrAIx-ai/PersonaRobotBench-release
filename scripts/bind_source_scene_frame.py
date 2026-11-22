#!/usr/bin/env python3
"""Bind an older signing depth frame without inventing historical checksums.

Original MoGe reports/files remain unchanged. This new derived evidence records
current hashes, verifies the existing frame metadata, and decodes exact source
RGB on CPU. It does not rerun a model or certify measured depth/calibration.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from scene_motion_tracks import load_motion_tracks, sha256
from source_scene_geometry import checked_artifact, decode_v2d_depth, validate_intrinsics, _identity

PROVENANCE_KIND = 'derived_existing_prediction_snapshot'
HASH_SCOPE = 'current_artifact_snapshot_not_original_run_checksum'


def artifact(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha256(path)}


def layout_path(clip_result, directory, frame, suffix):
    root = Path(clip_result).resolve().parent
    expected = root / directory / f'{frame:06d}{suffix}'
    resolved = expected.resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError('Selected frame artifact escapes or is absent from original clip output layout')
    return resolved


def decode_source_frame(video, frame, expected_metadata):
    import cv2
    command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames', '-show_streams',
               '-show_entries', 'frame=best_effort_timestamp:stream=time_base', '-of', 'json', str(video)]
    probe = json.loads(subprocess.run(command, text=True, capture_output=True, check=True).stdout)
    if frame >= len(probe['frames']) or len(probe['streams']) != 1:
        raise ValueError('Source video has no unambiguous requested frame')
    pts = int(probe['frames'][frame]['best_effort_timestamp'])
    numerator, denominator = map(int, probe['streams'][0]['time_base'].split('/'))
    if (pts != expected_metadata['source_pts']
            or numerator != expected_metadata['time_base_numerator']
            or denominator != expected_metadata['time_base_denominator']):
        raise ValueError('Source-video frame PTS differs from original geometry metadata')
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError('Cannot open original source video')
        backend = capture.getBackendName()
        bgr = None
        for _ in range(frame + 1):
            valid, bgr = capture.read()
            if not valid:
                raise ValueError('Cannot decode exact original local frame')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
    return rgb, {'decoder': 'OpenCV VideoCapture sequential decode from frame zero',
                 'opencv_version': cv2.__version__, 'backend': backend, 'local_frame_zero_based': frame,
                 'source_pts': pts, 'time_base_numerator': numerator, 'time_base_denominator': denominator,
                 'ffprobe_command': command, 'rgb_pixels_sha256': hashlib.sha256(rgb.tobytes()).hexdigest()}


def validate_original_frame(clip_result, camera_coordinates, tracks, frame):
    """Check current stored prediction against its unchanged original summary."""
    if tracks.metadata['dataset'] not in ('autsl', 'wlasl'):
        raise ValueError('Derived frame adapter is limited to the verified signing routes')
    clip_result, camera_coordinates = Path(clip_result).resolve(), Path(camera_coordinates).resolve()
    original, coordinates = json.loads(clip_result.read_text()), json.loads(camera_coordinates.read_text())
    _identity(original, tracks, 'Original clip')
    _identity(coordinates, tracks, 'Accepted coordinates')
    if original.get('status') != 'PASS_CLIP_DEPTH_AND_INTRINSICS_ONLY':
        raise ValueError('Require original completed MoGe clip evidence')
    if (coordinates.get('status') != 'PASS_POSITION_IK_AND_URDF_FK'
            or coordinates.get('output_sha256') != tracks.metadata['source_motion_sha256']):
        raise ValueError('Coordinate report does not bind the accepted signing motion')
    if (type(frame) is not int or not 0 <= frame < tracks.frame_count
            or [row['local_frame_zero_based'] for row in original['frames']] != list(range(tracks.frame_count))):
        raise ValueError('Original clip frame coverage or selection differs from accepted motion')
    entry = original['frames'][frame]
    corresponding = [row for row in coordinates['frames'] if row['local_frame_zero_based'] == frame]
    if (len(corresponding) != 1 or corresponding[0]['source_frame_zero_based'] != entry['original_source_frame_zero_based']
            or int(tracks.source_frame_indices[frame]) != entry['original_source_frame_zero_based']):
        raise ValueError('Source frame identity differs between geometry and accepted motion')
    if (tracks.source_timestamps_seconds is None
            or abs(float(tracks.source_timestamps_seconds[frame]) - entry['source_timestamp_ns'] / 1e9) > 1e-9):
        raise ValueError('Source presentation timestamp differs from accepted motion')
    video = Path(original['source_video_file']).resolve()
    video_hash = sha256(video)
    if video_hash != original['source_video_sha256'] or video_hash != coordinates.get('source_video_sha256'):
        raise ValueError('Source video differs from original geometry/accepted motion')
    paths = {'depth': layout_path(clip_result, 'depth', frame, '.png'),
             'intrinsics': layout_path(clip_result, 'intrinsics', frame, '.json'),
             'validity_mask': layout_path(clip_result, 'masks', frame, '.png')}
    intrinsics = json.loads(paths['intrinsics'].read_text())
    if intrinsics != entry['predicted_intrinsics']:
        raise ValueError('Current intrinsics differ from selected original frame')
    depth = decode_v2d_depth(paths['depth'])
    validate_intrinsics(intrinsics, depth.shape)
    mask = np.asarray(Image.open(paths['validity_mask']))
    if mask.shape != depth.shape or not np.isin(mask, [0, 255]).all():
        raise ValueError('Original depth validity mask must be matching binary pixels')
    selected = depth[mask != 0]
    if not len(selected) or not np.isfinite(selected).all() or np.any(selected <= 0):
        raise ValueError('Original predicted depth must be finite/positive under validity mask')
    fraction = float(np.mean(mask != 0))
    if fraction != entry['predicted_valid_fraction']:
        raise ValueError('Current mask coverage differs from selected original frame')
    percentiles = np.percentile(selected, [2, 50, 98])
    expected = np.asarray(entry['predicted_depth_p2_p50_p98_m'], float)
    # Bounds one uint16 inverse-depth quantization step plus float decode noise.
    tolerance = np.maximum(1e-6, (np.maximum(percentiles, expected) + 1.) ** 2 / 65535.)
    if expected.shape != (3,) or not np.isfinite(expected).all() or np.any(np.abs(percentiles - expected) > tolerance):
        raise ValueError('Current depth summary differs from selected original frame')
    return {'original': original, 'coordinates': coordinates, 'frame': entry, 'paths': paths,
            'video': video, 'validation': {'predicted_intrinsics': intrinsics, 'valid_fraction': fraction,
                'current_depth_p2_p50_p98_m': percentiles.tolist(),
                'original_depth_p2_p50_p98_m': expected.tolist(),
                'absolute_depth_summary_error_m': np.abs(percentiles - expected).tolist(),
                'depth_summary_tolerance_m': tolerance.tolist(),
                'depth_encoding': 'V2D uint16 inverse-depth: meters=65535/pixel-1; zero invalid',
                'scope': 'Metadata/depth-summary compatibility and current-byte integrity, not historical per-frame hash recovery'}}


def bind_frame(accepted_replay, clip_result, camera_coordinates, frame, output_dir):
    tracks = load_motion_tracks(accepted_replay)
    data = validate_original_frame(clip_result, camera_coordinates, tracks, frame)
    rgb, decode = decode_source_frame(data['video'], frame, data['frame'])
    intrinsics = data['validation']['predicted_intrinsics']
    if rgb.shape != (intrinsics['height'], intrinsics['width'], 3):
        raise ValueError('Decoded RGB dimensions differ from selected source geometry')
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    rgb_path = output_dir / f'source_frame{frame:06d}.png'
    Image.fromarray(rgb).save(rgb_path)
    outputs = {'depth.png': artifact(data['paths']['depth']), 'intrinsics.json': artifact(data['paths']['intrinsics']),
               'validity_mask.png': artifact(data['paths']['validity_mask'])}
    selected = data['frame']
    report = {'status': 'PASS_DERIVED_EXISTING_FRAME_SNAPSHOT', 'provenance_kind': PROVENANCE_KIND,
        'hash_scope': HASH_SCOPE, 'captured_at_utc': datetime.now(timezone.utc).isoformat(),
        'dataset': tracks.metadata['dataset'], 'sample_id': tracks.metadata['sample_id'], 'user_id': tracks.metadata['user_id'],
        'semantic_action': tracks.metadata['semantic_action'], 'explicit_persona': tracks.metadata['explicit_persona'],
        'source_manifest': tracks.metadata['source_manifest'], 'source_manifest_sha256': tracks.metadata['source_manifest_sha256'],
        'accepted_replay': artifact(accepted_replay), 'camera_coordinates': artifact(camera_coordinates),
        'original_clip_result': artifact(clip_result), 'original_frame_metadata': selected,
        'source_model': data['original']['model'], 'source_video_file': str(data['video']),
        'source_video_sha256': data['original']['source_video_sha256'],
        'source_rgb_sha256': sha256(rgb_path), 'decoded_rgb': artifact(rgb_path), 'rgb_decode': decode,
        **{k: selected[k] for k in ('local_frame_zero_based', 'original_source_frame_zero_based', 'source_timestamp_ns',
                                   'source_pts', 'time_base_numerator', 'time_base_denominator')},
        'validation': data['validation'], 'outputs': outputs,
        'limitations': ['Original clip report did not record per-frame depth checksums; hashes here are newly observed current-artifact snapshots.',
            'Matching original frame metadata and depth percentiles cannot prove historical byte identity or depth correctness.',
            'RGB is an exact current decode of the identified source-video frame; no new depth/model inference was run.',
            'Only the selected source view can support a partial visible-surface environment; hidden geometry and calibration remain unavailable.']}
    report_path = output_dir / 'derived_frame_evidence.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    validate_derived_frame_evidence(report, tracks, frame)
    return report_path


def validate_derived_frame_evidence(report, tracks, frame):
    """Recheck new snapshot chain, including source pixels; never trust its PASS."""
    if (report.get('provenance_kind') != PROVENANCE_KIND or report.get('hash_scope') != HASH_SCOPE
            or report.get('status') != 'PASS_DERIVED_EXISTING_FRAME_SNAPSHOT'):
        raise ValueError('Derived frame must explicitly disclose current-not-historical checksum scope')
    captured = datetime.fromisoformat(report['captured_at_utc'])
    if captured.tzinfo is None or captured.utcoffset().total_seconds() != 0:
        raise ValueError('Derived snapshot needs explicit UTC capture timestamp')
    _identity(report, tracks, 'Derived frame')
    replay = checked_artifact(report['accepted_replay'])
    if (str(replay) != tracks.metadata['source_replay_evidence']
            or report['accepted_replay']['sha256'] != tracks.metadata['source_replay_evidence_sha256']):
        raise ValueError('Derived frame is bound to another accepted replay')
    original_path = checked_artifact(report['original_clip_result'])
    coordinate_path = checked_artifact(report['camera_coordinates'])
    data = validate_original_frame(original_path, coordinate_path, tracks, frame)
    if (report['original_frame_metadata'] != data['frame'] or report['source_model'] != data['original']['model']
            or report['source_video_file'] != str(data['video'])
            or report['source_video_sha256'] != data['original']['source_video_sha256']
            or report['validation'] != data['validation']):
        raise ValueError('Derived evidence diverges from original frame provenance')
    for key in ('local_frame_zero_based', 'original_source_frame_zero_based', 'source_timestamp_ns',
                'source_pts', 'time_base_numerator', 'time_base_denominator'):
        if report[key] != data['frame'][key]:
            raise ValueError('Derived selected frame identity/time differs')
    for filename, role in (('depth.png', 'depth'), ('intrinsics.json', 'intrinsics'), ('validity_mask.png', 'validity_mask')):
        if checked_artifact(report['outputs'][filename]) != data['paths'][role]:
            raise ValueError('Derived artifacts differ from original clip layout')
    rgb_path = checked_artifact(report['decoded_rgb'])
    if report['source_rgb_sha256'] != report['decoded_rgb']['sha256']:
        raise ValueError('Derived RGB digest differs')
    decoded, decode_metadata = decode_source_frame(data['video'], frame, data['frame'])
    if not np.array_equal(np.asarray(Image.open(rgb_path)), decoded):
        raise ValueError('Derived RGB is not the exact source video frame')
    if report['rgb_decode']['rgb_pixels_sha256'] != decode_metadata['rgb_pixels_sha256']:
        raise ValueError('Derived RGB pixel identity differs')
    return {'status': 'PASS_REVALIDATED_DERIVED_FRAME', 'hash_scope': HASH_SCOPE,
            'original_clip_result': report['original_clip_result'], 'selected_local_frame': frame,
            'current_artifact_hashes': report['outputs'], 'rgb_pixels_sha256': decode_metadata['rgb_pixels_sha256']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--accepted-replay', type=Path, required=True)
    parser.add_argument('--clip-result', type=Path, required=True)
    parser.add_argument('--camera-coordinates', type=Path, required=True)
    parser.add_argument('--frame', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(bind_frame(args.accepted_replay, args.clip_result, args.camera_coordinates, args.frame, args.output))


if __name__ == '__main__':
    main()
