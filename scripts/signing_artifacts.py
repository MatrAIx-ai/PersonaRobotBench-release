"""Strict identity, complete source-clock and current-artifact replay binding."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require_frame_coverage(rows, source_pts, frame_range, time_base):
    start, end = frame_range
    # Prepared signing snippets keep the complete selected video, not a hidden
    # sub-window that could pass a short smoke run as a full reconstruction.
    if start != 0 or end != len(source_pts) or end < 2 or len(rows) != end:
        raise ValueError('Body reconstruction does not cover the complete declared signing video')
    tick = Fraction(time_base)
    for i, (row, pts) in enumerate(zip(rows, source_pts)):
        if (row['local_frame_zero_based'] != i or row['source_frame_zero_based'] != i
                or row.get('source_pts') != pts
                or row.get('source_timestamp_ns') != round(Fraction(pts) * tick * 1_000_000_000)
                or row.get('time_base_numerator') != tick.numerator
                or row.get('time_base_denominator') != tick.denominator):
            raise ValueError('Body frame/index/PTS coverage differs from the original video clock')


def require_exact_replay_dependencies(replay, expected_paths):
    expected = {str(Path(path).resolve()): sha256(path) for path in expected_paths}
    entries = replay['source_files']
    actual = {str(Path(row['path']).resolve()): row['sha256'] for row in entries}
    if len(entries) != len(expected) or actual != expected:
        raise ValueError('Replay is not bound to exactly the current body, retarget report and robot NPZ')
    for path, digest in actual.items():
        if sha256(path) != digest:
            raise ValueError('Replay dependency bytes changed')


def verify_signing_source_chain(sample, source, body, retarget):
    source, body, retarget = map(Path, (source, body, retarget))
    descriptor_file = source / 'selected_cameras_1.json'
    descriptor = json.loads(descriptor_file.read_text())
    body_file = body / 'result.json'
    reconstructed = json.loads(body_file.read_text())
    retarget_file = retarget / 'result.json'
    retargeted = json.loads(retarget_file.read_text())
    if reconstructed['source_descriptor_sha256'] != sha256(descriptor_file):
        raise ValueError('Body reconstruction source descriptor changed')
    for document in (descriptor, reconstructed):
        if any(document[k] != sample[k] for k in ('sample_id', 'user_id', 'action')):
            raise ValueError('Source identity or semantic label differs from the current manifest sample')
    if (retargeted['sample_id'] != sample['sample_id'] or retargeted['user_id'] != sample['user_id']
            or retargeted['semantic_action'] != sample['action']):
        raise ValueError('Retargeted identity/action differs from the current manifest')
    expected = sample['provenance'].get('sha256', sample['provenance'].get('video_sha256'))
    view = descriptor['views'][0]
    video = Path(view['video_file'])
    if not expected or sha256(video) != expected or view['video_sha256'] != expected:
        raise ValueError('Original selected video changed')
    if (reconstructed['source_video_sha256'] != expected
            or Path(reconstructed['source_video']).resolve() != video.resolve()):
        raise ValueError('Reconstructed video differs from the original selected source')
    timestamps = Path(view['selected_timestamps_file'])
    if sha256(timestamps) != view['selected_timestamps_sha256']:
        raise ValueError('Original prepared PTS file changed')
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=time_base', '-show_entries', 'frame=best_effort_timestamp',
        '-of', 'json', str(video)]))
    original_pts = [int(row['best_effort_timestamp']) for row in probe['frames']]
    time_base = probe['streams'][0]['time_base']
    if Fraction(view['source_probe']['time_base']) != Fraction(time_base):
        raise ValueError('Declared source time base differs from the original video')
    rows = reconstructed['frames']
    require_frame_coverage(rows, original_pts, view['source_frame_range_half_open'], time_base)
    for row in rows:
        if sha256(body / row['frame_file']) != row['sha256']:
            raise ValueError('Body prediction frame changed')
    final_dir = body / 'final_mhr'
    final = json.loads((final_dir / 'result.json').read_text())
    if final['source_result_sha256'] != sha256(body_file) or len(final['frames']) != len(rows):
        raise ValueError('Final MHR frames do not match the complete current body reconstruction')
    for row, prediction in zip(final['frames'], rows):
        if (row['local_frame_zero_based'] != prediction['local_frame_zero_based']
                or row['source_prediction_sha256'] != prediction['sha256']
                or sha256(final_dir / row['final_frame_file']) != row['sha256']):
            raise ValueError('Final MHR joint frames changed or have a different source frame')
    if (retargeted['source_result_sha256'] != sha256(body_file)
            or Path(retargeted['body_source']).resolve() != body.resolve()
            or len(retargeted['frames']) != len(rows)):
        raise ValueError('Retargeting does not cover the current body source')
    for row, prediction in zip(retargeted['frames'], rows):
        if (row['local_frame_zero_based'] != prediction['local_frame_zero_based']
                or row['source_frame_zero_based'] != prediction['source_frame_zero_based']
                or row['prediction_sha256'] != prediction['sha256']):
            raise ValueError('Retargeted frame provenance mismatch')
    motion_file = retarget / retargeted['output_file']
    if sha256(motion_file) != retargeted['output_sha256']:
        raise ValueError('Robot hand motion changed')
    return {'original_frame_count': len(original_pts), 'body_report': reconstructed,
            'retarget_report': retargeted,
            'replay_dependencies': [body_file, retarget_file, motion_file]}
