#!/usr/bin/env python3
"""Acquire ten ActionSense clips without replacing existing source/media files.

Requires requests, numpy, h5py, fsspec, aiohttp and system ffmpeg/ffprobe.
Existing assets are validated and reused; invalid or orphaned files require
explicit user recovery. Importing this module performs no network or file writes.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ['Peel a cucumber', 'Slice a cucumber', 'Peel a potato', 'Slice a potato', 'Slice bread']


def nonempty_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f'Existing/produced asset is empty or not a regular file: {path}; preserved for explicit recovery')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(stream.read()).hexdigest()


def save_if_absent(path, produce, validate=nonempty_file):
    """Reuse a valid existing file; atomically publish a new file without replacement.

    A private temporary directory isolates failed transfers. Linking into the final
    name fails if another process creates it; no rename/replace touches raw assets.
    Only temporary files created by this invocation are cleaned up on failure.
    """
    path = Path(path)
    if path.exists() or path.is_symlink():
        validate(path)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.acquire-', dir=path.parent) as temporary:
        candidate = Path(temporary) / path.name
        produce(candidate)
        validate(candidate)
        os.link(candidate, path)  # Atomic O_EXCL-like publication; never replaces an existing file.
    return True


def read_json(path):
    nonempty_file(path)
    return json.loads(path.read_text())


def save_json_if_absent(path, value):
    return save_if_absent(path, lambda temp: temp.write_text(json.dumps(value, indent=2)), read_json)


def download_if_absent(path, url, validate=nonempty_file, max_bytes=4 * 1024 * 1024):
    """Save a small public metadata source once; refuse unexpectedly large responses."""
    def produce(temp):
        import requests
        with requests.get(url, timeout=30, stream=True) as response:
            response.raise_for_status()
            received = 0
            with temp.open('xb') as output:
                for chunk in response.iter_content(65536):
                    received += len(chunk)
                    if received > max_bytes:
                        raise ValueError(f'Metadata response exceeds {max_bytes} bytes: {url}')
                    output.write(chunk)
    return save_if_absent(path, produce, validate)


def validate_xlsx(path):
    nonempty_file(path)
    with zipfile.ZipFile(path) as workbook:
        if 'xl/workbook.xml' not in workbook.namelist() or workbook.testzip() is not None:
            raise ValueError(f'Invalid XLSX preserved: {path}')


def validate_index(path):
    nonempty_file(path)
    if 'data.csail.mit.edu/ActionNet/wearable_data/' not in path.read_text():
        raise ValueError(f'Not an ActionSense source index: {path}')


def verify_video(path, expected_sha=None):
    nonempty_file(path)
    if expected_sha and digest(path) != expected_sha:
        raise ValueError(f'Video checksum mismatch; existing file preserved: {path}')
    probe = json.loads(subprocess.run([
        'ffprobe', '-v', 'error', '-show_entries',
        'format=duration:stream=width,height,nb_frames,codec_name', '-of', 'json', str(path)
    ], capture_output=True, text=True, check=True).stdout)
    if not probe.get('streams') or float(probe['format']['duration']) <= 0:
        raise ValueError(f'Invalid video: {path}')
    decode = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(path), '-f', 'null', '-'],
                            capture_output=True, text=True, check=True)
    if decode.stderr:
        raise ValueError(f'Video decoding errors; file preserved: {path}: {decode.stderr}')
    return probe


def selection_rows(path):
    if not path.exists():
        return {}
    rows = read_json(path)
    if not isinstance(rows, list) or len(rows) > 10:
        raise ValueError(f'Invalid selected metadata; preserved: {path}')
    indexed = {row['sample_id']: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f'Duplicate selected IDs: {path}')
    return indexed


def save_selection(path, rows):
    """Generated selection metadata may grow during acquisition; unchanged rows stay intact."""
    if path.exists() and read_json(path) == rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.selection-', dir=path.parent) as temporary:
        temp = Path(temporary) / path.name
        temp.write_text(json.dumps(rows, indent=2))
        os.replace(temp, path)  # Only this generated index is replaceable, never source data/media.


def validate_timestamps(path):
    import numpy as np
    nonempty_file(path)
    with np.load(path, allow_pickle=False) as data:
        for key in ('time_s', 'data'):
            values = data[key]
            if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
                raise ValueError(f'Invalid cached timestamps: {path}')


def prepare_labels(raw, urls, uid):
    import numpy as np
    source = [u for u in urls if uid in u and 'wearable_data' in u and u.endswith('hdf5')][1]
    labels_path = raw / f'{uid}_split2_activity_labels.json'
    timestamps_path = raw / f'{uid}_split2_timestamps.npz'
    labels = read_json(labels_path) if labels_path.exists() else None
    if labels and labels['source_url'] != source:
        raise ValueError(f'Cached source URL changed for {uid}; files preserved')
    if timestamps_path.exists():
        validate_timestamps(timestamps_path)
    if labels is None or not timestamps_path.exists():
        import fsspec
        import h5py
        with fsspec.open(source, block_size=262144, cache_type='blockcache') as remote:
            with h5py.File(remote, 'r') as handle:
                activities = handle['experiment-activities/activities']
                entries = [{'time_s': float(t), 'data': [x.decode() for x in row]}
                           for t, row in zip(activities['time_s'][:].ravel(), activities['data'][:])]
                video = handle['eye-tracking-video-world/frame_timestamp']
                times, data = video['time_s'][:].ravel(), video['data'][:].ravel()
                fetched = {'source_url': source, 'labels': entries,
                           'first_video_time_s': float(times[0]), 'last_video_time_s': float(times[-1]),
                           'frame_count': len(times), 'first_video_timestamp': float(data[0]),
                           'last_video_timestamp': float(data[-1])}
        if labels is not None and labels != fetched:
            raise ValueError(f'Remote labels differ from cached {uid} source; files preserved')
        if timestamps_path.exists():
            with np.load(timestamps_path, allow_pickle=False) as cached:
                if not np.array_equal(cached['time_s'], times) or not np.array_equal(cached['data'], data):
                    raise ValueError(f'Remote timestamps differ from cached {uid} source')
        save_json_if_absent(labels_path, fetched)
        save_if_absent(timestamps_path, lambda temp: np.savez(temp, time_s=times, data=data), validate_timestamps)
        labels = fetched
    with np.load(timestamps_path, allow_pickle=False) as cached:
        if len(cached['time_s']) != labels['frame_count']:
            raise ValueError(f'Label/timestamp frame count mismatch: {uid}')
    return labels


def source_video_probe(raw, uid, url, labels):
    path = raw / f'{uid}_split2_source_video_probe.json'
    if not path.exists():
        probe = json.loads(subprocess.run([
            'ffprobe', '-v', 'error', '-show_entries',
            'stream=duration,nb_frames,avg_frame_rate,r_frame_rate,width,height', '-of', 'json', url
        ], capture_output=True, text=True, check=True, timeout=45).stdout)
        save_json_if_absent(path, probe)
    probe = read_json(path)
    stream = probe['streams'][0]
    if (int(stream['nb_frames']) != labels['frame_count'] or
            abs(float(stream['duration']) - (labels['last_video_time_s'] - labels['first_video_time_s'])) >= 0.1):
        raise ValueError(f'Source video/timestamp mismatch: {uid}')
    return probe


def verify_motion(path, metadata):
    import numpy as np
    nonempty_file(path)
    if digest(path) != metadata['sha256']:
        raise ValueError(f'Motion checksum mismatch; file preserved: {path}')
    with np.load(path, allow_pickle=False) as data:
        times, joints = data['timestamps'], data['joints']
        if (joints.shape != (len(times), 23, 3) or len(times) < 200 or
                not np.isfinite(joints).all() or not np.isfinite(times).all() or
                not (np.diff(times) > 0).all()):
            raise ValueError(f'Invalid cached motion: {path}')


def attach_motion(root, row, path, metadata):
    verify_motion(path, metadata)
    row['files'] = {'video': row['source_file'], 'motion': str(path.relative_to(root))}
    row['available_modalities'] = list(dict.fromkeys(row['available_modalities'] + ['xsens_3d_segments']))
    row['provenance']['xsens'] = metadata


def prepare_motion(root, rows):
    import numpy as np
    output = root / 'data/pilot/actionsense'
    for uid in ('S00', 'S02'):
        pending = []
        for row in (r for r in rows if r['user_id'] == uid):
            path = output / (row['sample_id'] + '_xsens.npz')
            sidecar = path.with_suffix('.json')
            if path.exists():
                metadata = read_json(sidecar) if sidecar.exists() else row['provenance'].get('xsens')
                if not metadata:
                    raise ValueError(f'Existing motion lacks acquisition provenance: {path}; preserved')
                attach_motion(root, row, path, metadata)
                save_json_if_absent(sidecar, metadata)
            elif sidecar.exists() or row['provenance'].get('xsens'):
                raise ValueError(f'Motion provenance exists but media is missing: {path}; explicit recovery required')
            else:
                pending.append((row, path))
        if not pending:
            continue  # Fully cached reruns perform no HDF5/network reads.
        import fsspec
        import h5py
        source = pending[0][0]['provenance']['label_source_url']
        with fsspec.open(source, block_size=262144, cache_type='blockcache') as remote:
            with h5py.File(remote, 'r') as handle:
                group = handle['xsens-segments/position_cm']
                timestamps = group['time_s'][:].ravel()
                for row, path in pending:
                    epoch = row['provenance']['source_video_first_frame_epoch_s']
                    start, end = row['start_time'] + epoch, row['end_time'] + epoch
                    first, last = np.searchsorted(timestamps, [start, end], side='left')
                    joints = group['data'][first:last, :23, :] / 100.0
                    times = timestamps[first:last] - start
                    if len(times) < 200 or not np.isfinite(joints).all():
                        raise ValueError(f'Invalid released motion for {row["sample_id"]}')
                    save_if_absent(path, lambda temp: np.savez_compressed(temp, timestamps=times, joints=joints))
                    metadata = {'source_url': source, 'hdf5_position_dataset': 'xsens-segments/position_cm/data',
                        'hdf5_timestamp_dataset': 'xsens-segments/position_cm/time_s',
                        'source_frame_range_half_open': [int(first), int(last)],
                        'source_epoch_range_half_open': [start, end], 'source_units': 'cm', 'export_units': 'm',
                        'npz_keys': {'timestamps': '[T], seconds relative to local clip start',
                                     'joints': '[T,23,3], measured Xsens segment positions in meters'},
                        'coordinate_frame': 'Z-up right-handed (released HDF5 attribute)',
                        'source_attributes': {k: str(v) for k, v in group.attrs.items()},
                        'right_hand_index': 10, 'left_hand_index': 14, 'sha256': digest(path)}
                    attach_motion(root, row, path, metadata)
                    save_json_if_absent(path.with_suffix('.json'), metadata)


def main(root=ROOT):
    root = Path(root).resolve()
    raw, output = root / 'data/raw/actionsense', root / 'data/pilot/actionsense'
    raw.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    download_if_absent(raw / 'index.html', 'https://action-sense.csail.mit.edu/data.html', validate_index)
    for name, url in [
        ('survey.xlsx', 'https://data.csail.mit.edu/ActionNet/survey_data/ActionSense_survey_data.xlsx'),
        ('body_measurements.xlsx', 'https://data.csail.mit.edu/ActionNet/survey_data/ActionSense_body_measurements.xlsx')]:
        download_if_absent(raw / name, url, validate_xlsx)
    urls = list(dict.fromkeys(re.findall(r'href="([^"]+)"', (raw / 'index.html').read_text())))
    previous = selection_rows(raw / 'selected_clips.json')
    selected = []
    for uid in ('S00', 'S02'):
        labels = prepare_labels(raw, urls, uid)
        url = [u for u in urls if uid in u and u.endswith('world_frame.mp4')][1]
        source_probe = source_video_probe(raw, uid, url, labels)
        for action in ACTIONS:
            entries = labels['labels']
            i = next(i for i, row in enumerate(entries) if row['data'] == [action, 'Start', 'Good', ''])
            start, stop = entries[i]['time_s'], entries[i + 1]['time_s']
            if entries[i + 1]['data'][:3] != [action, 'Stop', 'Good']:
                raise ValueError(f'Mismatched source action boundaries: {uid} {action}')
            begin = (start + stop) / 2 - 4 - labels['first_video_time_s']
            sid = f'{uid}_split2_label{i:03d}'
            path = output / f'{sid}.mp4'
            old = previous.get(sid)
            if old:
                if (old['user_id'] != uid or old['action'] != action or old['provenance']['source_url'] != url or
                        abs(old['start_time'] - begin) > 1e-6 or abs(old['end_time'] - (begin + 8)) > 1e-6):
                    raise ValueError(f'Selection conflicts with original provenance: {sid}')
                if not path.exists():
                    raise ValueError(f'Previously indexed video is missing: {path}; explicit recovery required')
                verify_video(path, old['provenance']['sha256'])
                row = old  # Preserve original acquisition date, hashes and all provenance.
            else:
                if path.exists() or path.is_symlink():
                    raise ValueError(f'Existing video lacks acquisition provenance: {path}; preserved')
                def produce_video(temp):
                    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', str(begin), '-i', url,
                        '-t', '8', '-an', '-vf', 'scale=640:-2', '-c:v', 'libx264', '-preset', 'fast',
                        '-crf', '23', '-movflags', '+faststart', '-n', str(temp)],
                        capture_output=True, text=True, check=True, timeout=90)
                save_if_absent(path, produce_video, verify_video)
                probe = verify_video(path)
                row = {'sample_id': sid, 'user_id': uid, 'action': action,
                    'source_file': str(path.relative_to(root)), 'start_time': begin, 'end_time': begin + 8,
                    'available_modalities': ['rgb'],
                    'available_user_metadata': ['handedness', 'eye_dominance', 'physical', 'expertise', 'preferences'],
                    'media_status': 'media_verified', 'provenance': {
                        'source_url': url, 'label_source_url': labels['source_url'],
                        'label_source_file': str((raw / f'{uid}_split2_activity_labels.json').relative_to(root)),
                        'source_subject_id': uid, 'source_label_start_row': i,
                        'source_label_start_epoch_s': start, 'source_label_end_epoch_s': stop,
                        'source_video_first_frame_epoch_s': labels['first_video_time_s'],
                        'source_video_probe': source_probe,
                        'selection': 'First Good rated interval of each of five shared actions for subjects S00 and S02; middle eight seconds of each interval.',
                        'timestamp_basis': 'seconds relative to first source video frame; VFR source duration equals timestamp span',
                        'local_start_time': 0, 'local_end_time': float(probe['format']['duration']),
                        'sha256': digest(path), 'ffprobe': probe, 'full_decode_check': 'PASS',
                        'transform': {'scale_width': 640, 'codec': 'libx264', 'crf': 23, 'audio': 'removed'},
                        'downloaded_at': datetime.now(timezone.utc).date().isoformat()}}
                previous[sid] = row
                save_selection(raw / 'selected_clips.json', list(previous.values()))
            selected.append(row)
            print(f'{sid}: verified, existing media preserved', flush=True)
    if len(selected) != 10 or set(previous) - {r['sample_id'] for r in selected}:
        raise ValueError('Cached selection conflicts with the fixed ten-sample pilot')
    prepare_motion(root, selected)
    save_selection(raw / 'selected_clips.json', selected)


if __name__ == '__main__':
    main()
