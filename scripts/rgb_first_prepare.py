#!/usr/bin/env python3
"""Acquire synchronized third-person views of one existing ActionSense pilot clip.

Only the selected frame interval is retained. Original nanosecond timestamps are
kept beside derived videos; the original identity/action/interval are unchanged.
This prepares RGB input and performs no reconstruction or sensor-to-motion export.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from fetch_actionsense_pilot import (
    digest, download_if_absent, read_json, save_if_absent,
    save_json_if_absent, verify_video,
)

ROOT = Path(__file__).resolve().parents[1]


def prepare(sample_id: str, cameras: list[int], preview_only: bool) -> dict:
    manifest = read_json(ROOT / 'manifests/actionsense.json')
    sample = next(row for row in manifest['samples'] if row['sample_id'] == sample_id)
    # Existing selected sequence interval, never a different action or recording.
    start, stop = sample['provenance']['xsens']['source_epoch_range_half_open']
    if not sample_id.startswith('S00_split2_'):
        raise ValueError('This first-sample preparer currently supports S00 split 2 only')
    index = (ROOT / 'data/raw/actionsense/index.html').read_text()
    out = ROOT / 'data/v2d/rgb_first' / sample_id
    raw = ROOT / 'data/raw/actionsense/exocentric_timestamps'
    result = {
        'sample_id': sample_id, 'dataset': 'ActionSense', 'user_id': sample['user_id'],
        'action': sample['action'], 'source_epoch_interval_half_open': [start, stop],
        'status': 'INPUT_PREPARATION_ONLY',
        'rgb_reconstruction_executed': False,
        'source_index': 'https://actionsense.csail.mit.edu/data.html', 'views': [],
    }
    for camera in cameras:
        stem = f'PG{camera}_2022-06-07-18-10-57'
        matches = set(re.findall(r'https://[^"<> ]+/' + re.escape(stem) + r'\.avi', index))
        if len(matches) != 1:
            raise ValueError(f'Expected one released source URL for {stem}: {matches}')
        url = matches.pop()
        timestamps_path = raw / f'{stem}.txt'
        download_if_absent(timestamps_path, url[:-4] + '.txt')
        source_times = np.loadtxt(timestamps_path, dtype=np.int64)
        if source_times.ndim != 2 or source_times.shape[1] != 2:
            raise ValueError('Expected released seconds + nanoseconds timestamp columns')
        epoch_s = source_times[:, 0].astype(np.float64) + source_times[:, 1] * 1e-9
        if not np.isfinite(epoch_s).all() or not (np.diff(epoch_s) > 0).all():
            raise ValueError('Source timestamps must be finite and strictly increasing')
        probe_path = out / f'C{camera:02d}_source_probe.json'
        if not probe_path.exists():
            probe = json.loads(subprocess.run([
                'ffprobe', '-v', 'error', '-show_entries',
                'stream=codec_name,width,height,nb_frames,duration,avg_frame_rate,r_frame_rate',
                '-of', 'json', url,
            ], capture_output=True, text=True, check=True, timeout=60).stdout)
            save_json_if_absent(probe_path, probe)
        probe = read_json(probe_path)['streams'][0]
        if int(probe['nb_frames']) != len(epoch_s):
            raise ValueError(f'Video/timestamp frame count mismatch for {stem}')
        fps = float(Fraction(probe['avg_frame_rate']))
        first, last = (int(x) for x in np.searchsorted(epoch_s, [start, stop]))
        if first <= 0 or last >= len(epoch_s) or last <= first:
            raise ValueError('Selected interval not covered by exocentric source')
        middle = int(np.searchsorted(epoch_s, (start + stop) / 2))
        preview = out / f'C{camera:02d}_source_frame{middle:06d}.jpg'
        save_if_absent(preview, lambda candidate: subprocess.run([
            'ffmpeg', '-nostdin', '-v', 'error', '-ss', f'{middle / fps:.12f}',
            '-i', url, '-frames:v', '1', '-q:v', '2', '-n', str(candidate),
        ], check=True, timeout=90))
        view = {
            'camera_id': f'C{camera:02d}', 'source_url': url,
            'timestamps_url': url[:-4] + '.txt', 'timestamps_file': str(timestamps_path.relative_to(ROOT)),
            'timestamps_sha256': digest(timestamps_path), 'source_probe': probe,
            'source_frame_range_half_open': [first, last],
            'selected_first_epoch_s': float(epoch_s[first]),
            'selected_last_epoch_s': float(epoch_s[last - 1]),
            'preview_file': str(preview.relative_to(ROOT)),
            'preview_source_frame_zero_based': middle,
            'preview_epoch_s': float(epoch_s[middle]),
            'preview_sha256': digest(preview),
        }
        if not preview_only:
            video = out / f'{sample_id}_C{camera:02d}.mp4'
            save_if_absent(video, lambda candidate: subprocess.run([
                'ffmpeg', '-nostdin', '-v', 'error', '-ss', f'{first / fps:.12f}',
                '-i', url, '-frames:v', str(last - first), '-an', '-vsync', '0',
                '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', '-n', str(candidate),
            ], check=True, timeout=180), verify_video)
            video_probe = verify_video(video)
            if int(video_probe['streams'][0]['nb_frames']) != last - first:
                raise ValueError('Derived video frame count does not match selected source interval')
            selected_times = out / f'{sample_id}_C{camera:02d}_timestamps.npz'
            save_if_absent(selected_times, lambda candidate: np.savez_compressed(
                candidate, source_epoch_seconds=source_times[first:last, 0],
                source_nanoseconds=source_times[first:last, 1],
                source_frame_index=np.arange(first, last, dtype=np.int64),
                relative_to_selected_interval_s=epoch_s[first:last] - start,
            ))
            view.update({
                'video_file': str(video.relative_to(ROOT)), 'video_sha256': digest(video),
                'video_probe': video_probe, 'full_decode_check': 'PASS',
                'selected_timestamps_file': str(selected_times.relative_to(ROOT)),
                'transform': 'HTTP ranged seek; retain exact source frames, native resolution, '
                             'H.264 CRF18, source nominal FPS; original timestamp irregularity in NPZ',
            })
        result['views'].append(view)
    label = 'preview' if preview_only else 'selected'
    report_path = out / (label + '_cameras_' + '_'.join(map(str, cameras)) + '.json')
    save_json_if_absent(report_path, result)
    print(json.dumps({'report': str(report_path), 'views': len(result['views']),
                      'status': result['status']}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-id', default='S00_split2_label008')
    parser.add_argument('--cameras', type=int, nargs='+', choices=range(1, 6), default=[1])
    parser.add_argument('--preview-only', action='store_true')
    args = parser.parse_args()
    prepare(args.sample_id, args.cameras, args.preview_only)
