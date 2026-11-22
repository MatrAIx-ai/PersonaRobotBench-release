#!/usr/bin/env python3
"""Prepare one existing selected signing clip without inventing an epoch clock."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import numpy as np
from rgb_first_body import ROOT, sha256


def run(args):
    manifest_path = ROOT / 'manifests' / f'{args.dataset}.json'
    manifest = json.loads(manifest_path.read_text())
    sample = next(x for x in manifest['samples'] if x['sample_id'] == args.sample)
    video = (ROOT / sample['files']['video']).resolve()
    digest = sha256(video)
    expected = sample['provenance'].get('sha256', sample['provenance'].get('video_sha256'))
    if not expected or digest != expected:
        raise ValueError('Released selected video hash mismatch')
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(video),
                    '-f', 'null', '-'], check=True)
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,avg_frame_rate,r_frame_rate,time_base',
        '-show_entries', 'frame=best_effort_timestamp', '-of', 'json', str(video)]))
    stream = probe['streams'][0]
    timebase = Fraction(stream['time_base'])
    pts = np.array([int(row['best_effort_timestamp']) for row in probe['frames']], dtype=np.int64)
    if len(pts) < 2 or (np.diff(pts) <= 0).any():
        raise ValueError('Missing or non-monotonic original presentation timestamps')
    ns = np.array([round(Fraction(int(p)) * timebase * 1_000_000_000) for p in pts], dtype=np.int64)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    timestamps = output / 'source_timestamps.npz'
    np.savez_compressed(timestamps, source_frame_index=np.arange(len(pts)),
                        source_pts=pts, source_timestamp_ns=ns,
                        time_base_numerator=timebase.numerator,
                        time_base_denominator=timebase.denominator)
    result = {'source_dataset': manifest.get('dataset', args.dataset),
              'sample_id': sample['sample_id'], 'user_id': sample['user_id'],
              'action': sample['action'], 'source_sample': sample,
              'source_manifest': str(manifest_path), 'source_manifest_sha256': sha256(manifest_path),
              'timestamp_clock': 'video_presentation_time_relative_no_epoch',
              'objects': None, 'object_stage': 'NOT_APPLICABLE_SIGNING',
              'views': [{'video_file': str(video), 'video_sha256': digest,
                         'camera_id': 'released_rgb_view_no_camera_id',
                         'selected_timestamps_file': str(timestamps),
                         'selected_timestamps_sha256': sha256(timestamps),
                         'source_probe': stream, 'source_frame_range_half_open': [0, len(pts)]}],
              'limitations': ['Camera calibration and absolute capture time were not released here.',
                              'Anonymous signer identity and semantic label are copied from the validated pilot manifest.',
                              'No per-person demographic labels are inferred from appearance.']}
    (output / 'selected_cameras_1.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'sample': sample['sample_id'], 'user_id': sample['user_id'],
                      'action': sample['action'], 'frames': len(pts),
                      'timestamp_clock': result['timestamp_clock'], 'output': str(output)}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['autsl', 'wlasl'], default='autsl')
    parser.add_argument('--sample', default='signer0_sample431')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
