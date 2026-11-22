#!/usr/bin/env python3
"""Prepare one explicitly selected EPIC clip, retaining the exact local clock.

Original narration/video timestamps remain separate from the transcoded clip's
presentation clock. This does not infer full-body geometry or goal-state labels.
"""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import numpy as np

from rgb_first_body import ROOT, sha256


def select_sample(manifest, sample_id):
    rows = manifest.get('samples', [])
    if (manifest.get('dataset') != 'EPIC-KITCHENS-100' or not 1 <= len(rows) <= 100
            or len({row['sample_id'] for row in rows}) != len(rows)):
        raise ValueError('Require a unique bounded EPIC cohort of at most 100 clips')
    matches = [row for row in rows if row['sample_id'] == sample_id]
    if len(matches) != 1:
        raise ValueError('Select exactly one manifest sample')
    sample = matches[0]
    source_record = sample['provenance']['source_record']
    if (not sample.get('user_id') or sample['user_id'] != source_record['participant_id']
            or not sample.get('action')
            or sample['action'] != f"{source_record['verb']} {source_record['noun']}"):
        raise ValueError('Released participant and semantic action binding changed')
    if sample['start_time'] >= sample['end_time']:
        raise ValueError('Invalid original-video action interval')
    return sample


def prepare(sample_id, output):
    manifest_file = ROOT / 'manifests/epic_kitchens.json'
    manifest = json.loads(manifest_file.read_text())
    sample = select_sample(manifest, sample_id)
    video = (ROOT / sample['files']['video']).resolve()
    digest = sha256(video)
    if digest != sample['provenance']['video_sha256']:
        raise ValueError('Selected original clip hash changed')
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(video),
                    '-f', 'null', '-'], check=True)
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,avg_frame_rate,r_frame_rate,time_base',
        '-show_entries', 'frame=best_effort_timestamp', '-of', 'json', str(video)]))
    stream = probe['streams'][0]
    tick = Fraction(stream['time_base'])
    pts = np.array([int(f['best_effort_timestamp']) for f in probe['frames']], dtype=np.int64)
    if len(pts) < 2 or (np.diff(pts) <= 0).any():
        raise ValueError('Original clip presentation times are missing/non-increasing')
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    timestamps = output / 'source_timestamps.npz'
    np.savez_compressed(timestamps, source_frame_index=np.arange(len(pts)), source_pts=pts,
                        source_timestamp_ns=np.array([round(Fraction(int(p)) * tick * 1_000_000_000)
                                                      for p in pts], dtype=np.int64),
                        time_base_numerator=tick.numerator, time_base_denominator=tick.denominator)
    noun = sample['provenance']['source_record']['noun']
    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_dataset': manifest['dataset'], 'sample_id': sample_id,
        'user_id': sample['user_id'], 'action': sample['action'],
        'source_sample': sample, 'source_manifest': str(manifest_file),
        'source_manifest_sha256': sha256(manifest_file),
        'adapter_sha256': sha256(__file__),
        'timestamp_clock': 'transcoded_clip_presentation_time_relative_no_epoch',
        'original_video_interval_seconds': [sample['start_time'], sample['end_time']],
        'objects': [{'label': noun, 'label_source': 'released_noun',
                     'geometry_status': 'NOT_RECONSTRUCTED'}],
        'object_stage': 'PENDING_MANIPULATED_OBJECT_RECONSTRUCTION',
        'views': [{'video_file': str(video), 'video_sha256': digest,
                   'camera_id': 'released_egocentric_rgb', 'source_probe': stream,
                   'selected_timestamps_file': str(timestamps),
                   'selected_timestamps_sha256': sha256(timestamps),
                   'source_frame_range_half_open': [0, len(pts)]}],
        'limitations': [
            'Clip was previously resized/transcoded; original extraction provenance remains in source_sample.',
            'Original source-video frame IDs are not equated with local transcoded frame indices.',
            'Head-mounted RGB does not observe a complete torso; no full-body target is inferred.',
            'Camera intrinsics, gravity, object dimensions and object poses are not measured here.',
            'Participant ID is released metadata, not visual identity recognition.',
            'No per-person demographic labels or personalized success constraints are added.'],
    }
    (output / 'selected_cameras_1.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'sample_id': sample_id, 'frames': len(pts), 'output': str(output)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', default='P01_11_0')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.sample, args.output)
