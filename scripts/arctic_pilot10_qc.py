#!/usr/bin/env python3
"""Decode an ARCTIC Isaac video and extract QC frames; never auto-approve visuals.

Run with .venv-direct3d Python. A separate visual inspection must write the
hash-bound visual_review.json; this command reports decoding/state checks only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import pyarrow.parquet as pq


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    evidence = json.loads((output / 'replay_evidence.json').read_text())
    assert evidence['status'] == 'PASS' and evidence['full_sequence_replayed']
    video = output / 'replay.mp4'
    assert sha(video) == evidence['video_sha256']
    count = evidence['source_frames']
    source = evidence['source_files'][0]
    assert sha(Path(source['path'])) == source['sha256']
    row = pq.ParquetFile(source['path']).read().to_pylist()[0]
    angles = np.asarray(row['object_articulation'])
    selected = set(np.linspace(0, count - 1, 5).astype(int).tolist())
    selected.update([int(angles.argmin()), int(angles.argmax())])
    for side in ('left', 'right'):
        names = row[f'{side}_robot_frame_task_names']
        errors = np.asarray(row[f'robot_{side}_frame_task_errors'])
        tip = errors[:, [i for i, name in enumerate(names) if 'tip' in name]].max(axis=1)
        selected.add(int(tip.argmax()))
    selected = sorted(selected)
    frame_records = [json.loads(line) for line in (output / 'frame_evidence.jsonl').read_text().splitlines()]
    assert [frame['source_frame'] for frame in frame_records] == list(range(count))
    assert all(frame['object_link_fk']['names'] == ['bottom', 'top'] for frame in frame_records)
    qc = output / 'visual_qc'
    qc.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    assert cap.isOpened()
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert abs(fps - evidence['source_fps']) < 1e-5
    index = 0
    snapshots = []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        if index in selected:
            path = qc / f'frame_{index:06d}.jpg'
            assert cv2.imwrite(str(path), image)
            snapshots.append({'frame': index, 'path': str(path.relative_to(output)), 'sha256': sha(path)})
        index += 1
    cap.release()
    assert index == count == evidence['frames_written'], (index, count)
    tile_w, tile_h, label_h = 480, 360, 26
    rows = (len(snapshots) + 2) // 3
    canvas = Image.new('RGB', (tile_w * 3, (tile_h + label_h) * rows), (20, 24, 30))
    draw = ImageDraw.Draw(canvas)
    for i, snapshot in enumerate(snapshots):
        col, row_id = i % 3, i // 3
        x, y = col * tile_w, row_id * (tile_h + label_h)
        draw.text((x + 8, y + 5), f"{output.name} | frame {snapshot['frame']}", fill='white')
        frame = Image.open(output / snapshot['path']).convert('RGB').resize((tile_w, tile_h))
        canvas.paste(frame, (x, y + label_h))
    canvas.save(qc / 'contact_sheet.jpg', quality=95)
    result = {'status': 'PASS_DECODE_AND_RECORDED_STATE_CHECKS', 'visual_review': 'REQUIRES_INSPECTION',
              'video_sha256': evidence['video_sha256'], 'decoded_frames': index, 'fps': fps,
              'source_frames': count, 'inspected_frame_candidates': selected,
              'selection_basis': 'Five evenly spaced frames, minimum/maximum object hinge, maximum per-hand fingertip IK task residual',
              'source_frame_evidence_sequence': 'PASS_complete_ordered_once_each',
              'object_links_checked_every_frame': ['bottom', 'top'],
              'maximum_object_link_position_error_m': max(frame['object_link_fk']['maximum_position_error_m'] for frame in frame_records),
              'maximum_object_link_quaternion_component_error': max(frame['object_link_fk']['maximum_quaternion_error'] for frame in frame_records),
              'actor_visibility': {side: {'min_pixels': min(frame['rendered_actor_pixels'][side] for frame in frame_records),
                                          'max_pixels': max(frame['rendered_actor_pixels'][side] for frame in frame_records),
                                          'frames_with_pixels': sum(frame['rendered_actor_pixels'][side] > 0 for frame in frame_records)}
                                   for side in ('left', 'right', 'object')},
              'contact_sheet': 'visual_qc/contact_sheet.jpg', 'images': snapshots}
    (qc / 'decode_validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'decoded_frames': index, 'contact_sheet': str(qc / 'contact_sheet.jpg'),
                      'visual_review': 'REQUIRES_INSPECTION'}))


if __name__ == '__main__':
    main()
