#!/usr/bin/env python3
"""Decode actual source/body/replay frames for visual review; never approve it."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from rgb_first_body import sha256


def sheet(video, target, count):
    indices = np.linspace(0, count - 1, min(9, count), dtype=int).tolist()
    capture = cv2.VideoCapture(str(video))
    number, selected = 0, {}
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if number in indices:
            selected[number] = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        number += 1
    capture.release()
    if number != count:
        raise ValueError(f'Expected all {count} frames, decoded {number}: {video}')
    canvas = Image.new('RGB', (1440, 1140), (25, 25, 25))
    drawing = ImageDraw.Draw(canvas)
    for cell, index in enumerate(indices):
        im = selected[index]
        im.thumbnail((480, 360))
        x, y = cell % 3 * 480, cell // 3 * 380
        canvas.paste(im, (x + (480 - im.width) // 2, y + (360 - im.height) // 2))
        drawing.text((x + 10, y + 362), f'Original frame {index}', fill='white')
    canvas.save(target)
    return {'video': str(video), 'video_sha256': sha256(video),
            'decoded_frames': number, 'sheet_frames': indices, 'sheet': str(target)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--isaac', type=Path, required=True)
    args = parser.parse_args()
    source = json.loads((args.source / 'selected_cameras_1.json').read_text())
    body = args.source / 'body_clip_run01'
    b = json.loads((body / 'result.json').read_text())
    count = len(b['frames'])
    rows = [sheet(Path(source['views'][0]['video_file']), args.source / 'source_contact_sheet.jpg', count),
            sheet(body / 'body_overlay.mp4', body / 'qc_contact_sheet.jpg', count),
            sheet(args.isaac / 'replay.mp4', args.isaac / 'qc_contact_sheet.jpg', count)]
    evidence = {'status': 'PASS_FULL_DECODING_ONLY', 'visual_approval': 'NOT_EVALUATED',
                'sample_id': source['sample_id'], 'videos': rows}
    (args.isaac / 'qc_decode.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print(json.dumps(evidence, indent=2))
