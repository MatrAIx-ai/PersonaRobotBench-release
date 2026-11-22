#!/usr/bin/env python3
"""Create a labelled visual comparison from three real, hash-bound videos.

Robot videos retain every original nominal-clock frame. Only the source RGB
panel selects its nearest recorded timestamp, via an independently verified
mapping; it is not a reconstruction accuracy or task-success measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def artifact(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'bytes': path.stat().st_size}


def probe(path):
    result = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,nb_read_frames,r_frame_rate', '-of', 'json', str(path)],
        check=True, capture_output=True, text=True)
    return json.loads(result.stdout)['streams'][0]


class Reader:
    def __init__(self, path):
        self.info = probe(path)
        self.width, self.height = int(self.info['width']), int(self.info['height'])
        self.frame_bytes = self.width * self.height * 3
        self.process = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-threads', '1',
            '-i', str(path), '-an', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-threads', '1', 'pipe:1'],
            stdout=subprocess.PIPE)
        self.index, self.frame = -1, None

    def at(self, index):
        if index < self.index:
            raise ValueError('Frame mapping must be monotonic')
        while self.index < index:
            data = self.process.stdout.read(self.frame_bytes)
            if len(data) != self.frame_bytes:
                raise ValueError('Unexpected video EOF')
            self.frame = Image.frombytes('RGB', (self.width, self.height), data)
            self.index += 1
        return self.frame

    def close(self):
        # Read any unused source tail so ffmpeg can finish without a broken pipe.
        while self.process.stdout.read(1 << 20):
            pass
        self.process.stdout.close()
        if self.process.wait(timeout=30):
            raise RuntimeError('Input decode failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--mapping', type=Path, required=True,
                        help='Verified nearest-timestamp mapping JSON and its bound NPZ')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    mapping = json.loads(args.mapping.read_text())
    if (mapping.get('status') != 'PASS_NEAREST_TIMESTAMP_SOURCE_FRAME_MAPPING'
            or mapping.get('sample_id') != 'S00_split2_label008'
            or mapping.get('user_id') != 'S00'):
        raise ValueError('Require verified exact source sample mapping')
    for ref in [mapping['mapping'], mapping['accepted_parquet'], mapping['source_video'],
                mapping['source_video']['source_clock_evidence']]:
        if artifact(ref['path'])['sha256'] != ref['sha256']:
            raise ValueError('Mapping reference changed')
    if artifact(args.source)['sha256'] != mapping['source_video']['sha256']:
        raise ValueError('Source video is not bound to the timestamp mapping')
    with np.load(mapping['mapping']['path'], allow_pickle=False) as arrays:
        offsets = arrays['accepted_grid_to_source_rgb_offset'].copy()
    if offsets.shape != (176,) or not np.issubdtype(offsets.dtype, np.integer):
        raise ValueError('Require exactly 176 integer source offsets')
    if offsets.min() < 0 or offsets.max() >= 176 or np.any(np.diff(offsets) < 0):
        raise ValueError('Invalid source timestamp mapping')
    refs = {name: artifact(getattr(args, name)) for name in ('source', 'before', 'after', 'mapping')}
    refs['mapping_arrays'] = artifact(mapping['mapping']['path'])
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    readers, encoder = [], None
    report = {'status': 'RUNNING', 'inputs': refs, 'frames': 176, 'fps': 22,
              'purpose': 'Visual diagnostic; not measured 3D accuracy or physical task success',
              'source_sampling': 'Nearest recorded RGB timestamp for the accepted nominal motion grid',
              'maximum_source_timestamp_error_seconds': mapping['max_abs_time_error_s'],
              'robot_sampling': 'Every frame unchanged; no interpolation or temporal filtering',
              'crop_in_source_pixels': [800, 250, 1400, 750],
              'crop_in_render_pixels': [480, 150, 840, 450]}
    try:
        readers = [Reader(getattr(args, name)) for name in ('source', 'before', 'after')]
        if [(r.width, r.height) for r in readers] != [(1600, 1200), (960, 720), (960, 720)]:
            raise ValueError('Inputs do not match the reviewed source/render viewports')
        if any(int(r.info['nb_read_frames']) != 176 for r in readers):
            raise ValueError('Require complete 176-frame videos')
        if any(r.info['r_frame_rate'] != '22/1' for r in readers[1:]):
            raise ValueError('Robot frame clocks must remain 22 fps')
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 19)
        small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 16)
        filename = out/'source_before_after.mp4'
        encoder = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'rawvideo',
            '-pix_fmt', 'rgb24', '-s', '1440x466', '-r', '22', '-i', 'pipe:0', '-an',
            '-c:v', 'libx264', '-threads', '4', '-crf', '19', '-preset', 'fast',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(filename)], stdin=subprocess.PIPE)
        for i, source_index in enumerate(offsets.tolist()):
            frames = [readers[0].at(source_index).crop((800, 250, 1400, 750)),
                      readers[1].at(i).crop((480, 150, 840, 450)),
                      readers[2].at(i).crop((480, 150, 840, 450))]
            canvas = Image.new('RGB', (1440, 466), '#14202b')
            draw = ImageDraw.Draw(canvas)
            labels = ['Source RGB / nearest timestamp', 'Before / RGB hand estimates', 'After / derived motion repair']
            for column, (frame, label) in enumerate(zip(frames, labels)):
                canvas.paste(frame.resize((480, 400), Image.Resampling.LANCZOS), (column*480, 33))
                draw.text((column*480+10, 7), label, font=font, fill='white')
            draw.text((10, 439), f'ActionSense S00 | Slice a cucumber | frame {i:03d}/175 | {i/22:.3f}s | Kinematic replay; physical slicing NOT evaluated',
                      font=small, fill='#dce6f0')
            encoder.stdin.write(np.asarray(canvas).tobytes())
            if i in (0, 88, 112, 175):
                canvas.save(out/f'comparison_frame{i:06d}.png')
        encoder.stdin.close()
        if encoder.wait(timeout=45):
            raise RuntimeError('Comparison encoder failed')
        encoder = None
        for reader in readers:
            reader.close()
        readers = []
        for name, ref in refs.items():
            if artifact(ref['path']) != ref:
                raise RuntimeError('Input changed during comparison: ' + name)
        info = probe(filename)
        if int(info['nb_read_frames']) != 176 or info['r_frame_rate'] != '22/1':
            raise RuntimeError('Output frame clock or count changed')
        report.update(status='PASS_COMPLETE_DECODE_PENDING_VISUAL_REVIEW', video=artifact(filename), output_probe=info)
    except Exception as exc:
        report.update(status='FAIL', error=str(exc))
        raise
    finally:
        for reader in readers:
            reader.process.terminate()
            reader.process.wait(timeout=10)
        if encoder:
            encoder.terminate()
            encoder.wait(timeout=10)
        (out/'comparison_evidence.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
