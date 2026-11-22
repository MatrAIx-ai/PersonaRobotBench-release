#!/usr/bin/env python3
"""Losslessly retime an existing raster video to integer capture epochs.

This CPU-only adapter never renders, interpolates poses, drops/duplicates frames,
or modifies its inputs. MP4 PTS are relative to the first supplied epoch, rounded
to integer microseconds. The final frame's display duration is container-derived:
capture epochs alone do not specify when that last frame stops displaying.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import traceback

import numpy as np


TIMESCALE = 1_000_000
PIXEL_FORMATS = {'yuv420p', 'yuv422p', 'yuv444p', 'yuv420p10le', 'yuv422p10le', 'yuv444p10le'}


def artifact(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'bytes': path.stat().st_size}


def run(argv, *, stdout=subprocess.PIPE):
    result = subprocess.run(argv, stdout=stdout, stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise RuntimeError(f'{Path(argv[0]).name} exited {result.returncode}: {result.stderr.decode(errors="replace")[-6000:]}')
    return result.stdout


def probe(path):
    return json.loads(run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                          '-show_streams', '-show_frames', '-show_entries',
                          'stream=width,height,pix_fmt,time_base,avg_frame_rate,codec_name:frame=pts,pkt_pts,best_effort_timestamp,pkt_duration',
                          '-of', 'json', str(path)]))


def load_epochs(path, key='source_camera_epoch_ns'):
    path = Path(path)
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as z:
            values = z[key].copy()
    elif path.suffix == '.npy':
        values = np.load(path, allow_pickle=False)
    elif path.suffix == '.json':
        content = json.loads(path.read_text())
        raw = content[key] if isinstance(content, dict) else content
        if not isinstance(raw, list) or any(type(x) is not int for x in raw):
            raise ValueError('JSON capture epochs must be integers, not floats or booleans')
        values = np.asarray(raw)
    else:
        raise ValueError('Epoch source must be .npz, .npy or integer JSON')
    if values.ndim != 1 or values.dtype.kind not in 'iu' or not 2 <= len(values) <= 20_000:
        raise ValueError('Need 2..20000 one-dimensional integer capture epochs')
    epochs = [int(v) for v in values]
    if any(b <= a for a, b in zip(epochs, epochs[1:])):
        raise ValueError('Capture epochs must strictly increase')
    return epochs


def relative_pts_us(epochs):
    relative = [x-epochs[0] for x in epochs]
    # Integer arithmetic avoids subtracting imprecise floating epoch seconds.
    ticks = [(x+500)//1000 for x in relative]
    if any(b <= a for a, b in zip(ticks, ticks[1:])):
        raise ValueError('Capture timestamps collide at the declared microsecond time base')
    return ticks


def setpts_filter(ticks):
    terms = [f'gte(N,{i})*{ticks[i]-ticks[i-1]}' for i in range(1, len(ticks))]
    return "settb=expr=1/1000000,setpts='"+'+'.join(terms)+"'\n"


def decoded_md5(path, pixel_format):
    text = run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(path), '-map', '0:v:0',
                '-an', '-sn', '-dn', '-vsync', '0', '-pix_fmt', pixel_format,
                '-f', 'framemd5', '-']).decode()
    rows = []
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        parts = [p.strip() for p in line.split(',')]
        if len(parts) != 6:
            raise ValueError('Unexpected decoded framemd5 schema')
        rows.append({'decoded_bytes': int(parts[-2]), 'md5': parts[-1]})
    return text, rows


def retime(input_video, timestamps, output, timestamps_key='source_camera_epoch_ns'):
    video, clock = Path(input_video).resolve(strict=True), Path(timestamps).resolve(strict=True)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a fresh output directory; inputs and earlier attempts are immutable')
    if not video.is_file() or not clock.is_file():
        raise ValueError('Both inputs must be regular readable files')
    before = [artifact(video), artifact(clock)]
    epochs = load_epochs(clock, timestamps_key)
    ticks = relative_pts_us(epochs)
    source_probe = probe(video)
    stream = source_probe['streams'][0]
    if len(source_probe.get('frames', [])) != len(epochs):
        raise ValueError('Every decoded input frame must have exactly one capture epoch')
    pix = stream['pix_fmt']
    if pix not in PIXEL_FORMATS:
        raise ValueError('Unsupported lossless x264 pixel format: '+pix)
    output.mkdir(parents=True)
    report = {'schema': 'integer_epoch_video_retime_v1', 'status': 'RUNNING',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'source_artifacts': before,
              'timestamps_key': timestamps_key, 'frames': len(epochs), 'pixel_format': pix,
              'mp4_timescale': TIMESCALE, 'gpu_used': False,
              'frames_interpolated_dropped_or_duplicated': False,
              'source_files_modified': False, 'primary_metric': 'NOT_EVALUATED'}
    report_path = output/'retime_evidence.json'
    try:
        filter_path = output/'capture_pts.filter'
        filter_path.write_text(setpts_filter(ticks))
        (output/'source_probe.json').write_text(json.dumps(source_probe, indent=2)+'\n')
        frame_clock = {'epoch_origin_ns': epochs[0], 'source_epoch_ns': epochs,
                       'relative_pts_us': ticks,
                       'rounding': 'nearest microsecond using integer arithmetic; ties upward'}
        (output/'frame_clock.json').write_text(json.dumps(frame_clock, indent=2)+'\n')
        target = output/'capture_clock.mp4'
        argv = ['ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-n', '-i', str(video),
                '-map', '0:v:0', '-an', '-sn', '-dn', '-filter_script:v', str(filter_path),
                '-c:v', 'libx264', '-preset', 'ultrafast', '-qp', '0', '-bf', '0',
                '-pix_fmt', pix, '-enc_time_base', '1:1000000', '-vsync', '0',
                '-video_track_timescale', str(TIMESCALE), '-movflags', '+faststart', str(target)]
        report['command'] = argv
        run(argv)
        actual = probe(target)
        (output/'output_probe.json').write_text(json.dumps(actual, indent=2)+'\n')
        out_stream = actual['streams'][0]
        if (out_stream['pix_fmt'], out_stream['width'], out_stream['height']) != (pix, stream['width'], stream['height']):
            raise ValueError('Output pixel format or dimensions changed')
        time_base = Fraction(out_stream['time_base'])
        actual_pts = [Fraction(int(f['best_effort_timestamp']))*time_base for f in actual['frames']]
        expected = [Fraction(t, TIMESCALE) for t in ticks]
        if actual_pts != expected:
            raise ValueError('Actual encoded PTS differ from the prescribed capture-clock ticks')
        source_text, source_md5 = decoded_md5(video, pix)
        target_text, target_md5 = decoded_md5(target, pix)
        (output/'source.framemd5').write_text(source_text)
        (output/'output.framemd5').write_text(target_text)
        if len(source_md5) != len(epochs) or source_md5 != target_md5:
            raise ValueError('Decoded frame bytes/order changed; reject retimed video')
        if [artifact(video), artifact(clock)] != before:
            raise ValueError('Source changed during retiming')
        errors_ns = [abs(t*1000-(e-epochs[0])) for t, e in zip(ticks, epochs)]
        report.update(status='PASS_CAPTURE_PTS_AND_LOSSLESS_DECODE_ORDER',
            video=artifact(target), frame_clock=artifact(output/'frame_clock.json'),
            output_probe=artifact(output/'output_probe.json'),
            maximum_pts_error_ns=max(errors_ns), maximum_allowed_pts_error_ns=500,
            exact_prescribed_pts_verified=True, decoded_frame_md5_all_equal=True,
            decoded_frame_count=len(target_md5), source_pixel_bytes_preserved=True,
            terminal_frame_duration={'status':'UNMEASURED_CONTAINER_DURATION',
                'packet_duration_ticks':actual['frames'][-1].get('pkt_duration'),
                'time_base':out_stream['time_base'],
                'reason':'Capture epochs specify frame instants, not the end of the final frame.'},
            limitations=['This changes raster presentation times only; it does not retime an Isaac USD or robot pose file.',
                         'No audio is copied. Pixel identity is checked in the unchanged decoded source YUV format.',
                         'The input video must already contain exactly the intended ordered source frames.',
                         'Capture synchronization is a technical check, not task, style or physics success.'])
    except Exception as exc:
        report.update(status='FAIL_RETIME_VALIDATION', error=type(exc).__name__+': '+str(exc))
        (output/'traceback.txt').write_text(traceback.format_exc())
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-video', type=Path, required=True)
    parser.add_argument('--timestamps', type=Path, required=True)
    parser.add_argument('--timestamps-key', default='source_camera_epoch_ns')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = retime(args.input_video, args.timestamps, args.output, args.timestamps_key)
    print(json.dumps({'status': result['status'], 'frames': result['frames'],
                      'maximum_pts_error_ns': result['maximum_pts_error_ns'],
                      'report': str(args.output/'retime_evidence.json')}))


if __name__ == '__main__':
    main()
