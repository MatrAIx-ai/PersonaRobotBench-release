"""Verify saved-state food replay artifacts; never infer task success from them."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decode_video(path, ffmpeg='ffmpeg'):
    command = [ffmpeg, '-hide_banner', '-v', 'error', '-i', str(path),
               '-map', '0:v:0', '-an', '-vsync', '0', '-f', 'framemd5', '-']
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if result.returncode or result.stderr.strip():
        raise ValueError('Video decode failed: ' + result.stderr[-1000:])
    dimensions = re.search(r'^#dimensions\s+0:\s*(\d+)x(\d+)\s*$', result.stdout, re.M)
    timebase = re.search(r'^#tb\s+0:\s*(\d+)/(\d+)\s*$', result.stdout, re.M)
    if not dimensions or not timebase:
        raise ValueError('Decoder did not report dimensions and timebase')
    ticks = Fraction(int(timebase[1]), int(timebase[2]))
    frames = []
    for line in result.stdout.splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        fields = [x.strip() for x in line.split(',')]
        if len(fields) != 6 or fields[0] != '0' or int(fields[4]) <= 0:
            raise ValueError('Invalid decoded frame record')
        frames.append((int(fields[2]) * ticks, int(fields[3]) * ticks))
    return dict(width=int(dimensions[1]), height=int(dimensions[2]), frames=frames,
                frame_receipt_sha256=hashlib.sha256(result.stdout.encode()).hexdigest(),
                command=command)


def audit(replay, evidence, *, frames=96, fps=8, ffmpeg='ffmpeg'):
    replay, evidence = Path(replay), Path(evidence)
    if frames <= 0 or fps <= 0:
        raise ValueError('Expected frame count and rate must be positive')
    manifest_path = replay / 'render_manifest.json'
    video = replay / 'replay.mp4'
    # A renderer can exit zero during GPU initialization failure, leaving no files.
    if not manifest_path.is_file() or not video.is_file() or video.stat().st_size == 0:
        raise ValueError('Missing replay artifacts; process exit is not render evidence')
    manifest = json.loads(manifest_path.read_text())
    report, trace = evidence / 'verification.json', evidence / 'trace.json'
    if (manifest.get('status') != 'PASS_RENDERED_MEASURED_STATES'
            or manifest.get('report_sha256') != sha(report)
            or manifest.get('trace_sha256') != sha(trace)):
        raise ValueError('Replay is not bound to the exact measured episode')
    decoded = decode_video(video, ffmpeg)
    if (decoded['width'], decoded['height'], len(decoded['frames'])) != (960, 720, frames):
        raise ValueError('Decoded resolution/frame count differs from render contract')
    step = Fraction(1, fps)
    origin = decoded['frames'][0][0]
    if any(t != origin + i * step or duration != step
           for i, (t, duration) in enumerate(decoded['frames'])):
        raise ValueError('Decoded frame clock differs from render contract')
    return dict(status='PASS_REPLAY_BINDING_AND_DECODE', decoded_frames=frames,
                fps=fps, resolution=[960, 720], video_sha256=sha(video),
                report_sha256=sha(report), trace_sha256=sha(trace),
                manifest_sha256=sha(manifest_path),
                decoder_receipt_sha256=decoded['frame_receipt_sha256'],
                decoder_command=decoded['command'], task_success_implied=False,
                human_review='PENDING', scope='Saved-state visualization integrity only')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay', type=Path, required=True)
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--frames', type=int, default=96)
    p.add_argument('--fps', type=int, default=8)
    p.add_argument('--ffmpeg', default='ffmpeg')
    a = p.parse_args()
    result = audit(a.replay, a.evidence, frames=a.frames, fps=a.fps, ffmpeg=a.ffmpeg)
    with a.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))
